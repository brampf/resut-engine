import Foundation
import ResutContracts

// The daemon keeps a shared store lease while a private conversion is in use.
// Isolate private inputs as well, so external edits cannot invalidate a mapping.
package struct ModelFiles {
  package let catalog: Catalog
  package let converted: Bool
  private let open: (String, AllocateWeights?) throws -> IsolatedFile
  let identity: Data
  var allowBuffer = true
  package func isolate(_ path: String, _ allocate: AllocateWeights?) throws -> IsolatedFile {
    guard !allowBuffer, allocate != nil else { return try open(path, allocate) }
    return try open(
      path,
      { _ in
        throw failure(
          .resource_refused, "buffered weights exceed the memory budget", "unified_memory")
      })
  }
  var buffered: Bool
  init(_ store: ModelStore, _ response: IpcResponse, _ snapshot: VerifiedSnapshot?, identity: Data)
    throws
  {
    self.identity = identity
    catalog = store.catalog
    if let snapshot {
      converted = false
      var temp = stat()
      let local = stat(FileManager.default.temporaryDirectory.path, &temp) == 0
      buffered =
        !local
        || snapshot.files.values.contains {
          !$0.0.localAPFS || (try? $0.0.metadata().st_dev) != temp.st_dev
        }
      open = { try snapshot.isolate($0, allocate: $1) }
    } else if let entry = try store.privateEntry(Dir.root(store.root)),
      let name = try entry.slots().first(where: { $0.1 == .bf16 })?.0
    {
      buffered = true
      guard let conversion = response.reply.manifest?.conversion else {
        throw Failure("missing BF16 manifest")
      }
      let runtime = try entry.child("original") == nil ? "runtime" : "original"
      converted = true
      open = { path, allocate in
        let config = store.catalog.runtime(path)
        let relative = (config ? runtime : name) + "/" + path
        let hash =
          config
          ? store.catalog.assets.first { $0.path == path }?.sha256
          : conversion.files.first { $0.path == relative }?.sha256
        guard let hash else { throw Failure("missing asset") }
        let isolated = try IsolatedFile(entry.file(relative), path, allocate: allocate)
        guard try isolated.hash() == hash else { throw corrupt(path, "SHA-256 mismatch") }
        return isolated
      }
    } else {
      throw Failure("missing verified model source")
    }
  }
}

extension Plan {
  static func klein(_ width: Int, _ height: Int, budget: Int, buffered: Bool = false) throws -> Plan
  {
    // Active BF16 coefficients plus packed file headers. Charge file-backed pages too.
    let weights = buffered ? 15_964_212_614 : 14_078_577_094
    // The aligned VAE tensors coexist briefly with their source shard.
    let workspace = (2 << 30) + width * height * 3072 + (buffered ? 168_120_878 : 0)
    return try fit(weights, workspace, budget)
  }
  static func fit(_ weights: Int, _ workspace: Int, _ budget: Int) throws -> Plan {
    let peak = weights + workspace
    guard peak <= budget else {
      var e = StructuredError(
        .resource_refused,
        "estimated peak \(peak) bytes with requested model alone (resident weights \(weights), activations \(workspace), allocator cache 0) exceeds budget \(budget); retaining the other model would require \(peak) bytes (additional resident weights 0); reduce image size or review the daemon memory budget"
      )
      e.context.resource = "unified_memory"
      e.context.limit = budget
      throw e
    }
    return Plan(
      resident_bytes: weights, activation_bytes: workspace, peak_bytes: peak,
      headroom_bytes: budget - peak)
  }
}

package struct ModelProfile: Sendable {
  let discovery: ModelCapability, cursor: String
  var catalog: Catalog
  let validate: @Sendable (GenerationRequest) throws -> EffectiveSettings
  let plan: @Sendable (Int, Int, String, Int, Bool) throws -> Plan
  let make: @Sendable (ModelFiles) throws -> any Generator

  // Scalar-limited profiles need no tokenizer at admission. Token-limited
  // profiles build a counter from authenticated bytes outside the service lock.
  typealias Counter = @Sendable (String) throws -> Int
  var tokenizer: (@Sendable (Data) throws -> Counter)? = nil
  var worstPromptBytes: Int = 0
  package static func z(_ factory: @escaping @Sendable (ModelFiles) throws -> any Generator) throws
    -> Self
  {
    let b = BundleSpec.z
    let catalog = try Catalog(b)
    // Clean source pages stream through four disjoint windows. On the buffered
    // fallback the source and BF16 destination must fit together during text.
    let bytes = catalog.assets.reduce(0) { $0 + $1.bytes }
    let cast =
      catalog.assets.filter { $0.path.hasPrefix("transformer/") }.reduce(0) { $0 + $1.bytes } / 2
    return Self(
      discovery: b.capability, cursor: b.pipeline, catalog: catalog,
      validate: { try EffectiveSettings.reference($0, b) },
      plan: { w, h, _, budget, buffered in
        try Plan.fit(bytes, (2 << 30) + max(w * h * 4096, buffered ? cast : 0), budget)
      }, make: factory)
  }
  package static func klein(_ factory: @escaping @Sendable (ModelFiles) throws -> any Generator)
    throws -> Self
  {
    try Self(
      discovery: Capabilities.klein, cursor: BundleSpec.klein.pipeline, catalog: Catalog(),
      validate: EffectiveSettings.klein,
      plan: { w, h, _, budget, buffered in try Plan.klein(w, h, budget: budget, buffered: buffered)
      },
      make: factory)
  }
}

// Mutable inventory is accessed only under the service condition.
final class Slot {
  let profile: ModelProfile
  let initial: IpcResponse
  var inventory: IpcResponse
  var cacheError: StructuredError?
  var identity: Data?, privateIdentity: Data?
  var buffered = false
  var counter: ModelProfile.Counter?
  var loadedIdentity: Data?
  var residentBytes = 0
  var state = ModelState.available
  var stale: Bool { loadedIdentity != nil && loadedIdentity != identity }
  // The adapter is touched only by the serial worker.
  var adapter: (any Generator)?
  // Protected by the verification lock, including the filesystem probes.
  var cloneCheck: (identity: Data, buffered: Bool)?
  init(_ profile: ModelProfile) throws {
    self.profile = profile
    let m = try profile.catalog.manifest()
    initial = IpcResponse(ModelSummary(m), m)
    inventory = initial
  }
  func admission(_ request: GenerationRequest, _ budget: Int) throws -> Plan {
    if let cacheError { throw cacheError }
    guard identity != nil, inventory.reply.model?.state == .available else {
      throw StructuredError(
        .unavailable,
        "No installed conversion or complete verified pinned snapshot in the shared Hugging Face cache. Run resut model download "
          + request.model + " --precision bf16", field: "/parameters/precision")
    }
    return try plan(request.width, request.height, request.prompt, budget, buffered)
  }
  func plan(_ w: Int, _ h: Int, _ prompt: String?, _ budget: Int, _ buffered: Bool) throws -> Plan {
    let base = try profile.plan(w, h, prompt ?? "", budget, buffered)
    guard profile.tokenizer != nil else { return base }
    var extra = profile.worstPromptBytes
    if let prompt {
      guard let counter else { throw Failure("missing verified tokenizer") }
      extra = try counter(prompt)
    }
    return try Plan.fit(base.resident_bytes, base.activation_bytes + extra, budget)
  }
}

extension Plan {
  func placement(other: Int, protected: Int, limit: Int, current: Int) throws -> Plan {
    let keep = peak_bytes + other <= limit ? other : protected
    if protected > 0 && peak_bytes + protected > limit {
      var e = failure(
        .resource_refused,
        "resident conversions needed by queued jobs exceed the combined residency limit",
        "unified_memory")
      e.context.limit = limit
      throw e
    }
    let peak = max(peak_bytes + keep, current + other)
    return Plan(
      resident_bytes: resident_bytes + keep, activation_bytes: activation_bytes, peak_bytes: peak,
      headroom_bytes: headroom_bytes - (peak - peak_bytes))
  }
}
