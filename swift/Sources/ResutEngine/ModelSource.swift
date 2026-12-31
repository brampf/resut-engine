import Foundation
import ResutContracts

enum SourceKind { case converted, mappedOriginal, bufferedOriginal }

// The daemon keeps a shared store lease while a private conversion is in use.
// Isolate private inputs as well, so external edits cannot invalidate a mapping.
package struct ModelFiles {
  package let catalog: Catalog
  package var converted: Bool { kind == .converted }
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
  var kind: SourceKind
  init(_ store: ModelStore, _ response: IpcResponse, _ snapshot: VerifiedSnapshot?, identity: Data)
    throws
  {
    self.identity = identity
    catalog = store.catalog
    if let snapshot {
      var temp = stat()
      let local = stat(FileManager.default.temporaryDirectory.path, &temp) == 0
      let buffered =
        !local
        || snapshot.files.values.contains {
          !$0.0.localAPFS || (try? $0.0.metadata().st_dev) != temp.st_dev
        }
      kind = buffered ? .bufferedOriginal : .mappedOriginal
      open = { try snapshot.isolate($0, allocate: $1) }
    } else if let entry = try store.privateEntry(Dir.root(store.root)),
      let name = try entry.slots().first(where: { $0.1 == .bf16 })?.0
    {
      kind = .converted
      guard let conversion = response.reply.manifest?.conversion else {
        throw Failure("missing BF16 manifest")
      }
      let runtime = try entry.child("original") == nil ? "runtime" : "original"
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
  static func fit(_ weights: Int, _ workspace: Int, _ budget: Int, cache: Int = 0, other: Int = 0)
    throws -> Plan
  {
    let peak = weights + workspace + cache
    guard peak <= budget else {
      var e = StructuredError(
        .resource_refused,
        "estimated peak \(peak) bytes with requested model alone (resident weights \(weights), activations \(workspace), allocator cache \(cache)) exceeds budget \(budget); retaining the other model would require \(peak + other) bytes (additional resident weights \(other)); reduce image size or review the daemon memory budget"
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
  let plan: @Sendable (Int, Int, Int, SourceKind) throws -> Plan
  let make: @Sendable (ModelFiles) throws -> any Generator

  // Scalar-limited profiles need no tokenizer at admission. Token-limited
  // profiles build a counter from authenticated bytes outside the service lock.
  package typealias Counter = @Sendable (String) throws -> Int
  var tokenizer: (@Sendable (Data) throws -> Counter)? = nil
  var worstPromptBytes: Int = 0
  var allocatorReserve: Int = 0
  var bindings: (@Sendable (GenerationRequest, Int, Plan, Int, Int) -> Plan)? = nil
  package static func image(
    _ turbo: Bool, counter: @escaping @Sendable (Data) throws -> Counter,
    _ factory: @escaping @Sendable (ModelFiles) throws -> any Generator
  ) throws -> Self {
    let b = BundleSpec.image(turbo)
    let catalog = try Catalog(b)
    let weights = QwenWeights(catalog)
    return Self(
      discovery: b.capability, cursor: b.pipeline, catalog: catalog,
      validate: { try EffectiveSettings.reference($0, b) },
      plan: { w, h, budget, _ in
        let resident = max(weights.text, weights.transformer) + weights.vae
        let peak = weights.peak(QwenMemory(w, h), staged: true)
        return try Plan.fit(resident, peak - resident, budget)
      }, make: factory, tokenizer: counter, worstPromptBytes: 8191 * (768 << 10),
      bindings: { req, allowance, plan, budget, combined in
        weights.dispatch(
          QwenMemory(req.width, req.height), allowance: allowance, staged: plan,
          budget: budget, combined: combined)
      })
  }
  package static func z(_ factory: @escaping @Sendable (ModelFiles) throws -> any Generator) throws
    -> Self
  {
    let b = BundleSpec.z
    let catalog = try Catalog(b)
    let shards = catalog.assets.filter { catalog.used($0.path) }
    let source = shards.filter { $0.path.hasPrefix("transformer/") }.reduce(0) { $0 + $1.bytes }
    // BF16 destination plus the used text and VAE shards, allowing a header per conversion.
    let resident = shards.reduce(0) { $0 + $1.bytes } - source / 2 + (shards.count << 20)
    return Self(
      discovery: b.capability, cursor: b.pipeline, catalog: catalog,
      validate: { try EffectiveSettings.reference($0, b) },
      plan: { w, h, budget, kind in
        // Four 4 MiB readers measured under 24 MB total overhead. Buffered
        // originals coexist with the destination until the cast finishes.
        let scratch = kind == .converted ? 0 : 32 << 20
        let buffered = kind == .bufferedOriginal ? source : 0
        return try Plan.fit(resident, (2 << 30) + scratch + max(w * h * 4096, buffered), budget)
      }, make: factory)
  }
  package static func klein(_ factory: @escaping @Sendable (ModelFiles) throws -> any Generator)
    throws -> Self
  {
    try Self(
      discovery: Capabilities.klein, cursor: BundleSpec.klein.pipeline, catalog: Catalog(),
      validate: EffectiveSettings.klein,
      plan: { w, h, budget, kind in
        try Plan.klein(w, h, budget: budget, buffered: kind == .bufferedOriginal)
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
  var kind = SourceKind.mappedOriginal
  var counter: ModelProfile.Counter?
  var loadedIdentity: Data?
  var residentBytes = 0, stagedBytes = 0
  func reserve(_ plan: Plan, staged: Int) {
    stagedBytes = staged
    residentBytes = max(residentBytes, plan.resident_bytes - plan.retained)
  }
  func releaseCharge() -> Int {
    let extra = max(0, residentBytes - stagedBytes)
    residentBytes -= extra
    return extra
  }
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
  func requireSource(_ request: GenerationRequest) throws {
    if let cacheError { throw cacheError }
    guard identity != nil, inventory.reply.model?.state == .available else {
      throw StructuredError(
        .unavailable,
        "No installed conversion or complete verified pinned snapshot in the shared Hugging Face cache. "
          + (profile.catalog.bundle.localOnly
            ? profile.catalog.bundle.importHelp
            : "Run resut model download " + request.model + " --precision bf16"),
        field: "/parameters/precision")
    }
  }
  func plan(
    _ w: Int, _ h: Int, _ budget: Int, _ source: SourceKind, _ allowance: Int,
    warm: Bool = false, other: Int = 0
  ) throws
    -> Plan
  {
    // A completed cast has the same load cost as a private conversion.
    let cast = profile.catalog.bundle.castComponent != nil
    let base = try profile.plan(w, h, Int.max, warm && cast ? .converted : source)
    return try Plan.fit(
      base.resident_bytes, base.activation_bytes + allowance, budget,
      cache: profile.allocatorReserve, other: other)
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
    // Placement starts with a solo estimate, before any retained weights.
    let reserve = peak_bytes - resident_bytes - activation_bytes
    let peak = max(peak_bytes + keep, current + other + reserve)
    return Plan(
      resident_bytes: resident_bytes + keep, activation_bytes: activation_bytes, peak_bytes: peak,
      headroom_bytes: headroom_bytes - (peak - peak_bytes), other: other, retained: keep)
  }
}
