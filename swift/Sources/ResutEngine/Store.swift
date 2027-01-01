import CryptoKit
import Foundation
import ResutContracts

package enum Removal: Equatable {
  case all, originals, partial
  case precision(DType)
}
package struct ModelStore {
  let root: String, data: String, hub: String, runtime: String, op: Operation
  var pipeline: String { catalog.bundle.pipeline }
  var modelID: String { catalog.bundle.model }
  var pin: String { catalog.bundle.pin }
  var repository: String { catalog.bundle.repository }
  var catalog: Catalog
  var previous: Data?, previousPrivate: Data?
  var verifiedPrivate: ((Data) -> Void)?
  var verifiedSource: ((Data, VerifiedSnapshot?) -> Void)?
  var snapshot: String { hub + "/" + repository + "/snapshots/" + pin }
  package init(
    root override: String?, readOnly: Bool, operation: Operation,
    environment env: [String: String] = ProcessInfo.processInfo.environment, catalog: Catalog? = nil
  ) throws {
    let home = env["HOME"] ?? ""
    if override == nil, env["RESUT_MODEL_STORE_ROOT"] == nil, env["RESUT_DATA_ROOT"] == nil,
      !home.hasPrefix("/")
    {
      throw failure(
        .invalid_input, "HOME must be an absolute path; supply --store-root to override")
    }
    let d = env["RESUT_DATA_ROOT"] ?? home + "/Library/Application Support/de.brampf.resut.engine"
    root = override ?? env["RESUT_MODEL_STORE_ROOT"] ?? d
    data = readOnly ? d : root
    let h = env["HF_HOME"].flatMap { $0.isEmpty ? nil : $0 } ?? home + "/.cache/huggingface"
    hub = env["HF_HUB_CACHE"].flatMap { $0.isEmpty ? nil : $0 } ?? h + "/hub"
    var temp = [CChar](repeating: 0, count: Int(PATH_MAX))
    guard confstr(_CS_DARWIN_USER_TEMP_DIR, &temp, temp.count) > 1 else {
      throw Failure("missing temporary directory")
    }
    guard let resolved = realpath(temp, nil) else { throw Failure("invalid temporary directory") }
    defer { free(resolved) }
    runtime = env["RESUT_RUNTIME_ROOT"] ?? String(cString: resolved) + "/de.brampf.resut.engine"
    for path in [root, data, hub, runtime] {
      guard validPath(path), !path.split(separator: "/").contains("..") else {
        throw failure(.unsafe_path, "expected an absolute UTF-8 path without parent traversal")
      }
    }
    // Foundation can drop a physical prefix only after a directory exists.
    // Resolve the existing ancestor and append the still-missing components.
    func parts(_ path: String) throws -> [String] {
      var parent = URL(fileURLWithPath: path, isDirectory: true)
      var missing = [String]()
      while true {
        if let resolved = realpath(parent.path, nil) {
          defer { free(resolved) }
          let existing = String(cString: resolved).split(separator: "/").map { $0.lowercased() }
          return existing + missing.reversed()
        }
        guard errno == ENOENT, parent.path != "/" else { throw storeIO("resolve root") }
        let name = parent.lastPathComponent
        if name != "." { missing.append(name.lowercased()) }
        parent.deleteLastPathComponent()
      }
    }
    let cache = try parts(hub)
    for path in [root, data, runtime] {
      let components = try parts(path)
      guard components.starts(with: cache) || cache.starts(with: components) else { continue }
      throw failure(
        .unsafe_path,
        "Engine data and model roots must be separate from the shared Hugging Face cache")
    }
    self.catalog = try catalog ?? Catalog()
    op = operation
  }
  // Read and authenticate the same bytes without taking the store or daemon lock.
  package func tokenizerData() throws -> Data {
    let bundle = catalog.bundle
    guard let asset = catalog.assets.first(where: { $0.path == bundle.tokenizer }) else {
      throw Failure("missing tokenizer pin")
    }
    let file: FileHandle
    if let entry = try privateEntry(Dir.root(root)),
      let source = try entry.child("original") ?? entry.child("runtime")
    {
      file = try source.file(asset.path)
    } else {
      do { file = try SnapshotFiles(snapshot, bundle).open(asset) }
      catch let e as StructuredError where e.code == .not_found { throw bundle.unavailable }
    }
    guard let data = try file.read(upToCount: asset.bytes + 1), data.count == asset.bytes else {
      throw corrupt(asset.path, "size mismatch")
    }
    try asset.check(hex(SHA256.hash(data: data)))
    return data
  }
  func shared(_ rehash: Bool = false, receiptOnly: Bool = false) throws -> VerifiedSnapshot {
    try VerifiedSnapshot(
      snapshot, data, hub, catalog, op, rehash, receiptOnly: receiptOnly, previous: previous)
  }
  func privateEntry(_ root: Dir?) throws -> Dir? {
    try root?.child("models")?.child(pipeline)?.child(pin)
  }
  func downloads(_ root: Dir?, _ create: Bool) throws -> Dir? {
    try root?.child("downloads", create: create)?.child(pipeline, create: create)
  }
  package func run(
    _ action: String, source: String? = nil, removal: Removal = .all, rehash: Bool = false,
    after: Bool = false, receiptOnly: Bool = false, requireVerified: Bool = false
  ) throws -> IpcResponse {
    let reading = action == "list" || action == "inspect"
    guard reading || action == "import" || action == "convert" || action == "remove" else {
      throw failure(.invalid_input, "unknown model operation")
    }
    try op.check()
    let guardLock =
      try reading ? nil : Dir.root(runtime, create: true)?.lock(op, "daemon.lock", shared: true)
    let base = try Dir.root(root, create: action == "import")
    let clean = action == "remove" && (removal == .partial || removal == .all)
    let stage = try downloads(base, clean)
    let stageLock = try clean ? stage?.lock(op) : nil
    let lock = try base?.lock(op, shared: reading)
    defer { withExtendedLifetime((guardLock, stageLock, lock)) {} }
    if clean { try stage?.discard("files") }
    let parent = try base?.child("models", create: action == "import")?.child(
      pipeline, create: action == "import")
    var entry = try parent?.child(pin)
    if !reading {
      for name in ["pending-import", "pending-remove"] {
        try parent?.discard(name)
        try entry?.discard(name)
      }
      try entry?.discard("pending-conversion")
    }
    var verified = [String: Data]()
    if action == "import", let parent, let source {
      try importFiles(source, parent, entry, verified: &verified)
      entry = try parent.child(pin)
    }
    if action == "remove", let parent, let current = entry {
      if removal == .originals, let original = try current.child("original") {
        try retainTokenizer(current, original)
        try current.remove("original")
      }
      if case .precision(let wanted) = removal {
        for (name, dtype) in try current.slots() where wanted == dtype {
          if dtype != .bf16,
            (try? current.manifest(name + "/manifest.json").conversion?.format) == "mlx-safetensors"
          {
            throw corrupt(name + "/manifest.json", "BF16 conversion in a retired slot")
          }
          try current.remove(name)
          break
        }
      }
      if try removal == .all
        || (removal != .partial && (try current.child("original")) == nil
          && (try current.slots()).isEmpty)
      {
        try parent.remove(pin)
        entry = nil
      }
    }
    if action == "convert", let entry, try entry.child("original") != nil,
      try !entry.slots().contains(where: { $0.1 == .bf16 })
    {
      try convert(entry, verified: &verified)
    }
    var manifest = try catalog.manifest()
    var summary = ModelSummary(manifest)
    if let entry {
      try inspect(
        entry, &summary, &manifest, rehash: rehash, verified: verified, receiptOnly: receiptOnly)
    }
    if !(summary.installed_precisions ?? []).contains(where: { $0.precision == .bf16 }) {
      do {
        let verified = try shared(rehash, receiptOnly: receiptOnly)
        verifiedSource?(verified.fingerprintData, verified)
        summary.install(.bf16, bytes: catalog.assets.reduce(0) { $0 + $1.bytes }, shared: true)
        if reading || action == "convert" { manifest = try catalog.manifest() }
      } catch let e as StructuredError {
        if e.code == .cancelled || e.code == .deadline_exceeded { throw e }
        if e.code != .not_found && summary.state == .absent {
          if action == "inspect" || action == "convert" { throw e }
          summary.state = .error
        }
      }
    }
    if action == "convert", summary.state != .available {
      throw failure(
        .not_found,
        catalog.bundle.localOnly
          ? "Originals are missing. " + catalog.bundle.importHelp
          : "originals are missing; download the pinned originals again",
        "originals_required")
    }
    var bytes = try stage?.walk() ?? 0
    for name in ["pending-import", "pending-remove"] {
      bytes += try parent?.child(name)?.walk() ?? 0
      bytes += try entry?.child(name)?.walk() ?? 0
    }
    bytes += try entry?.child("pending-conversion")?.walk() ?? 0
    summary.partial_bytes = bytes
    if requireVerified && summary.state != .available {
      throw StructuredError(
        .unavailable,
        "The verified BF16 source disappeared. Check the pinned snapshot in the shared Hugging Face cache."
      )
    }
    if action == "list" { return .init(models: after ? [] : [summary], cursor: nil) }
    return .init(summary, action == "remove" && entry == nil ? nil : manifest)
  }
}
extension Dir {
  func remove(_ name: String) throws {
    try publish(name, to: self, as: "pending-remove")
    try discard("pending-remove")
  }
  func manifest(_ path: String = "manifest.json") throws -> ModelManifest {
    let bytes = try file(path).read(upToCount: (1 << 20) + 1) ?? Data()
    guard bytes.count <= 1 << 20 else { throw corrupt(path, "manifest exceeds the 1 MiB limit") }
    if let obj = try? JSONSerialization.jsonObject(with: uniqueJSON(bytes)) as? [String: Any],
      let rev = obj["manifest_revision"] as? Int, rev > 1
    {
      throw failure(
        .incompatible_version, "\(path): unsupported model manifest revision \(rev)", field: path)
    }
    do { return try Wire.decode(ModelManifest.self, bytes) } catch {
      throw corrupt(path, "invalid manifest")
    }
  }
  func slots() throws -> [(String, DType)] {
    var result = [(String, DType)]()
    for name in ["converted", "converted-bf16", "converted-q8", "converted-q4"]
    where try child(name) != nil {
      let type: DType
      switch name {
      case "converted-bf16": type = .bf16
      case "converted-q8": type = .u8
      case "converted-q4": type = .u4
      default:
        switch try manifest(name + "/manifest.json").conversion?.format {
        case "mlx-safetensors": type = .bf16
        case "mlx-affine-q8": type = .u8
        case "mlx-affine-q4": type = .u4
        default: throw corrupt(name + "/manifest.json", "missing or unknown conversion format")
        }
      }
      guard !result.contains(where: { $0.1 == type }) else {
        throw corrupt(name, "duplicate installed precision")
      }
      result.append((name, type))
    }
    return result
  }
}
extension ModelStore {
  func inspect(
    _ entry: Dir, _ summary: inout ModelSummary, _ manifest: inout ModelManifest, rehash: Bool,
    verified: [String: Data], receiptOnly: Bool = false
  ) throws {
    let expected = manifest
    let original = try entry.child("original") != nil
    let slots = try entry.slots()
    let bf = slots.first { $0.1 == .bf16 }
    let saved = try entry.manifest()
    if original || bf != nil {
      guard try Wire.encode(saved) == Wire.encode(expected) else {
        throw corrupt("manifest.json", "original manifest does not match the pinned asset catalog")
      }
    }
    var checks = [(String, Asset)]()
    if original {
      checks = catalog.assets.map { ("original/" + $0.path, $0) }
      summary.original_bytes = catalog.assets.reduce(0) { $0 + $1.bytes }
    } else if bf != nil {
      checks = catalog.assets.filter { catalog.runtime($0.path) }.map {
        ("runtime/" + $0.path, $0)
      }
    }
    summary.store_bytes = (summary.original_bytes ?? 0) + (try entry.child("runtime")?.walk() ?? 0)
    var paths = ["manifest.json"] + checks.map { $0.0 }
    for (name, type) in slots {
      let path = name + "/manifest.json"
      if type != .bf16 {
        summary.install(type, bytes: try entry.child(name)?.walk() ?? 0)
        if bf == nil, manifest.conversion == nil, let m = try? entry.manifest(path),
          m.model == modelID, m.revision == pin, m.pipeline == pipeline,
          let format = m.conversion?.format, format != "mlx-safetensors"
        {
          manifest = m
        }
        continue
      }
      let m = try entry.manifest(path)
      let assets = catalog.assets.filter { catalog.used($0.path) }
      guard let files = m.conversion?.files, files.count == assets.count else {
        throw corrupt(path, "incorrect number of converted shards")
      }
      var rebuilt = [ModelFile]()
      paths.append(path)
      for (a, file) in zip(assets, files) {
        guard file.size_bytes > 0, file.size_bytes <= a.bytes + (1 << 20) else {
          throw corrupt(path, "unexpected size for " + a.path)
        }
        rebuilt.append(try catalog.file(a, name, file.size_bytes, file.sha256))
        checks.append(
          (
            file.path,
            Asset(
              path: file.path, bytes: file.size_bytes, sha256: file.sha256, blob: a.blob,
              role: a.role, xet: nil)
          ))
        paths.append(file.path)
      }
      manifest.converted(rebuilt, revision: catalog.bundle.conversion)
      guard try Wire.encode(m) == Wire.encode(manifest) else {
        throw corrupt(path, "incorrect conversion metadata")
      }
      summary.install(.bf16, bytes: files.reduce(0) { $0 + $1.size_bytes })
    }
    let metadata = try Wire.encode(bf == nil ? expected : manifest)
    func stamp() throws -> Data {
      var h = SHA256()
      h.update(data: metadata)
      for path in paths {
        h.update(data: Data(path.utf8))
        h.update(data: fingerprint(try entry.file(path).metadata()))
      }
      return Data(h.finalize())
    }
    let receipt = Receipt(data, root, shared: false, pipeline: pipeline)
    for _ in 0..<2 {
      let before = try stamp()
      if !rehash,
        previousPrivate == before || (entry.handle.localAPFS && receipt?.matches(before) == true)
      {
        verifiedPrivate?(before)
        if bf != nil { verifiedSource?(before, nil) }
        return
      }
      if receiptOnly { throw failure(.unavailable, "cache snapshot needs verification") }
      try receipt?.invalidate()
      var inputs = [(FileHandle, Asset)]()
      for (path, a) in checks {
        let f = try entry.file(path)
        if let id = verified[path], try fingerprint(f.metadata()) == id { continue }
        guard try f.metadata().st_size == a.bytes else { throw corrupt(path, "size mismatch") }
        if path.hasPrefix("converted"),
          let specs = catalog.roles[String(path.drop(while: { $0 != "/" }).dropFirst())]
        {
          do {
            _ = try SafeFile.header(
              size: a.bytes,
              expected: specs.filter { catalog.active.contains($0.key) }.mapValues {
                catalog.projected(String(path.drop(while: { $0 != "/" }).dropFirst()), $0)
              }
            ) { offset, count in
              try f.seek(toOffset: UInt64(offset))
              return try f.read(upToCount: count) ?? Data()
            }
          } catch { throw corrupt(path, "invalid converted tensor header") }
        }
        inputs.append((f, a))
      }
      try op.verify(inputs)
      if try stamp() == before {
        verifiedPrivate?(before)
        if bf != nil { verifiedSource?(before, nil) }
        receipt?.record(before)
        return
      }
    }
    throw corrupt("manifest.json", "store changed during verification")
  }
}
