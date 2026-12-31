import CryptoKit
import Foundation
import ResutContracts

struct Asset: Decodable, Sendable {
  let path: String, bytes: Int, sha256: String, blob: String, role: ComponentRole, xet: String?
  var link: String {
    String(repeating: "../", count: 1 + path.components(separatedBy: "/").count) + "blobs/"
  }
  var xetPath: String? { xet.map { String($0.prefix(2)) + "/" + $0 } }
  func check(_ actual: String) throws {
    guard actual == sha256 else {
      throw corrupt(path, "SHA-256 mismatch (expected \(sha256), found \(actual))")
    }
  }
}
package struct Catalog: Sendable {
  package let bundle: BundleSpec
  let assets: [Asset]
  package private(set) var active = Set<String>()
  package private(set) var roles = [String: [String: Spec]]()
  package init(_ bundle: BundleSpec = .klein) throws {
    self.bundle = bundle
    struct List: Decodable { let assets: [Asset] }
    guard let list = Bundle.module.url(forResource: bundle.assets + "-assets", withExtension: "json"),
      let rolesURL = Bundle.module.url(
        forResource: bundle.pipeline + "-tensor-roles", withExtension: "tsv")
    else { throw Failure("missing model catalog for " + bundle.pipeline) }
    assets = try JSONDecoder().decode(List.self, from: Data(contentsOf: list)).assets
    let table = try String(contentsOf: rolesURL, encoding: .utf8)
    for line in table.split(separator: "\n").dropFirst() {
      let p = line.components(separatedBy: "\t")
      guard p.count == 6 else { throw Failure("invalid tensor role") }
      if p[4] == "alternate" { continue }
      if p[4] == "active" { active.insert(p[1]) }
      let shape: [Int] =
        try p[3] == "scalar"
        ? []
        : p[3].components(separatedBy: "×").map {
          guard let n = Int($0) else { throw Failure("invalid shape") }
          return n
        }
      guard
        roles[p[0], default: [:]].updateValue(Spec(dtype: p[2], shape: shape), forKey: p[1]) == nil
      else { throw Failure("duplicate tensor role") }
    }
    guard Set(roles.keys) == Set(assets.map(\.path).filter { $0.hasSuffix(".safetensors") }) else {
      throw Failure("missing snapshot roles")
    }
  }
  init(testAssets: [Asset], bundle: BundleSpec = .klein, roles: [String: [String: Spec]] = [:]) {
    self.bundle = bundle
    assets = testAssets
    self.roles = roles
    active = Set(roles.values.flatMap { $0.keys })
  }
  package func used(_ path: String) -> Bool {
    roles[path]?.keys.contains(where: active.contains) == true
  }
  func runtime(_ path: String) -> Bool {
    path == bundle.tokenizer || bundle.extraRuntime.contains(path)
  }
  package func projected(_ path: String, _ spec: Spec) -> Spec {
    if let c = bundle.castComponent, path.hasPrefix(c + "/"), spec.dtype == "F32" {
      return Spec(dtype: "BF16", shape: spec.shape)
    }
    return spec
  }
  func file(_ a: Asset, _ prefix: String, _ size: Int, _ hash: String) throws -> ModelFile {
    let tensors = try (roles[a.path] ?? [:]).sorted { $0.key < $1.key }.compactMap {
      key, spec -> (String, [Int], DType)? in
      if prefix != "original" && !active.contains(key) { return nil }
      guard
        let dtype = DType(
          rawValue: (prefix == "original" ? spec : projected(a.path, spec)).dtype.lowercased())
      else {
        throw Failure("invalid dtype")
      }
      return (key, spec.shape, dtype)
    }
    return ModelFile(prefix + "/" + a.path, a.role, size, hash, tensors)
  }
  func manifest() throws -> ModelManifest {
    try .original(bundle, assets.map { try file($0, "original", $0.bytes, $0.sha256) })
  }
}

struct SnapshotFiles {
  let snapshot: Dir, hub: Dir?
  let bundle: BundleSpec
  init(_ path: String, _ bundle: BundleSpec = .klein) throws {
    self.bundle = bundle
    guard let dir = try Dir.root(path, privateRoot: false) else {
      throw failure(
        .not_found,
        "import directory is missing; supply the pinned local snapshot or a complete flat copy")
    }
    snapshot = dir
    let url = URL(fileURLWithPath: path)
    let parent = url.deletingLastPathComponent()
    let repo = parent.deletingLastPathComponent()
    if parent.lastPathComponent == "snapshots", repo.lastPathComponent.hasPrefix("models--") {
      guard url.lastPathComponent == bundle.pin, repo.lastPathComponent == bundle.repository else {
        throw corrupt(
          "directory", "cache repository or snapshot revision does not match the pinned bundle")
      }
      hub = try Dir.root(repo.deletingLastPathComponent().path, privateRoot: false)
    } else {
      hub = nil
    }
  }
  static func link(_ dir: Dir, _ name: String) -> String? {
    var bytes = [UInt8](repeating: 0, count: 1024)
    let n = readlinkat(dir.fd, name, &bytes, bytes.count)
    return n > 0 ? String(bytes: bytes.prefix(n), encoding: .utf8) : nil
  }
  static func blob(_ hub: Dir, _ a: Asset, _ bundle: BundleSpec = .klein) throws -> FileHandle {
    let (dir, name) = try hub.parent(bundle.repository + "/blobs/" + a.blob, secure: false)
    if let target = link(dir, name) {
      guard let x = a.xetPath, target == "../../blobs/" + x else {
        throw corrupt(a.path, "blob link points to a different Xet object")
      }
      return try hub.file("blobs/" + x, secure: false)
    }
    return try dir.file(name, secure: false)
  }
  func open(_ a: Asset) throws -> FileHandle {
    let (dir, name) = try snapshot.parent(a.path, secure: false)
    guard let target = Self.link(dir, name) else { return try snapshot.file(a.path, secure: false) }
    if let hub {
      if target == a.link + a.blob { return try Self.blob(hub, a, bundle) }
      for key in [a.blob, a.xetPath].compactMap({ $0 }) where target == "../" + a.link + key {
        return try hub.file("blobs/" + key, secure: false)
      }
    }
    throw corrupt(a.path, "snapshot link points to a different blob")
  }
}

struct Receipt {
  let file: FileHandle
  init?(_ root: String, _ store: String, shared: Bool, pipeline: String = BundleSpec.klein.pipeline)
  {
    let name =
      "v1-" + (shared ? "hub-" : "") + pipeline + "-" + hex(SHA256.hash(data: Data(store.utf8)))
    guard
      let f = try? Dir.root(root, create: true)?.ensure("model-verification").file(
        name, O_RDWR | O_CREAT),
      flock(f.fileDescriptor, LOCK_EX | LOCK_NB) == 0
    else { return nil }
    file = f
  }
  func matches(_ data: Data) -> Bool { (try? file.read(upToCount: 33)) == data }
  func invalidate() throws {
    try file.truncate(atOffset: 0)
    try file.synchronize()
  }
  func record(_ data: Data) {
    try? file.truncate(atOffset: 0)
    try? file.seek(toOffset: 0)
    try? file.write(contentsOf: data)
  }
}

package struct VerifiedSnapshot {
  let files: [String: (FileHandle, Asset, Data)]
  let fingerprintData: Data
  package init(_ url: URL, receipts: URL, catalog: Catalog) throws {
    let root = try Receipts(receipts, snapshot: url)
    let path = url.resolvingSymlinksInPath()
    let source = try SnapshotFiles(path.path, catalog.bundle)
    let key =
      source.hub == nil
      ? path.path
      : path.deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        .path
    try self.init(path.path, root.root, key, catalog, Operation(), false)
  }
  init(
    _ path: String, _ root: String, _ key: String, _ catalog: Catalog, _ op: Operation,
    _ rehash: Bool, receiptOnly: Bool = false, previous: Data? = nil
  ) throws {
    func open() throws -> Self {
      let source = try SnapshotFiles(path, catalog.bundle)
      var files = [String: (FileHandle, Asset, Data)]()
      var h = SHA256()
      h.update(data: Data(catalog.bundle.pin.utf8))
      for a in catalog.assets {
        let f = try source.open(a)
        let s = try f.metadata()
        guard s.st_size == a.bytes else {
          throw corrupt(a.path, "size mismatch (expected \(a.bytes) bytes, found \(s.st_size))")
        }
        let id = fingerprint(s)
        h.update(data: Data((a.path + a.sha256).utf8))
        h.update(data: id)
        files[a.path] = (f, a, id)
      }
      return Self(files: files, fingerprintData: Data(h.finalize()))
    }
    var first = try open()
    if !rehash, previous == first.fingerprintData {
      self = first
      return
    }
    let receipt = Receipt(root, key, shared: true, pipeline: catalog.bundle.pipeline)
    if !rehash, first.files.values.allSatisfy({ $0.0.localAPFS }),
      receipt?.matches(first.fingerprintData) == true
    {
      self = first
      return
    }
    if receiptOnly { throw failure(.unavailable, "cache snapshot needs verification") }
    try receipt?.invalidate()
    for _ in 0..<2 {
      try op.verify(
        catalog.assets.map { asset in
          guard let (file, _, _) = first.files[asset.path] else { throw Failure("missing pin") }
          return (file, asset)
        })
      let after = try open()
      if after.fingerprintData == first.fingerprintData {
        receipt?.record(first.fingerprintData)
        self = first
        return
      }
      first = after
    }
    throw corrupt("snapshot", "Hugging Face cache changed during verification")
  }
  private init(files: [String: (FileHandle, Asset, Data)], fingerprintData: Data) {
    self.files = files
    self.fingerprintData = fingerprintData
  }
  package func isolate(_ path: String, buffered: Bool = false, allocate: AllocateWeights? = nil)
    throws -> IsolatedFile
  {
    guard let (source, a, id) = files[path] else { throw Failure("missing pin " + path) }
    let copy = try IsolatedFile(
      source, path, expectedSize: a.bytes, buffered: buffered, allocate: allocate)
    if copy.identity != id || !copy.canReuse { try a.check(copy.hash()) }
    return copy
  }
}
