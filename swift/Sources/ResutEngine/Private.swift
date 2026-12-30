import CryptoKit
import Foundation
import ResutContracts

extension Dir {
  func seal(_ file: FileHandle) throws {
    guard fchmod(file.fileDescriptor, 0o400) == 0 else {
      throw storeIO("seal model file")
    }
    try file.synchronize()
    try sync()
  }
  func write(_ manifest: ModelManifest) throws {
    let f = try file("manifest.json", O_CREAT | O_EXCL | O_WRONLY)
    try f.write(contentsOf: Wire.encode(manifest) + Data([10]))
    try seal(f)
  }
  func stage(_ name: String, _ final: String, _ op: Operation, _ fill: (Dir) throws -> Void) throws
  {
    let dir = try ensure(name)
    do {
      try fill(dir)
      try op.check()
      try publish(name, to: self, as: final)
    } catch {
      try? discard(name)
      throw error
    }
  }
}
extension ModelStore {
  @discardableResult func copy(_ input: FileHandle, _ a: Asset, _ directory: Dir) throws -> Data {
    let (parent, name) = try directory.parent(a.path, create: true)
    let out: FileHandle
    if fclonefileat(input.fileDescriptor, parent.fd, name, 0) == 0 {
      out = try parent.file(name, secure: false)
      guard try out.metadata().st_size == a.bytes else { throw corrupt(a.path, "size mismatch") }
      try a.check(op.hash(out, a, .import))
    } else {
      guard [EXDEV, ENOTSUP, ENOSYS].contains(errno) else { throw storeIO("clone asset") }
      out = try parent.file(name, O_WRONLY | O_CREAT | O_EXCL)
      try a.check(op.hash(input, a, .import, copy: out))
    }
    try parent.seal(out)
    return try fingerprint(out.metadata())
  }
  func importFiles(_ path: String, _ parent: Dir, _ entry: Dir?, verified: inout [String: Data])
    throws
  {
    let source = try SnapshotFiles(path)
    let inputs = try catalog.assets.map { try source.open($0) }
    for (a, f) in zip(catalog.assets, inputs) {
      let n = try f.metadata().st_size
      guard n == a.bytes else {
        throw corrupt(a.path, "size mismatch (expected \(a.bytes) bytes, found \(n))")
      }
    }
    func fill(_ d: Dir) throws {
      for (a, f) in zip(catalog.assets, inputs) {
        verified["original/" + a.path] = try copy(f, a, d)
      }
    }
    let expected = try catalog.manifest()
    if let entry {
      guard try Wire.encode(entry.manifest()) == Wire.encode(expected) else {
        throw corrupt("manifest.json", "original manifest does not match the pinned asset catalog")
      }
      if try entry.child("original") != nil {
        for (a, f) in zip(catalog.assets, inputs) { try a.check(op.hash(f, a)) }
      } else {
        try entry.stage("pending-import", "original", op, fill)
        try entry.discard("runtime")
      }
    } else {
      try parent.stage("pending-import", pin, op) { stage in
        try fill(stage.ensure("original"))
        try stage.write(expected)
      }
    }
  }
  func retainTokenizer(_ entry: Dir, _ original: Dir) throws {
    for a in catalog.assets where a.path == "tokenizer/tokenizer.json" {
      if let d = try entry.child("runtime") {
        try a.check(op.hash(d.file(a.path), a))
      } else {
        try entry.stage("pending-conversion", "runtime", op) {
          try copy(original.file(a.path), a, $0)
        }
      }
    }
  }
  func convert(_ entry: Dir, verified: inout [String: Data]) throws {
    let name = try entry.child("converted") == nil ? "converted" : "converted-bf16"
    var manifest = try catalog.manifest()
    guard try Wire.encode(entry.manifest()) == Wire.encode(manifest) else {
      throw corrupt("manifest.json", "original manifest does not match the pinned asset catalog")
    }
    try entry.stage("pending-conversion", name, op) { stage in
      var files = [ModelFile]()
      for a in catalog.assets {
        let input = try entry.file("original/" + a.path)
        guard try input.metadata().st_size == a.bytes else {
          throw corrupt(a.path, "size mismatch")
        }
        let original = "original/" + a.path
        guard let specs = catalog.roles[a.path] else {
          let before = try fingerprint(input.metadata())
          try a.check(op.hash(input, a, .convert))
          verified[original] = before
          continue
        }
        let isolated = try IsolatedFile(input, a.path, expectedSize: a.bytes)
        try a.check(isolated.hash { try op.progress(.convert, a, $0) })
        verified[original] = isolated.identity
        let source = try SafeFile(isolated, expected: specs)
        let (parent, leaf) = try stage.parent(a.path, create: true)
        let output = try parent.file(leaf, O_WRONLY | O_CREAT | O_EXCL)
        let (size, digest) = try project(source, catalog.active, output, op)
        try parent.seal(output)
        verified[name + "/" + a.path] = try fingerprint(output.metadata())
        files.append(try catalog.file(a, name, size, digest))
      }
      manifest.converted(files)
      try stage.write(manifest)
    }
  }
}

// Klein has no dtype conversions. Keep storage order for payloads and
// lexicographic order for header keys, including Rust's 64-byte alignment.
func project(_ source: SafeFile, _ active: Set<String>, _ output: FileHandle, _ op: Operation)
  throws -> (Int, String)
{
  let entries = source.entries.filter { active.contains($0.key) }.sorted {
    $0.value.offset < $1.value.offset
  }
  var n = 0
  var rows = [String]()
  for (key, t) in entries {
    let shape = t.spec.shape.map(String.init).joined(separator: ",")
    rows.append(
      "\"\(key)\":{\"dtype\":\"\(t.spec.dtype)\",\"shape\":[\(shape)],\"data_offsets\":[\(n),\(n+t.length)]}"
    )
    n += t.length
  }
  var header = Data(("{" + rows.sorted().joined(separator: ",") + "}").utf8)
  header.append(Data(repeating: 32, count: (64 - (8 + header.count) % 64) % 64))
  var hash = SHA256()
  func emit(_ bytes: Data) throws {
    try op.check()
    hash.update(data: bytes)
    try output.write(contentsOf: bytes)
  }
  try emit(withUnsafeBytes(of: UInt64(header.count).littleEndian) { Data($0) })
  try emit(header)
  for (_, t) in entries {
    for i in stride(from: 0, to: t.length, by: 4 << 20) {
      try emit(source.file.read(t.offset + i, min(4 << 20, t.length - i)))
    }
  }
  return (8 + header.count + n, hex(hash.finalize()))
}
