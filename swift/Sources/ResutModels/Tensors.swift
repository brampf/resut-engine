import Foundation
import MetalPerformanceShadersGraph
import ResutMetal

struct Spec: Equatable {
  let dtype: String, shape: [Int]
  func byteCount() throws -> Int {
    var size: Int
    switch dtype {
    case "F32": size = 4
    case "BF16": size = 2
    case "I64": size = 8
    case "BOOL": size = 1
    default: throw Failure("unsupported dtype \(dtype)")
    }
    for n in shape {
      guard n > 0, n <= Int.max / size else { throw Failure("invalid tensor extent") }
      size *= n
    }
    return size
  }
}
struct Entry {
  let spec: Spec, offset: Int, length: Int
}
struct SafeFile {
  let file: FileHandle, size: Int, entries: [String: Entry]
  init(_ url: URL, expected: [String: Spec]? = nil) throws {
    let handle = try FileHandle(forReadingFrom: url)
    let end = try handle.seekToEnd()
    guard end < UInt64(Int.max - 65536) else { throw Failure("file too large") }
    size = Int(end)
    file = handle
    try handle.seek(toOffset: 0)
    guard let prefix = try handle.read(upToCount: 8), prefix.count == 8 else {
      throw Failure("missing safetensors prefix")
    }
    let n = prefix.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
    guard n > 1, n <= 100_000_000, n <= end - 8, let header = try handle.read(upToCount: Int(n)),
      header.count == Int(n), header.first == 123
    else { throw Failure("invalid safetensors header length") }
    entries = try Self.parse(header, size: size, expected: expected)
  }
  static func parse(_ header: Data, size: Int, expected: [String: Spec]?) throws -> [String: Entry]
  {
    // Foundation merges duplicate JSON keys. Count member separators outside
    // strings and compare with the parsed objects to reject ambiguous headers.
    var quoted = false
    var escaped = false
    var members = 0
    for b in header {
      if escaped {
        escaped = false
        continue
      }
      if quoted && b == 92 {
        escaped = true
        continue
      }
      if b == 34 { quoted.toggle() } else if !quoted && b == 58 { members += 1 }
    }
    guard var json = try JSONSerialization.jsonObject(with: header) as? [String: Any] else {
      throw Failure("invalid tensor object")
    }
    members -= json.count
    if let metadata = json.removeValue(forKey: "__metadata__") {
      guard let m = metadata as? [String: String] else { throw Failure("invalid metadata") }
      members -= m.count
    }
    func ints(_ value: Any?) throws -> [Int] {
      guard let a = value as? [NSNumber] else { throw Failure("expected integer array") }
      return try a.map { number in
        guard ["q", "i", "s", "l"].contains(String(cString: number.objCType)),
          let n = Int(number.stringValue), n >= 0
        else { throw Failure("invalid tensor integer") }
        return n
      }
    }
    let base = 8 + header.count
    var table = [String: Entry]()
    for (key, value) in json {
      guard let row = value as? [String: Any], row.count == 3, let dtype = row["dtype"] as? String
      else { throw Failure("invalid tensor \(key)") }
      members -= row.count
      let spec = try Spec(dtype: dtype, shape: ints(row["shape"]))
      let span = try ints(row["data_offsets"])
      let length = try spec.byteCount()
      guard span.count == 2, span[1] <= size - base, span[1] - span[0] == length,
        expected == nil || expected?[key] == spec
      else { throw Failure("invalid range or unexpected shape/dtype for \(key)") }
      table[key] = Entry(spec: spec, offset: base + span[0], length: length)
    }
    guard members == 0, !table.isEmpty, expected == nil || table.count == expected?.count else {
      throw Failure("duplicate or missing tensors")
    }
    var cursor = base
    for item in table.values.sorted(by: { $0.offset < $1.offset }) {
      guard item.offset == cursor else { throw Failure("overlapping or gapped tensors") }
      cursor += item.length
    }
    guard cursor == size else { throw Failure("trailing tensor bytes") }
    return table
  }
  func read(_ name: String) throws -> Data {
    guard let e = entries[name] else { throw Failure("missing tensor \(name)") }
    try file.seek(toOffset: UInt64(e.offset))
    guard let d = try file.read(upToCount: e.length), d.count == e.length else {
      throw Failure("short read for \(name)")
    }
    return d
  }
}
struct Snapshot {
  let root: URL
  var roles = [String: [String: Spec]]()
  init(_ url: URL) throws {
    root = url
    let table = try String(
      contentsOfFile: "docs/specs/flux2-klein-4b-tensor-roles.tsv", encoding: .utf8)
    for line in table.split(separator: "\n").dropFirst() {
      let p = line.split(separator: "\t").map(String.init)
      guard p.count == 6 else { throw Failure("invalid tensor role") }
      if p[4] == "alternate" { continue }
      let shape: [Int] =
        try p[3] == "scalar"
        ? []
        : p[3].components(separatedBy: "×").map { item in
          guard let n = Int(item) else { throw Failure("invalid role shape") }
          return n
        }
      guard
        roles[p[0], default: [:]].updateValue(Spec(dtype: p[2], shape: shape), forKey: p[1]) == nil
      else { throw Failure("duplicate tensor role") }
    }
    guard roles.count == 4 else { throw Failure("missing snapshot roles") }
  }
  func files(_ component: String) throws -> [SafeFile] {
    try roles.keys.sorted().filter { $0.hasPrefix(component + "/") }.map {
      try SafeFile(root.appendingPathComponent($0), expected: roles[$0])
    }
  }
}
final class Weights {
  private var residency: MTLResidencySet?
  deinit { residency?.endResidency() }
  var tensors = [String: Tensor]()
  var mapped = 0
  init(_ runtime: Runtime, _ snapshot: Snapshot, _ component: String, resident: Bool) throws {
    if resident && component != "vae" {
      residency = try runtime.device.makeResidencySet(descriptor: MTLResidencySetDescriptor())
    }
    for file in try snapshot.files(component) {
      let buffer = try runtime.map(file.file.fileDescriptor, size: file.size)
      if component != "vae" {
        mapped += file.size
        residency?.addAllocation(buffer)
      }
      for (name, e) in file.entries where e.spec.dtype == "BF16" {
        if component == "vae" && !name.hasPrefix("decoder.") && !name.hasPrefix("bn.")
          && !name.hasPrefix("post_quant_conv.")
        {
          continue
        }
        if component == "vae" {
          let dst = try runtime.tensor(e.spec.shape)
          memcpy(dst.pointer, buffer.contents().advanced(by: e.offset), e.length)
          tensors[name] = dst
        } else {
          guard e.offset % 8 == 0 else { throw Failure("unexpected weight alignment \(name)") }
          tensors[name] = try Tensor(buffer, e.spec.shape, offset: e.offset)
        }
      }
    }
    residency?.commit()
    residency?.requestResidency()
  }
  func get(_ key: String) throws -> Tensor {
    guard let t = tensors[key] else { throw Failure("missing weight \(key)") }
    return t
  }
}
