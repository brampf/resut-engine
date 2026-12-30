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
  let file: IsolatedFile, size: Int, entries: [String: Entry]
  init(_ url: URL, expected: [String: Spec]? = nil) throws {
    try self.init(IsolatedFile(url), expected: expected)
  }
  init(_ source: IsolatedFile, expected: [String: Spec]? = nil) throws {
    file = source
    size = source.size
    let prefix = try source.read(0, 8)
    let n = prefix.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
    guard n > 1, n <= 1 << 20, n <= size - 8 else {
      throw Failure("invalid safetensors header length")
    }
    let header = try source.read(8, Int(n))
    guard header.first == 123 else { throw Failure("invalid safetensors header") }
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
    return try file.read(e.offset, e.length)
  }
}
struct Snapshot {
  let root: URL
  private(set) var active = Set<String>()
  var roles = [String: [String: Spec]]()
  private let receipts: Receipts
  private let assets: [Asset]
  static let manifest = "crates/model-store/src/flux-assets.json"
  init(_ url: URL, receipts location: URL = URL(fileURLWithPath: "build/swift-receipts")) throws {
    struct Manifest: Decodable { let assets: [Asset] }
    assets = try JSONDecoder().decode(
      Manifest.self, from: Data(contentsOf: URL(fileURLWithPath: Self.manifest))
    ).assets
    receipts = try Receipts(location)
    root = url
    let table = try String(
      contentsOfFile: "docs/specs/flux2-klein-4b-tensor-roles.tsv", encoding: .utf8)
    for line in table.split(separator: "\n").dropFirst() {
      let p = line.split(separator: "\t").map(String.init)
      guard p.count == 6 else { throw Failure("invalid tensor role") }
      if p[4] == "alternate" { continue }
      if p[4] == "active" { active.insert(p[1]) }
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
  private func asset(_ path: String) throws -> IsolatedFile {
    guard let pin = assets.first(where: { $0.path == path }) else {
      throw Failure("missing pin " + path)
    }
    let file = try IsolatedFile(root.appendingPathComponent(path), expectedSize: pin.bytes)
    try receipts.authenticate(file, pin)
    return file
  }
  func tokenizer() throws -> Tokenizer {
    let file = try asset("tokenizer/tokenizer.json")
    return try Tokenizer(data: file.read(0, file.size))
  }
  func files(_ component: String) throws -> [SafeFile] {
    try roles.keys.sorted().filter { $0.hasPrefix(component + "/") }.map {
      try SafeFile(asset($0), expected: roles[$0])
    }
  }
}
struct Weights {
  var tensors = [String: Tensor]()
  var mapped = 0
  init(_ runtime: Runtime, _ snapshot: Snapshot, _ component: String) throws {

    for file in try snapshot.files(component) {
      let buffer = try file.file.buffer(runtime)
      if component != "vae" && file.file.clone != nil {
        mapped += file.size
      }
      for (name, e) in file.entries where snapshot.active.contains(name) {
        guard e.spec.dtype == "BF16" else { throw Failure("unsupported active coefficient") }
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
  }
  func get(_ key: String) throws -> Tensor {
    guard let t = tensors[key] else { throw Failure("missing weight \(key)") }
    return t
  }
}
