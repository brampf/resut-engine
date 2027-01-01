import Foundation
import ResutContracts

package struct Spec: Equatable, Sendable {
  package init(dtype: String, shape: [Int]) {
    self.dtype = dtype
    self.shape = shape
  }
  package let dtype: String, shape: [Int]
  package func byteCount() throws -> Int {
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
package struct Entry {
  package let spec: Spec, offset: Int, length: Int
}
package struct SafeFile {
  package let file: IsolatedFile, size: Int, entries: [String: Entry]
  package init(_ url: URL, expected: [String: Spec]? = nil) throws {
    try self.init(IsolatedFile(url), expected: expected)
  }
  package init(_ source: IsolatedFile, expected: [String: Spec]? = nil) throws {
    file = source
    size = source.size
    entries = try Self.header(size: size, expected: expected, read: source.read)
  }
  static func header(size: Int, expected: [String: Spec]?, read: (Int, Int) throws -> Data) throws
    -> [String: Entry]
  {
    guard size >= 10 else { throw Failure("invalid safetensors size") }
    let prefix = try read(0, 8)
    guard prefix.count == 8 else { throw Failure("short length prefix") }
    let n = prefix.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
    guard n > 1, n <= 1 << 20, n <= size - 8 else {
      throw Failure("invalid safetensors header length")
    }
    let header = try read(8, Int(n))
    guard header.first == 123, header.count == n else {
      throw Failure("invalid safetensors header")
    }
    return try parse(header, size: size, expected: expected)
  }
  package static func parse(_ header: Data, size: Int, expected: [String: Spec]?) throws -> [String:
    Entry]
  {
    guard var json = try JSONSerialization.jsonObject(with: uniqueJSON(header)) as? [String: Any]
    else {
      throw Failure("invalid tensor object")
    }
    if let metadata = json.removeValue(forKey: "__metadata__") {
      guard metadata is [String: String] else { throw Failure("invalid metadata") }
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
      let spec = try Spec(dtype: dtype, shape: ints(row["shape"]))
      let span = try ints(row["data_offsets"])
      let length = try spec.byteCount()
      guard span.count == 2, span[1] <= size - base, span[1] - span[0] == length,
        expected == nil || expected?[key] == spec
      else { throw Failure("invalid range or unexpected shape/dtype for \(key)") }
      table[key] = Entry(spec: spec, offset: base + span[0], length: length)
    }
    guard !table.isEmpty, expected == nil || table.count == expected?.count else {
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
  package func read(_ name: String) throws -> Data {
    guard let e = entries[name] else { throw Failure("missing tensor \(name)") }
    return try file.read(e.offset, e.length)
  }
}
