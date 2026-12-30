import Foundation
import ResutMetal

// Foundation can collapse duplicate keys. Scan UTF-8 object members first,
// leaving grammar and value decoding to Foundation. Compare decoded key bytes.
func uniqueJSON(_ data: Data) throws -> Data {
  try data.withUnsafeBytes { (b: UnsafeRawBufferPointer) in
    var stack = [Set<Data>]()
    var i = 0
    while i < b.count {
      let c = b[i]
      i += 1
      switch c {
      case 0: throw Failure("expected UTF-8 JSON")
      case 123: stack.append([])
      case 125:
        guard stack.popLast() != nil else { throw Failure("unbalanced JSON") }
      case 34:
        let start = i
        var escaped = false
        while i < b.count && b[i] != 34 {
          if b[i] == 92 {
            escaped = true
            i += 1
          }
          i += 1
        }
        guard i < b.count else { throw Failure("unterminated JSON string") }
        let end = i
        i += 1
        while i < b.count && (b[i] == 32 || b[i] == 9 || b[i] == 10 || b[i] == 13) { i += 1 }
        if i < b.count && b[i] == 58 {
          let key =
            try escaped
            ? Data(JSONDecoder().decode(String.self, from: Data(b[(start - 1)...end])).utf8)
            : Data(b[start..<end])
          guard !stack.isEmpty, stack[stack.count - 1].insert(key).inserted else {
            throw Failure("duplicate JSON member")
          }
        }
      default: break
      }
    }
  }
  return data
}
