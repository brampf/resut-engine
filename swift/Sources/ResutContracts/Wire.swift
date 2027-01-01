import CoreFoundation
import Foundation

package struct WireError: Error, CustomStringConvertible {
  package let description: String
  package init(_ message: String) { description = message }
}

package protocol Contract: Codable, Sendable {
  static var schema: String { get }
}

extension ErrorCode {
  package var exitCode: Int32 {
    switch self {
    case .invalid_input, .unsafe_path: 2
    case .unsupported_field, .unsupported_capability, .incompatible_version: 3
    case .unavailable, .not_found, .permission_denied: 4
    case .execution_failed, .integrity_failed, .deadline_exceeded: 5
    case .cancelled, .interrupted: 6
    case .queue_full, .resource_refused, .size_limit_exceeded: 7
    }
  }
}

extension StructuredError: Error {
  package init(_ code: ErrorCode, _ message: String, field: String? = nil) {
    var context = ErrorContext()
    context.field = field
    let clean = message.replacingOccurrences(of: "\0", with: "\\0")
    self.init(
      error_revision: 1, code: code, message: String(clean.unicodeScalars.prefix(4096)),
      retryable: false, context: context)
  }
}

extension JobOutcome {
  package var exitCode: Int32 { error?.code.exitCode ?? 0 }
}

extension RevisionRange {
  package func select(_ supported: [Int]) -> Int? {
    supported.filter { min <= $0 && $0 <= max }.max()
  }
}

extension ProtocolLimits {
  package static let defaults = ProtocolLimits(
    request_bytes: 65536, response_bytes: 1_048_576,
    event_bytes: 65536, waiting_jobs: 16, concurrent_connections: 32, handshake_timeout_ms: 5000,
    frame_timeout_ms: 5000, rpc_timeout_ms: 30000, startup_timeout_ms: 30000,
    queue_timeout_ms: 3_600_000, job_timeout_ms: 1_800_000, drain_timeout_ms: 60000)
}

package enum Wire {
  private struct Revision: Decodable { let bundle_revision: UInt32 }
  static func limit(_ name: String) -> Int {
    switch name {
    case "v1/evidence-bundle", "v2/evidence-bundle": 16 << 20
    case "v1/client-hello", "v1/ipc-request", "v1/generation-request", "v1/job-event":
      65536
    default: 1 << 20
    }
  }

  // All external documents enter here. Codable alone ignores unknown members
  // and cannot detect duplicates after a keyed container has been constructed.
  package static func decode<T: Contract>(_ type: T.Type, _ data: Data) throws -> T {
    guard data.count <= limit(T.schema) else {
      throw StructuredError(.size_limit_exceeded, "document exceeds size limit")
    }
    guard !data.starts(with: [239, 187, 191]) else { throw WireError("unexpected BOM") }
    let raw = try uniqueJSON(data)
    if T.schema.hasSuffix("/evidence-bundle") {
      let revision = try JSONDecoder().decode(Revision.self, from: raw).bundle_revision
      guard revision > 0 else { throw WireError("invalid InterfaceRevision") }
      guard T.schema.hasPrefix("v\(revision)/") else {
        throw StructuredError(
          .incompatible_version, "unsupported evidence bundle revision \(revision)")
      }
    }
    let object = try JSONSerialization.jsonObject(with: raw)
    if type == GenerationRequest.self, let request = object as? [String: Any] {
      try checkRevision(request)
    } else if type == IpcRequest.self, let fields = object as? [String: Any],
      let command = fields["command"] as? [String: Any], command["op"] as? String == "generate",
      let request = command["request"] as? [String: Any]
    {
      try checkRevision(request)
    }
    _ = try Schema(T.schema).render(object)
    return try JSONDecoder().decode(type, from: raw)
  }

  private static func checkRevision(_ request: [String: Any]) throws {
    guard let number = request["request_revision"] as? NSNumber,
      CFGetTypeID(number) != CFBooleanGetTypeID(), let revision = number as? UInt64
    else { throw WireError("invalid request_revision") }
    guard revision == 1 else {
      var error = StructuredError(
        .incompatible_version,
        "Request revision \(revision) is not supported. This Engine accepts revision 1.",
        field: "/request_revision")
      error.context.supported_revisions = [1]
      throw error
    }
  }

  package static func encode<T: Contract>(_ value: T) throws -> Data {
    let object = try JSONSerialization.jsonObject(with: JSONEncoder().encode(value))
    let data = try Data(Schema(T.schema).render(object, output: true).utf8)
    guard data.count <= limit(T.schema) else {
      throw StructuredError(.size_limit_exceeded, "document exceeds size limit")
    }
    return data
  }
}

// Only the vocabulary used in the Engine's self-contained schemas. Both
// directions check the same scalar rules, tagged alternatives and transitions.
private struct Schema {
  typealias Object = [String: Any]
  let root: Object
  let defs: [String: Object]
  init(_ name: String) throws {
    let path = name as NSString
    guard let url = Bundle.module.url(
      forResource: path.lastPathComponent + ".schema", withExtension: "json",
      subdirectory: path.deletingLastPathComponent)
    else { throw WireError("missing schema " + name) }
    guard let doc = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? Object
    else { throw WireError("invalid schema") }
    root = doc
    defs = doc["$defs"] as? [String: Object] ?? [:]
  }
  func render(_ object: Any, output: Bool = false) throws -> String {
    try visit(object, root, root["title"] as? String ?? "", output)
  }
  func quote(_ s: String) throws -> String {
    let encoder = JSONEncoder()
    encoder.outputFormatting = .withoutEscapingSlashes
    return try String(decoding: encoder.encode(s), as: UTF8.self)
  }
  func visit(_ x: Any, _ rule: Object, _ name: String, _ output: Bool) throws -> String {
    let bad = WireError("invalid " + name)
    if let ref = rule["$ref"] as? String {
      let key = String(ref.dropFirst(8))
      guard let target = defs[key] else { throw bad }
      return try visit(x, target, key, output)
    }
    if let choices = rule["anyOf"] as? [Object] {
      if choices.last?["type"] as? String == "null" {
        return x is NSNull ? "null" : try visit(x, choices[0], name, output)
      }
      for option in choices {
        if let result = try? visit(x, option, name, output) { return result }
      }
      throw bad
    }
    if let choices = rule["oneOf"] as? [Object] {
      guard let fields = x as? Object else { throw bad }
      // Every alternative here is distinguished by one constant (including
      // the source state on lifecycle edges).
      for option in choices {
        guard let props = option["properties"] as? [String: Object],
          props.contains(where: { key, r in
            guard let tag = r["const"] as? String else { return false }
            return fields[key] as? String == tag
          })
        else { continue }
        if option["type"] != nil { return try visit(x, option, name, output) }
        guard let to = fields["to"] as? String,
          (props["to"]?["enum"] as? [String])?.contains(to) == true
        else { throw bad }
        return try visit(x, rule.filter { $0.key != "oneOf" }, name, output)
      }
      throw bad
    }
    let types = rule["type"] as? [String] ?? [rule["type"] as? String ?? ""]
    if x is NSNull && types.contains("null") { return "null" }
    switch types.first {
    case "object":
      guard let fields = x as? Object else { throw bad }
      let props = rule["properties"] as? [String: Object] ?? [:]
      let required = rule["required"] as? [String] ?? []
      let extra = rule["additionalProperties"] as? Object
      let keys = order(name, required, extra == nil ? Array(props.keys) : Array(fields.keys))
      if extra == nil, let unknown = fields.keys.sorted().first(where: { props[$0] == nil }) {
        let expected = keys.map { "`\($0)`" }.joined(separator: ", ")
        throw WireError("unknown field `\(unknown)`, expected one of " + expected)
      }
      var parts = [String]()
      for key in keys {
        if let keyRule = rule["propertyNames"] as? Object {
          _ = try visit(key, keyRule, key, false)
        }
        guard let sub = props[key] ?? extra else { throw bad }
        let null =
          output
          && ["active_job", "next_cursor", "manifest"].contains(key)
        guard let value = fields[key] ?? (null ? NSNull() : nil) else {
          if required.contains(key) { throw WireError("missing field `\(key)`") }
          continue
        }
        let part = try visit(value, sub, key, output)
        if output {
          if !required.contains(key) && (part == "{}" || part == "[]")
            && ["optimizations", "digests", "tensors", "measurements"].contains(key)
          {
            continue
          }
          parts.append(try quote(key) + ":" + part)
        }
      }
      return "{" + parts.joined(separator: ",") + "}"
    case "array":
      guard let items = x as? [Any], let sub = rule["items"] as? Object else { throw bad }
      return "[" + (try items.map { try visit($0, sub, name, output) }).joined(separator: ",") + "]"
    case "string":
      guard let s = x as? String else { throw bad }
      let n = s.unicodeScalars.count
      guard n >= (rule["minLength"] as? Int ?? 0), n <= (rule["maxLength"] as? Int ?? Int.max)
      else { throw bad }
      if let pattern = rule["pattern"] as? String {
        let regex = try NSRegularExpression(pattern: pattern)
        let range = NSRange(s.startIndex..., in: s)
        guard regex.firstMatch(in: s, range: range)?.range == range else { throw bad }
      }
      if let choices = rule["enum"] as? [String], !choices.contains(s) {
        let options = choices.map { "`\($0)`" }.joined(separator: ", ")
        throw WireError(
          "unknown variant `\(s)`, expected " + (choices.count == 1 ? "" : "one of ") + options)
      }
      return output ? try quote(s) : ""
    case "boolean", "integer", "number":
      guard let n = x as? NSNumber else { throw bad }
      let boolean = CFGetTypeID(n) == CFBooleanGetTypeID()
      guard boolean == (types.first == "boolean") else { throw bad }
      if boolean { return n.boolValue ? "true" : "false" }
      let v = n.doubleValue
      guard v.isFinite else { throw bad }
      if types.first == "number" { return String(v) }
      guard v.rounded() == v, v >= (rule["minimum"] as? Double ?? 0),
        v <= (rule["maximum"] as? Double ?? Double(UInt64.max))
      else { throw bad }
      return String(n.uint64Value)
    default: throw bad
    }
  }

  // Required arrays preserve declaration order. Optional fields interleaved
  // with required fields need their original serde positions.
  func order(_ name: String, _ required: [String], _ keys: [String]) -> [String] {
    let known: String =
      switch name {
      case "GenerationParameters": "steps guidance scheduler precision optimizations"
      case "ErrorContext":
        "supported_models field job_id model resource limit retry_after_ms supported_revisions"
      case "ModelCapability":
        "license store_bytes cache_bytes installed_precisions original_bytes partial_bytes model revision state tasks profiles precision schedulers optimizations width height max_image_area max_prompt_tokens admissible_max_square steps guidance"
      case "ModelSummary":
        "license cache_bytes installed_precisions original_bytes partial_bytes model revision state store_bytes referenced"
      case "InstalledPrecision": "source precision profile state store_bytes admissible_max_square"
      case "DaemonStatus":
        "state engine active_job waiting_jobs maintenance_locked measurement_lease"
      default: ""
      }
    let first = known.isEmpty ? required : known.split(separator: " ").map(String.init)
    return first + keys.filter { !first.contains($0) }.sorted()
  }
}
