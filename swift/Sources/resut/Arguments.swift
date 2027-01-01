import Foundation
import ResutContracts
import ResutEngine

private func identifier(_ s: String, _ message: String = "invalid job or artifact ID") throws
  -> String
{
  guard s.range(of: #"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\z"#, options: .regularExpression) != nil
  else { throw invalid(message) }
  return s
}

private func page(_ args: ArraySlice<String>) throws -> Page {
  var limit: Int?
  var cursor: String?
  var args = args.makeIterator()
  while let flag = args.next() {
    guard let value = args.next() else { throw invalid("missing job list option value") }
    switch flag {
    case "--limit" where limit == nil:
      guard let n = Int(value), (1...100).contains(n) else {
        throw invalid("--limit must be an integer from 1 to 100")
      }
      limit = n
    case "--cursor" where cursor == nil: cursor = try identifier(value)
    default: throw invalid("unknown or duplicate job list option")
    }
  }
  return Page(limit ?? 25, after: cursor)
}

func serviceCommand(_ words: [String]) throws -> Command {
  let malformed = invalid("unknown or malformed command; see resut --help")
  if words.first == "generate" {
    var command = Command(.generate)
    (command.request, command.delivery) = try generate(words.dropFirst())
    return command
  }
  guard words.count >= 2 else { throw malformed }
  let rest = Array(words.dropFirst(2))
  switch (words[0], words[1]) {
  case ("job", "list"):
    var command = Command(.job_list)
    command.page = try page(rest[...])
    return command
  case ("job", let action) where ["status", "wait", "cancel"].contains(action):
    let events = rest.count == 3 && action == "wait" && rest.suffix(2) == ["--events", "jsonl"]
    guard rest.count == 1 || events else { throw malformed }
    var command = Command(
      action == "status" ? .job_status : action == "cancel" ? .job_cancel : .job_wait)
    command.job_id = try identifier(rest[0])
    if action == "wait" { command.events = events }
    return command
  case ("artifact", "inspect") where rest.count == 1,
    ("artifact", "export") where rest.count == 3 && rest[1] == "--directory":
    var command = Command(words[1] == "inspect" ? .artifact_inspect : .artifact_export)
    command.artifact_id = try identifier(rest[0])
    if rest.count == 3 {
      guard validPath(rest[2]) else { throw invalid("--directory must be an absolute UTF-8 path") }
      command.directory = rest[2]
    }
    return command
  case ("maintenance", let action) where rest.isEmpty:
    guard let op = Command.Tag(rawValue: "maintenance_" + action) else { throw malformed }
    return Command(op)
  case ("measurement", "lock") where rest.count == 3 && rest[1] == "--ttl-seconds":
    var command = Command(.measurement_lock)
    command.holder = try identifier(rest[0], "invalid measurement holder")
    guard let ttl = Int(rest[2]), (1...3600).contains(ttl) else {
      throw invalid("--ttl-seconds must be an integer from 1 to 3600")
    }
    command.ttl_seconds = ttl
    return command
  default: throw malformed
  }
}

func promptCount(_ words: ArraySlice<String>) throws -> PromptCount {
  var args = words.makeIterator()
  var flags = [String: String]()
  while let flag = args.next() {
    guard ["--model", "--revision", "--store-root"].contains(flag), flags[flag] == nil,
      let value = args.next(), !value.hasPrefix("--")
    else { throw invalid("unknown, duplicate or misplaced option; see resut --help") }
    flags[flag] = value
  }
  guard let model = flags["--model"] else { throw invalid("missing --model") }
  let revision = try modelRevision(model, flags["--revision"])
  guard let bundle = BundleSpec.all.first(where: { $0.model == model && $0.pin == revision }) else {
    throw StructuredError(
      .unsupported_capability, "model and revision are not a pinned bundle; use resut model list")
  }
  let limit = ProtocolLimits.defaults.request_bytes
  var data = Data()
  while let chunk = try FileHandle.standardInput.read(upToCount: limit + 1 - data.count) {
    data.append(chunk)
    guard data.count <= limit else {
      throw StructuredError(.size_limit_exceeded, "standard input exceeds 65536 bytes")
    }
  }
  guard let prompt = String(data: data, encoding: .utf8) else {
    throw invalid("standard input must be UTF-8")
  }
  let store = try ModelStore(
    root: flags["--store-root"], readOnly: true, operation: ResutEngine.Operation(),
    catalog: Catalog(bundle))
  return try Tokenizer.count(prompt, data: store.tokenizerData(), bundle: bundle)
}
