import Foundation
import ResutContracts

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
