import Foundation
import ResutContracts
import ResutEngine

let usage = """
  Usage:
    resut model list [--limit N] [--cursor CURSOR] [--rehash]
    resut model inspect MODEL --revision SHA [--rehash]
    resut model download SOURCE [--plan | --offline] [--precision bf16]
    resut model convert MODEL --revision SHA [--precision bf16]
    resut model remove MODEL --revision SHA [--precision bf16|u8|u4 | --originals | --partial]
    resut model import MODEL --revision SHA --directory PATH
    Model commands accept [--store-root PATH] [--json | --events jsonl].
    Qwen-Image-2.1-Turbo is the recommended Qwen model (8 fixed steps).
    Qwen-Image-2.1 remains available with 40 fixed steps.
  resut start|stop|status|capabilities|hardware|--version [--json]
    resut prompt count --model MODEL --revision SHA [--store-root PATH] [--json]
      Read the description from standard input as UTF-8.
    resut generate --request ABSOLUTE_PATH [--detach | --events jsonl] [--json]
    resut job list [--limit N] [--cursor ID] [--json]
    resut job status|cancel ID [--json]
    resut job wait ID [--events jsonl] [--json]
    resut artifact inspect ID [--json]
    resut artifact export ID --directory ABSOLUTE_DIR [--json]
    resut maintenance status|drain|resume|lock|health [--json]
    resut measurement lock HOLDER --ttl-seconds N [--json]
  """

func invalid(_ message: String) -> StructuredError { .init(.invalid_input, message) }

func generate(_ args: ArraySlice<String>) throws -> (GenerationRequest, Delivery) {
  var path: String?
  var delivery: Delivery?
  var options = args.makeIterator()
  while let flag = options.next() {
    switch flag {
    case "--request" where path == nil: path = options.next()
    case "--detach" where delivery == nil: delivery = .detach
    case "--events" where delivery == nil && options.next() == "jsonl": delivery = .events
    default: throw invalid("expected --request FILE and at most one of --detach or --events jsonl")
    }
  }
  guard let path else { throw invalid("missing --request") }
  return try (.read(path), delivery ?? .wait)
}

func output<T: Contract>(_ value: T) throws {
  try FileHandle.standardOutput.write(contentsOf: Wire.encode(value) + Data([10]))
}

func run(_ args: [String]) throws {
  if args == ["--help"] || args == ["model", "--help"] {
    print(usage)
    return
  }
  if args.first == "model" {
    try modelCommand(Array(args.dropFirst()))
    return
  }
  let words = args.filter { $0 != "--json" }
  guard args.count - words.count <= 1 else { throw invalid("duplicate --json") }
  func printWarnings(_ outcome: JobOutcome?) {
    guard !args.contains("--json") else { return }
    for warning in outcome?.warnings ?? [] {
      try? FileHandle.standardError.write(contentsOf: Data("Warning: \(Client.warningMessage(warning))\n".utf8))
    }
  }
  switch words {
  case _ where words.starts(with: ["prompt", "count"]):
    try output(promptCount(words.dropFirst(2)))
  case ["--version"]: try output(BuildIdentity.current())
  case ["start"], ["stop"], ["status"]: try output(Client.lifecycle(words[0]))
  case ["capabilities"]:
    var command = Command(.model_list)
    command.page = Page(100, after: nil)
    _ = try Client.connect().call(command)
    try output(Client.connect().capabilities)
  default:
    let command = try words == ["hardware"] ? Command(.hardware) : serviceCommand(words)
    let client = try Client.connect()
    if [.maintenance_lock, .measurement_lock].contains(command.op) {
      var started = false
      do {
        try client.hold(command) {
          try output($0)
          started = true
        }
      } catch  where started {
        FileHandle.standardError.write(Data((String(describing: error) + "\n").utf8))
        exit(storeError(error).code.exitCode)
      }
      return
    }
    let delivery: Delivery? =
      command.op == .job_wait ? (command.events == true ? .events : .wait) : command.delivery
    guard let delivery else {
      let r = try client.call(command)
      if let status = r.reply.status { try output(status) } else { try output(r) }
      printWarnings(r.reply.job?.outcome)
      return
    }
    try client.request(command)
    var streaming = false
    do {
      while true {
        let reply = try client.receive(
          timeout: delivery == .detach ? 1800 : Double.infinity, events: delivery == .events
        ).reply
        if let submission = reply.submission, delivery == .detach {
          try output(submission)
          return
        }
        if let result = reply.result, delivery == .wait {
          try output(result)
          printWarnings(result.outcome)
          exit(result.outcome.exitCode)
        }
        guard let event = reply.event, delivery == .events else {
          throw StructuredError(.incompatible_version, "unexpected generation response")
        }
        streaming = true
        try output(event)
        if let result = event.event.result { exit(result.outcome.exitCode) }
      }
    } catch  where streaming {
      let e =
        error as? StructuredError ?? StructuredError(.execution_failed, String(describing: error))
      FileHandle.standardError.write(Data((e.message + "\n").utf8))
      exit(e.code.exitCode)
    }
  }
}

do {
  for index in 1..<Int(CommandLine.argc) {
    guard let arg = CommandLine.unsafeArgv[index], String(validatingCString: arg) != nil else {
      throw invalid("arguments must be UTF-8")
    }
  }
  try run(Array(CommandLine.arguments.dropFirst()))
} catch {
  let failure =
    error as? StructuredError ?? StructuredError(.execution_failed, String(describing: error))
  do { try output(failure) } catch {
    FileHandle.standardError.write(Data("write structured error: \(error)\n".utf8))
  }
  exit(failure.code.exitCode)
}
