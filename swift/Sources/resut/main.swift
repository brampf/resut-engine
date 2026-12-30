import Foundation
import ResutContracts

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
  switch words {
  case ["--version"]: try output(BuildIdentity.current())
  case ["capabilities"]: try output(Capabilities.offline())
  case ["hardware"]: try output(IpcResponse.hardware())
  case ["status"], ["stop"]: try output(DaemonStatus.stopped())
  default:
    _ = try serviceCommand(words)
    throw StructuredError(.unavailable, "daemon is stopped; run resut start")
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
