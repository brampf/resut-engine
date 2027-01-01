import Foundation
import ResutContracts

package struct Client {
  package static func warningMessage(_ warning: String) -> String {
    warning.replacing(#/^[a-z][a-z0-9_]*: /#, with: "")
  }

  let socket: Channel
  package let capabilities: Capabilities
  init(_ channel: Channel) throws {
    socket = channel
    let end = uptime() + 5
    try socket.send(ClientHello.current, until: end)
    let data = try socket.read(until: end)
    if let e = (try? Wire.decode(IpcResponse.self, data))?.reply.error { throw e }
    guard let hello = try? Wire.decode(ServerHello.self, data) else {
      throw StructuredError(.incompatible_version, "invalid server hello")
    }
    if let e = hello.error { throw e }
    guard hello.selected_ipc == 1 else {
      throw StructuredError(.incompatible_version, "server selected an unsupported IPC revision")
    }
    capabilities = hello.capabilities
  }
  package static func connect() throws -> Client {
    guard let c = try Endpoint().connect() else { throw stoppedError }
    return try Client(c)
  }
  package func hold(_ command: Command, granted: (DaemonStatus) throws -> Void) throws {
    try socket.send(IpcRequest(command))
    guard let status = try receive().reply.status else {
      throw StructuredError(.incompatible_version, "daemon returned an unexpected status response")
    }
    try granted(status)
    try socket.waitForClose()
  }
  package func request(_ command: Command) throws {
    try socket.send(IpcRequest(command))
    if shutdown(socket.fd, SHUT_WR) != 0 && errno != ENOTCONN && errno != EINVAL {
      throw stoppedError
    }
  }
  package func receive(timeout: Double = 30, events: Bool = false) throws -> IpcResponse {
    let data = try socket.read(limit: events ? 65536 : 1 << 20, until: uptime() + timeout)
    guard let response = try? Wire.decode(IpcResponse.self, data) else {
      throw StructuredError(.incompatible_version, "invalid daemon response")
    }
    if let error = response.reply.error { throw error }
    return response
  }
  package func call(_ command: Command) throws -> IpcResponse {
    try request(command)
    return try receive(
      timeout: command.op == .stop
        ? 65 : [.model_list, .model_inspect].contains(command.op) ? 1800 : 30)
  }
  package static func lifecycle(_ action: String) throws -> DaemonStatus {
    let endpoint = try Endpoint()
    func status(_ c: Channel) throws -> DaemonStatus {
      guard
        let result = try Client(c).call(Command(action == "stop" ? .stop : .status)).reply.status
      else {
        throw StructuredError(
          .incompatible_version, "daemon returned an unexpected status response")
      }
      return result
    }
    if let c = try endpoint.connect() {
      var result = try status(c)
      if action == "stop" {
        let end = uptime() + 6
        while try endpoint.held() {
          guard uptime() < end else {
            throw StructuredError(
              .deadline_exceeded, "daemon did not release its endpoint after draining")
          }
          usleep(25000)
        }
        result.state = .stopped
      }
      return result
    }
    guard action == "start" else { return try .stopped() }
    _ = try ModelStore(root: nil, readOnly: true, operation: Operation())
    let root = try endpoint.dataDirectory()
    guard let binary = Bundle.main.executableURL
    else { throw stoppedError }
    let child = Process()
    child.executableURL = binary.deletingLastPathComponent().appendingPathComponent("resutd")
    child.arguments = ["--serve-local"]
    child.standardInput = FileHandle.nullDevice
    child.standardOutput = FileHandle.nullDevice
    child.standardError = try root.serviceFile("daemon.log", O_CREAT | O_WRONLY | O_APPEND)
    try child.run()
    let end = uptime() + 30
    while uptime() < end {
      if let channel = try? endpoint.connect(), let result = try? status(channel) { return result }
      if !child.isRunning, try !endpoint.held() {
        throw StructuredError(
          .unavailable,
          "resutd exited during startup (exit status: \(child.terminationStatus)); see daemon.log in the Engine data root"
        )
      }
      usleep(25000)
    }
    throw startupTimeout
  }
  static let startupTimeout = StructuredError(
    .unavailable, "daemon startup deadline exceeded; see daemon.log in the Engine data root")
}
