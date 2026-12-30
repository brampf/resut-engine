import Foundation
import ResutContracts

private func decode<T: Contract>(_ type: T.Type, _ data: Data) throws -> T {
  do { return try Wire.decode(type, data) } catch let e as StructuredError { throw e } catch {
    let message = String(describing: error)
    throw StructuredError(
      message.hasPrefix("unknown field") ? .unsupported_field : .invalid_input, message)
  }
}
extension Service {
  func handle(_ channel: Channel, until end: Double, reject: Bool = false) {
    do {
      let client = try decode(ClientHello.self, channel.read(limit: 65536, until: end))
      guard !reject else {
        throw StructuredError(
          .resource_refused, "daemon connection limit reached; close a watcher and retry")
      }
      let hello = ServerHello(client, capabilities())
      try channel.send(hello, until: end)
      if hello.selected_ipc == nil { return }
      let request = try decode(IpcRequest.self, channel.read(limit: 65536, until: uptime() + 5))
      try execute(request.command, closed: { channel.closed }) { try channel.send($0) }
    } catch {
      let error =
        error as? StructuredError ?? StructuredError(.execution_failed, String(describing: error))
      try? channel.send(IpcResponse(error))
    }
  }
  func serve(_ listener: Int32, make: @escaping @Sendable () throws -> any Generator) throws {
    let connections = DispatchGroup()
    let slots = DispatchSemaphore(value: config.caps.limits.concurrent_connections)
    let overflow = DispatchSemaphore(value: 1)
    let signals = [SIGINT, SIGTERM].map { sig in
      signal(sig, SIG_IGN)
      let s = DispatchSource.makeSignalSource(signal: sig, queue: .global())
      s.setEventHandler { [self] in shutdown() }
      s.resume()
      return s
    }
    connections.enter()
    Thread.detachNewThread { [self] in
      worker(make: make)
      connections.leave()
    }
    defer {
      shutdown()
      connections.wait()
      for s in signals { s.cancel() }
    }
    while !stopped {
      try expire()
      var p = pollfd(fd: listener, events: Int16(POLLIN), revents: 0)
      let n = poll(&p, 1, 25)
      if n == 0 || (n < 0 && errno == EINTR) { continue }
      guard n > 0 else { throw Failure("listener poll failed") }
      let fd = accept(listener, nil, nil)
      if fd < 0 && [EINTR, EAGAIN, ECONNABORTED].contains(errno) { continue }
      guard fd >= 0 else { throw Failure("accept failed") }
      _ = fcntl(fd, F_SETFD, FD_CLOEXEC)
      let deadline = uptime() + 5
      guard let channel = try? Channel(FileHandle(fileDescriptor: fd, closeOnDealloc: true)) else {
        continue
      }
      let reject = slots.wait(timeout: .now()) != .success
      if reject && overflow.wait(timeout: .now()) != .success { continue }
      connections.enter()
      Thread.detachNewThread { [self] in
        defer {
          (reject ? overflow : slots).signal()
          connections.leave()
        }
        autoreleasepool { handle(channel, until: deadline, reject: reject) }
      }
    }
    if failed { throw Failure("job worker failed") }
  }
}
package func serveLocal(_ make: @escaping @Sendable () throws -> any Generator) throws {
  let endpoint = try Endpoint()
  let config = try ServiceConfig(ProcessInfo.processInfo.environment, Capabilities.offline())
  _ = try config.store()  // Validate root separation before creating the endpoint.
  try endpoint.listen { fd in
    let service = try Service(config, endpoint.data)
    try service.serve(fd, make: make)
  }
}
