import Foundation
import ResutContracts
import Synchronization

final class Handlers: Sendable {
  private let group = DispatchGroup()
  private let live = Mutex<[Int32: Channel]>([:])
  func enter(_ channel: Channel) {
    group.enter()
    live.withLock { $0[channel.fd] = channel }
  }
  func leave(_ channel: Channel) {
    live.withLock { $0[channel.fd] = nil }
    group.leave()
  }
  func drain(seconds: Double = 5) {
    if group.wait(timeout: .now() + seconds) == .timedOut {
      live.withLock { for fd in $0.keys { shutdown(fd, SHUT_RDWR) } }
    }
  }
}

private func decode<T: Contract>(_ type: T.Type, _ data: Data) throws -> T {
  do { return try Wire.decode(type, data) } catch let e as StructuredError { throw e } catch {
    let message = String(describing: error)
    throw StructuredError(
      message.hasPrefix("unknown field") ? .unsupported_field : .invalid_input, message)
  }
}
extension Service {
  func handle(_ channel: Channel, until end: Double, reject: Bool = false, release: () -> Void = {})
  {
    func frame(_ deadline: Double) throws -> Data? {
      do { return try channel.read(limit: 65536, until: deadline) } catch let e as StructuredError
        where e.code == .size_limit_exceeded
      { throw e } catch { return nil }
    }
    var writing = false
    do {
      guard let helloData = try frame(end) else { return }
      let client = try decode(ClientHello.self, helloData)
      guard !reject else {
        throw StructuredError(
          .resource_refused, "daemon connection limit reached; close a watcher and retry")
      }
      let hello = ServerHello(client, capabilities())
      writing = true
      try channel.send(hello, until: end)
      writing = false
      if hello.selected_ipc == nil { return }
      guard let data = try frame(uptime() + 5) else { return }
      let request = try decode(IpcRequest.self, data)
      try execute(
        request.command, closed: { channel.closed },
        hold: { deadline in
          if deadline != nil { release() }
          try channel.waitForClose(until: deadline)
        }
      ) {
        writing = true
        try channel.send($0)
      }
    } catch {
      guard !writing else { return }
      let error =
        error as? StructuredError ?? StructuredError(.execution_failed, String(describing: error))
      try? channel.send(IpcResponse(error))
    }
  }
  func serve(_ listener: Int32) throws {
    let connections = Handlers()
    let workerDone = DispatchGroup()
    let slots = DispatchSemaphore(value: config.caps.limits.concurrent_connections)
    let overflow = DispatchSemaphore(value: 1)
    let signals = [SIGINT, SIGTERM].map { sig in
      signal(sig, SIG_IGN)
      let s = DispatchSource.makeSignalSource(signal: sig, queue: .global())
      s.setEventHandler { [self] in shutdown() }
      s.resume()
      return s
    }
    workerDone.enter()
    Thread.detachNewThread { [self] in
      worker()
      workerDone.leave()
    }
    defer {
      shutdown()
      workerDone.wait()
      connections.drain()
      for s in signals { s.cancel() }
    }
    func acceptOne() throws {
      try expire()
      var p = pollfd(fd: listener, events: Int16(POLLIN), revents: 0)
      let n = poll(&p, 1, 25)
      if n == 0 || (n < 0 && errno == EINTR) { return }
      guard n > 0 else { throw Failure("listener poll failed") }
      let fd = accept(listener, nil, nil)
      if fd < 0 && [EINTR, EAGAIN, ECONNABORTED].contains(errno) { return }
      guard fd >= 0 else { throw Failure("accept failed") }
      _ = fcntl(fd, F_SETFD, FD_CLOEXEC)
      let deadline = uptime() + 5
      guard let channel = try? Channel(FileHandle(fileDescriptor: fd, closeOnDealloc: true)) else {
        return
      }
      let reject = slots.wait(timeout: .now()) != .success
      if reject && overflow.wait(timeout: .now()) != .success { return }
      connections.enter(channel)
      Thread.detachNewThread { [self] in
        var released = false
        defer {
          if !released { (reject ? overflow : slots).signal() }
          connections.leave(channel)
        }
        autoreleasepool {
          handle(channel, until: deadline, reject: reject) {
            released = true
            slots.signal()
          }
        }
      }
    }
    while !stopped { try autoreleasepool(invoking: acceptOne) }
    if failed { throw Failure("job worker failed") }
  }
}
package func serveLocal(_ profiles: [ModelProfile]) throws {
  let endpoint = try Endpoint()
  let config = try ServiceConfig(ProcessInfo.processInfo.environment, Capabilities.offline())
  _ = try config.store()  // Validate root separation before creating the endpoint.
  try endpoint.listen { fd in
    let service = try Service(config, endpoint.data, profiles: profiles)
    try service.serve(fd)
  }
}
