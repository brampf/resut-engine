import Foundation
import ResutContracts
import Testing

@testable import ResutEngine

private func config(_ t: Sandbox) throws -> ServiceConfig {
  let data = try Data(contentsOf: URL(fileURLWithPath: "schemas/fixtures/capabilities.json"))
  struct Example: Decodable { let instance: Capabilities }
  let json = try #require((JSONSerialization.jsonObject(with: data) as? [Any])?.first)
  let caps = try JSONDecoder().decode(
    Example.self, from: JSONSerialization.data(withJSONObject: json)
  ).instance
  var env = t.env
  env["RESUT_WAITING_JOBS"] = "1"
  return try ServiceConfig(env, caps, pressure: { nil })
}
private func generation(_ delivery: Delivery = .detach, _ prompt: String = "ok") throws -> Command {
  var c = Command(.generate)
  c.delivery = delivery
  c.request = try Wire.decode(
    GenerationRequest.self, Data(contentsOf: URL(fileURLWithPath: "tests/fixtures/g5c/pear.json")))
  c.request?.prompt = prompt
  return c
}
private func run(_ s: Service, _ command: Command) throws -> [Reply] {
  var replies = [Reply]()
  try s.execute(command) { r in
    replies.append(try Wire.decode(IpcResponse.self, Wire.encode(r)).reply)
  }
  return replies
}
private final class Fake: Generator {
  let started: DispatchSemaphore
  init(_ started: DispatchSemaphore) { self.started = started }
  func load(checkpoint: () throws -> Void) throws { try checkpoint() }
  func generate(_ r: GenerationRequest, checkpoint: (ResutContracts.Event?) throws -> Void) throws
    -> Data
  {
    if r.prompt == "fail" { throw Failure("injected") }
    if r.prompt == "hold" {
      started.signal()
      for _ in 0..<500 {
        usleep(10000)
        try checkpoint(nil)
      }
    }
    try checkpoint(.init("denoiser", 1, 1))
    return bytes
  }
}
@Test func daemonQueue() throws {
  let t = Sandbox()
  defer { t.clean() }
  let s = try Service(config(t), t.root, simulated: true)
  let started = DispatchSemaphore(value: 0)
  let done = DispatchSemaphore(value: 0)
  Thread.detachNewThread {
    s.worker { Fake(started) }
    done.signal()
  }
  defer {
    s.shutdown()
    #expect(done.wait(timeout: .now() + 7) == .success)
  }
  let active = try #require(run(s, generation(.detach, "hold")).first?.submission?.job_id)
  try #require(started.wait(timeout: .now() + 4) == .success)
  let queued = try #require(run(s, generation()).first?.submission?.job_id)
  #expect(try run(s, Command(.status)).first?.status?.active_job == active)
  #expect(throws: StructuredError.self) { try run(s, generation()) }
  var c = Command(.job_cancel)
  c.job_id = queued
  #expect(try run(s, c).first?.job?.state == .cancelled)
  c.job_id = active
  #expect(try run(s, c).first?.job?.state == .cancelling)
  c = Command(.job_wait)
  c.job_id = active
  c.events = false
  #expect(try run(s, c).first?.result?.outcome.state == .cancelled)
  #expect(try run(s, generation(.wait, "fail")).last?.result?.outcome.state == .failed)
  let events = try run(s, generation(.events)).compactMap { $0.event }
  #expect(events.map { $0.sequence } == Array(0..<events.count))
  let result = try #require(events.last?.event.result)
  #expect(result.outcome.state == .succeeded)
  c.events = true
  c.job_id = result.job_id
  #expect(try run(s, c).count == 1)
  var list = Command(.job_list)
  list.page = Page(1, after: nil)
  #expect(try run(s, list).first?.next_cursor == active)
  list.page = Page(1, after: active)
  #expect(try run(s, list).first?.jobs?.first?.job_id == queued)
  var export = Command(.artifact_export)
  export.artifact_id = try #require(result.outcome.outputs?.first?.id)
  export.directory = t.base.path
  let path = try #require(run(s, export).first?.path)
  #expect(try Data(contentsOf: t.base.appendingPathComponent(path)) == bytes)
  #expect(throws: StructuredError.self) { try run(s, export) }
  export.directory = t.base.path + "/alias"
  try FileManager.default.createSymbolicLink(
    atPath: t.base.path + "/alias", withDestinationPath: t.root)
  #expect(throws: StructuredError.self) { try run(s, export) }
  try Data([0]).write(to: URL(fileURLWithPath: t.root + "/objects/" + path))
  var inspect = Command(.artifact_inspect)
  inspect.artifact_id = export.artifact_id
  #expect(throws: StructuredError.self) { try run(s, inspect) }
}
@Test func recoverAndExpire() throws {
  let t = Sandbox()
  defer { t.clean() }
  var cfg = try config(t)
  cfg.caps.limits.queue_timeout_ms = 1
  let id: String
  do {
    let service = try Service(cfg, t.root, simulated: true)
    id = try #require(run(service, generation()).first?.submission?.job_id)
    #expect(throws: (any Error).self) { try History(t.root) }
    let d = try t.dir(t.root + "/objects")
    for name in [".pending-png", "keep.png", String(repeating: "0", count: 64) + ".png"] {
      _ = try d.file(name, O_CREAT | O_RDWR)
    }
    withExtendedLifetime(service) {}
  }
  let s = try Service(cfg, t.root, simulated: true)
  #expect(try FileManager.default.contentsOfDirectory(atPath: t.root + "/objects") == ["keep.png"])
  var status = Command(.job_status)
  status.job_id = id
  #expect(try run(s, status).first?.job?.state == .interrupted)
  status.job_id = try #require(run(s, generation()).first?.submission?.job_id)
  usleep(3000)
  try s.expire()
  #expect(try run(s, status).first?.job?.outcome?.error?.code == .deadline_exceeded)
  #expect(throws: StructuredError.self) { try Plan.klein(512, 512, budget: 14_078_577_094) }
}
@Test func socketFrames() throws {
  let t = Sandbox()
  defer { t.clean() }
  let s = try Service(config(t), t.root, simulated: true)
  var old = ClientHello.current
  old.ipc.min = 2
  old.ipc.max = 2
  #expect(ServerHello(old, s.capabilities()).error?.code == .incompatible_version)
  var pair = [Int32](repeating: 0, count: 2)
  try #require(socketpair(AF_UNIX, SOCK_STREAM, 0, &pair) == 0)
  let files = pair.map { FileHandle(fileDescriptor: $0, closeOnDealloc: true) }
  let a = try Channel(files[0])
  let b = try Channel(files[1])
  Thread.detachNewThread { s.handle(b, until: uptime() + 3) }
  let client = try Client(a)
  #expect(try client.call(Command(.status)).reply.status?.state == .ready)
  try files[1].write(contentsOf: Data([0, 1, 0, 1]))
  #expect(throws: StructuredError.self) { try a.read(limit: 65536, until: uptime() + 1) }
}

@Test func absentCacheAndEndpointPermissions() throws {
  let t = Sandbox()
  defer { t.clean() }
  let cfg = try config(t)
  let s = try Service(cfg, t.root)
  var list = Command(.model_list)
  list.page = Page(25, after: nil)
  #expect(try run(s, list).first?.models?.first?.state == .absent)
  do {
    _ = try run(s, generation())
    Issue.record("admitted missing model")
  } catch let e as StructuredError { #expect(e.code == .unavailable) }
  let endpoint = try Endpoint(t.env)
  let d = try t.dir(endpoint.runtime)
  _ = try d.file("s", O_CREAT | O_RDWR)
  #expect(throws: StructuredError.self) { try endpoint.connect() }
  #expect(throws: StructuredError.self) {
    try endpoint.listen { _ in Issue.record("replaced a regular file") }
  }
  #expect(try d.file("s").metadata().st_size == 0)
}

@Test func jobDeadlineAndDrain() throws {
  let t = Sandbox()
  defer { t.clean() }
  var cfg = try config(t)
  cfg.caps.limits.job_timeout_ms = 25
  let s = try Service(cfg, t.root, simulated: true)
  let started = DispatchSemaphore(value: 0)
  Thread.detachNewThread { s.worker { Fake(started) } }
  defer { s.shutdown() }
  let job = try #require(run(s, generation(.detach, "hold")).first?.submission?.job_id)
  var wait = Command(.job_wait)
  wait.job_id = job
  wait.events = false
  #expect(try run(s, wait).last?.result?.outcome.error?.code == .deadline_exceeded)
  #expect(try run(s, Command(.stop)).first?.status?.state == .stopping)
  #expect(throws: StructuredError.self) { try run(s, generation()) }
}

@Test func streamOverSocketPair() throws {
  let t = Sandbox()
  defer { t.clean() }
  let s = try Service(config(t), t.root, simulated: true)
  let done = DispatchGroup()
  done.enter()
  Thread.detachNewThread {
    s.worker { Fake(DispatchSemaphore(value: 0)) }
    done.leave()
  }
  defer {
    s.shutdown()
    #expect(done.wait(timeout: .now() + 6) == .success)
  }
  func connection(reject: Bool = false) throws -> Channel {
    var pair = [Int32](repeating: 0, count: 2)
    try #require(socketpair(AF_UNIX, SOCK_STREAM, 0, &pair) == 0)
    let files = pair.map { FileHandle(fileDescriptor: $0, closeOnDealloc: true) }
    let a = try Channel(files[0])
    let b = try Channel(files[1])
    done.enter()
    Thread.detachNewThread {
      s.handle(b, until: uptime() + 3, reject: reject)
      done.leave()
    }
    return a
  }
  let client = try Client(connection())
  try client.request(generation(.events))
  for seq in 0..<20 {
    let e = try #require(client.receive(timeout: 2, events: true).reply.event)
    #expect(e.sequence == seq)
    if let result = e.event.result {
      #expect(result.outcome.state == .succeeded)
      break
    }
  }
  let denied = try connection(reject: true)
  #expect(throws: StructuredError.self) { try Client(denied) }
  let malformed = try connection()
  try malformed.file.write(contentsOf: Data([0, 0, 0, 2, 123, 125]))
  #expect(
    try Wire.decode(IpcResponse.self, malformed.read(until: uptime() + 2)).reply.error?.code
      == .invalid_input)
}

@Test func pressureUnloadsIdleModel() throws {
  let t = Sandbox()
  defer { t.clean() }
  let pressure = DispatchSemaphore(value: 0)
  let cfg = try ServiceConfig(
    t.env, config(t).caps,
    pressure: {
      pressure.wait(timeout: .now()) == .success ? "pressure" : nil
    })
  let s = try Service(cfg, t.root, simulated: true)
  let done = DispatchSemaphore(value: 0)
  Thread.detachNewThread {
    s.worker { Fake(DispatchSemaphore(value: 0)) }
    done.signal()
  }
  defer {
    s.shutdown()
    #expect(done.wait(timeout: .now() + 2) == .success)
  }
  let job = try generation(.events)
  #expect(try run(s, job).contains { $0.event?.event.stage == "model_load" })
  #expect(try !run(s, job).contains { $0.event?.event.stage == "model_load" })
  pressure.signal()
  for _ in 0..<100 where s.capabilities().models.first?.state != .available { usleep(10000) }
  #expect(s.capabilities().models.first?.state == .available)
  #expect(try run(s, job).contains { $0.event?.event.stage == "model_load" })
}
