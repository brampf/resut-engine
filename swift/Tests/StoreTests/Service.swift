import Foundation
import Metal
import ResutContracts
import SQLite3
import Synchronization
import Testing

@testable import ResutEngine

extension Service {
  fileprivate convenience init(
    _ config: ServiceConfig, _ t: Sandbox, installed: Bool = true,
    started: DispatchSemaphore = .init(value: 0), gate: DispatchSemaphore? = nil
  ) throws {
    var profile = try ModelProfile.klein { _ in Fake(started, gate) }
    profile.catalog = Catalog(testAssets: [asset])
    if installed {
      try t.dir(t.store().snapshot).file(asset.path, O_CREAT | O_RDWR | O_TRUNC).write(
        contentsOf: bytes)
    }
    try self.init(config, t.root, profiles: [profile])
  }
}
private let fakePhysicalMemory = 64 << 30

private func config(_ t: Sandbox) throws -> ServiceConfig {
  let data = try Data(contentsOf: URL(fileURLWithPath: "schemas/fixtures/capabilities.json"))
  struct Example: Decodable { let instance: Capabilities }
  let json = try #require((JSONSerialization.jsonObject(with: data) as? [Any])?.first)
  let caps = try JSONDecoder().decode(
    Example.self, from: JSONSerialization.data(withJSONObject: json)
  ).instance
  var env = t.env
  env["RESUT_WAITING_JOBS"] = "1"
  return try ServiceConfig(env, caps, physicalMemory: fakePhysicalMemory, pressure: { nil })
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
private let truncationWarning =
  "prompt_truncated: This model reads only the first 512 tokens of a description. The rest was ignored."

@Test func plainWarningMessage() {
  #expect(Client.warningMessage(truncationWarning)
    == "This model reads only the first 512 tokens of a description. The rest was ignored.")
  #expect(Client.warningMessage("other_code: Detail: more") == "Detail: more")
  #expect(Client.warningMessage("Plain warning: more") == "Plain warning: more")
  #expect(Client.warningMessage("no code") == "no code")
  #expect(Client.warningMessage("code:missing space") == "code:missing space")
}

private final class Fake: Generator {
  var strictFallback = false
  func resolve(_ settings: inout EffectiveSettings) {
    if strictFallback { settings.optimizations = [:] }
  }
  var onRelease: (() -> Void)?
  deinit { onRelease?() }
  let started: DispatchSemaphore
  var loading = false
  let gate: DispatchSemaphore?
  init(_ started: DispatchSemaphore, _ gate: DispatchSemaphore? = nil) {
    self.started = started
    self.gate = gate
  }
  func load(checkpoint: () throws -> Void) throws { try checkpoint() }
  func generate(
    _ prompt: String, _ settings: EffectiveSettings, trace: Trace? = nil,
    checkpoint: (ResutContracts.Event?) throws -> Void
  ) throws
    -> GeneratedImage
  {
    if prompt == "validated" && settings.steps != 7 { throw Failure("lost validated settings") }
    if prompt == "fail" { throw Failure("injected") }
    if prompt == "gate" {
      started.signal()
      guard gate?.wait(timeout: .now() + 30) == .success else { throw Failure("gate timeout") }
    }
    if prompt == "burst" {
      for n in 1...25 { try checkpoint(.init("denoiser", n, 25)) }
      started.signal()
    }
    if prompt == "hold" {
      started.signal()
      for _ in 0..<500 {
        usleep(10000)
        try checkpoint(nil)
      }
    }
    loading = false
    try checkpoint(.init("denoiser", 1, 1))
    return (bytes, prompt == "warn" ? [truncationWarning] : [])
  }
}
@Test func daemonQueue() throws {
  let t = Sandbox()
  defer { t.clean() }
  let started = DispatchSemaphore(value: 0)
  let s = try Service(config(t), t, started: started)
  let done = DispatchSemaphore(value: 0)
  Thread.detachNewThread {
    s.worker()
    done.signal()
  }
  defer {
    s.shutdown()
    #expect(done.wait(timeout: .now() + 7) == .success)
  }
  let active = try #require(run(s, generation(.detach, "hold")).first?.submission?.job_id)
  try #require(started.wait(timeout: .now() + 30) == .success)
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
  let events = try run(s, generation(.events, "warn")).compactMap { $0.event }
  #expect(events.map { $0.sequence } == Array(0..<events.count))
  let result = try #require(events.last?.event.result)
  #expect(result.outcome.state == .succeeded)
  #expect(result.outcome.warnings == [truncationWarning])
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
@Test func detachedWarningsSurviveRestart() throws {
  let t = Sandbox()
  defer { t.clean() }
  let id: String
  do {
    let s = try Service(config(t), t)
    id = try #require(run(s, generation(.detach, "warn")).first?.submission?.job_id)
    s.shutdown()
    s.worker()  // Drain the accepted job before reopening its history.
  }
  let s = try Service(config(t), t)
  var status = Command(.job_status)
  status.job_id = id
  #expect(try run(s, status).first?.job?.outcome?.warnings == [truncationWarning])
  var wait = Command(.job_wait)
  wait.job_id = id
  wait.events = false
  #expect(try run(s, wait).first?.result?.outcome.warnings == [truncationWarning])
  wait.events = true
  let replay = try run(s, wait)
  #expect(replay.count == 1)
  #expect(replay.first?.event?.event.result?.outcome.warnings == [truncationWarning])
}
@Test func recoverAndExpire() throws {
  let t = Sandbox()
  defer { t.clean() }
  var cfg = try config(t)
  cfg.caps.limits.queue_timeout_ms = 1
  let id: String
  do {
    let service = try Service(cfg, t)
    id = try #require(run(service, generation()).first?.submission?.job_id)
    #expect(throws: (any Error).self) { try History(t.root) }
    let d = try t.dir(t.root + "/objects")
    for name in [".pending-png", "keep.png", String(repeating: "0", count: 64) + ".png"] {
      _ = try d.file(name, O_CREAT | O_RDWR)
    }
    withExtendedLifetime(service) {}
  }
  let s = try Service(cfg, t)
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
@Test func kleinWorkspaceFloor() throws {
  for buffered in [false, true] {
    let extra = buffered ? 168_120_878 : 0
    let small = try Plan.klein(416, 416, budget: Int.max, buffered: buffered)
    let large = try Plan.klein(432, 432, budget: Int.max, buffered: buffered)
    #expect(small.activation_bytes == (2560 << 20) + extra)
    #expect(large.activation_bytes == (2 << 30) + 432 * 432 * 3072 + extra)
  }
}

@Test func socketFrames() throws {
  let t = Sandbox()
  defer { t.clean() }
  let s = try Service(config(t), t)
  var old = ClientHello.current
  old.ipc.min = 2
  old.ipc.max = 2
  #expect(ServerHello(old, s.capabilities()).error?.code == .incompatible_version)
  var pair = [Int32](repeating: 0, count: 2)
  try #require(socketpair(AF_UNIX, SOCK_STREAM, 0, &pair) == 0)
  let files = pair.map { FileHandle(fileDescriptor: $0, closeOnDealloc: true) }
  let a = try Channel(files[0])
  let b = try Channel(files[1])
  Thread.detachNewThread { s.handle(b, until: uptime() + 30) }
  let client = try Client(a)
  #expect(try client.call(Command(.status)).reply.status?.state == .ready)
  try files[1].write(contentsOf: Data([0, 1, 0, 1]))
  do {
    _ = try a.read(limit: 65536, until: uptime() + 1)
    Issue.record("oversized frame accepted")
  } catch let e as StructuredError { #expect(e.code == .size_limit_exceeded) }
}

@Test func capabilitiesBeforeDownload() throws {
  @Sendable func unused(_ files: ModelFiles) throws -> any Generator { throw Failure("unused") }
  @Sendable func counter(_ data: Data) -> ModelProfile.Counter { { _ in 0 } }
  var profiles: [ModelProfile] = try [
    .klein(unused), .z(unused), .fluxThree(counter: counter, unused),
    .image(true, counter: counter, unused), .image(false, counter: counter, unused),
  ]
  // Keep the plans built from the pinned sizes. Verify only a tiny synthetic snapshot.
  for i in profiles.indices {
    var bundle = profiles[i].catalog.bundle
    bundle.tokenizer = asset.path
    profiles[i].catalog = Catalog(testAssets: [asset], bundle: bundle)
  }
  for (gib, expected) in [
    (12, [0, 0, 0, 0, 0]),
    (18, [992, 0, 0, 0, 0]),
    (24, [1760, 864, 0, 0, 0]),
    (27, [2032, 1248, 0, 2016, 2016]),
    (36, [2048, 1968, 880, 2048, 2048]),
    (48, [2048, 2048, 2048, 2048, 2048]),
  ] {
    let t = Sandbox()
    defer { t.clean() }
    var env = t.env
    env["RESUT_MEMORY_BUDGET_BYTES"] = String(gib << 30)
    let cfg = try ServiceConfig(env, config(t).caps, physicalMemory: fakePhysicalMemory)
    let s = try Service(cfg, t.root, profiles: profiles)
    let absent = s.capabilities().models
    #expect(absent.allSatisfy { $0.state == .absent && $0.installed_precisions?.isEmpty == true })
    #expect(absent.compactMap(\.admissible_max_square) == expected, "\(gib) GiB")

    var store = try t.store()
    let snapshots = try profiles.map { profile in
      store.catalog = profile.catalog
      return try t.dir(store.snapshot)
    }
    let incomplete = s.capabilities().models
    #expect(incomplete.allSatisfy { $0.state == .error && $0.installed_precisions?.isEmpty == true })
    #expect(incomplete.compactMap(\.admissible_max_square) == expected, "\(gib) GiB")

    for snapshot in snapshots {
      try snapshot.file(asset.path, O_CREAT | O_RDWR).write(contentsOf: bytes)
    }
    var list = Command(.model_list)
    list.page = Page(profiles.count, after: nil)
    _ = try run(s, list)
    let ready = s.capabilities().models
    #expect(ready.allSatisfy { $0.state == .available })
    #expect(ready.compactMap(\.admissible_max_square) == expected, "\(gib) GiB")
    #expect(ready.compactMap { $0.installed_precisions?.first?.admissible_max_square } == expected)
  }
}

@Test func absentCacheAndEndpointPermissions() throws {
  let t = Sandbox()
  defer { t.clean() }
  let cfg = try config(t)
  let s = try Service(cfg, t, installed: false)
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
  let started = DispatchSemaphore(value: 0)
  let s = try Service(cfg, t, started: started)
  Thread.detachNewThread { s.worker() }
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
  let s = try Service(config(t), t)
  let done = DispatchGroup()
  done.enter()
  Thread.detachNewThread {
    s.worker()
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
      s.handle(b, until: uptime() + 30, reject: reject)
      done.leave()
    }
    return a
  }
  let client = try Client(connection())
  try client.request(generation(.events))
  var terminal = 0
  for seq in 0..<20 {
    let e = try #require(client.receive(timeout: 30, events: true).reply.event)
    #expect(e.sequence == seq)
    if let result = e.event.result {
      terminal += 1
      #expect(result.outcome.state == .succeeded)
      break
    }
  }
  #expect(terminal == 1)
  try expectEOF(client.socket)
  let denied = try connection(reject: true)
  #expect(throws: StructuredError.self) { try Client(denied) }
  let malformed = try connection()
  try malformed.file.write(contentsOf: Data([0, 0, 0, 2, 123, 125]))
  #expect(
    try Wire.decode(IpcResponse.self, malformed.read(until: uptime() + 30)).reply.error?.code
      == .invalid_input)
}

@Test func pressureUnloadsIdleModel() throws {
  let t = Sandbox()
  defer { t.clean() }
  let pressure = DispatchSemaphore(value: 0)
  let cfg = try ServiceConfig(
    t.env, config(t).caps, physicalMemory: fakePhysicalMemory,
    pressure: {
      pressure.wait(timeout: .now()) == .success ? "pressure" : nil
    })
  let s = try Service(cfg, t)
  let done = DispatchSemaphore(value: 0)
  Thread.detachNewThread {
    s.worker()
    done.signal()
  }
  defer {
    s.shutdown()
    #expect(done.wait(timeout: .now() + 30) == .success)
  }
  let job = try generation(.events)
  #expect(try run(s, job).contains { $0.event?.event.stage == "model_load" })
  #expect(try !run(s, job).contains { $0.event?.event.stage == "model_load" })
  pressure.signal()
  let deadline = uptime() + 30
  while s.capabilities().models.first?.state != .available && uptime() < deadline { usleep(10000) }
  #expect(s.capabilities().models.first?.state == .available)
  #expect(try run(s, job).contains { $0.event?.event.stage == "model_load" })
}

private func expectEOF(_ channel: Channel) throws {
  var p = pollfd(fd: channel.fd, events: Int16(POLLIN), revents: 0)
  try #require(poll(&p, 1, 30_000) > 0)
  var byte: UInt8 = 0
  #expect(recv(channel.fd, &byte, 1, 0) == 0)
}

private func pair() throws -> (Channel, Channel) {
  var f = [Int32](repeating: 0, count: 2)
  try #require(socketpair(AF_UNIX, SOCK_STREAM, 0, &f) == 0)
  return try (
    Channel(FileHandle(fileDescriptor: f[0], closeOnDealloc: true)),
    Channel(FileHandle(fileDescriptor: f[1], closeOnDealloc: true))
  )
}
@Test func boundedDrainAndBrokenFrames() throws {
  let t = Sandbox()
  defer { t.clean() }
  let s = try Service(config(t), t)
  let (a, b) = try pair()
  let handlers = Handlers()
  handlers.enter(b)
  Thread.detachNewThread {
    s.handle(b, until: uptime() + 10)
    handlers.leave(b)
  }
  let start = uptime()
  handlers.drain(seconds: 0.03)
  try expectEOF(a)
  #expect(uptime() - start < 1)
  let (x, y) = try pair()
  try x.file.write(contentsOf: Data([0, 0, 0, 2, 123]))
  shutdown(x.fd, SHUT_WR)
  s.handle(y, until: uptime() + 1)
  shutdown(y.fd, SHUT_WR)
  try expectEOF(x)
  let (c, d) = try pair()
  try d.send(ServerHello(.current, s.capabilities()))
  let client = try Client(c)
  try d.file.write(contentsOf: Data([0, 0, 0, 2, 123, 125]))
  do {
    _ = try client.receive(events: true)
    Issue.record("invalid event accepted")
  } catch let e as StructuredError { #expect(e.code == .incompatible_version) }
}
@Test func activeAndQueuedDrain() throws {
  let t = Sandbox()
  defer { t.clean() }
  let started = DispatchSemaphore(value: 0)
  let gate = DispatchSemaphore(value: 0)
  let s = try Service(config(t), t, started: started, gate: gate)
  Thread.detachNewThread { s.worker() }
  defer {
    gate.signal()
    s.shutdown()
  }
  let a = try #require(run(s, generation(.detach, "gate")).first?.submission?.job_id)
  try #require(started.wait(timeout: .now() + 30) == .success)
  let b = try #require(run(s, generation()).first?.submission?.job_id)
  let done = DispatchSemaphore(value: 0)
  Thread.detachNewThread {
    #expect((try? run(s, Command(.stop)).first?.status?.state) == .stopping)
    done.signal()
  }
  let deadline = uptime() + 30
  while try run(s, Command(.status)).first?.status?.state == .ready, uptime() < deadline {
    usleep(10000)
  }
  #expect(try run(s, Command(.status)).first?.status?.state == .draining)
  #expect(throws: StructuredError.self) { try run(s, generation()) }
  #expect(done.wait(timeout: .now()) == .timedOut)
  gate.signal()
  try #require(done.wait(timeout: .now() + 30) == .success)
  var status = Command(.job_status)
  for id in [a, b] {
    status.job_id = id
    #expect(try run(s, status).first?.job?.state == .succeeded)
  }
}
@Test func slowWatcherDisconnects() throws {
  let t = Sandbox()
  defer { t.clean() }
  let sent = DispatchSemaphore(value: 0)
  let s = try Service(config(t), t, started: sent)
  var events = 0
  try s.execute(generation(.events, "burst")) { _ in
    events += 1
    if events == 1 {
      Thread.detachNewThread { s.worker() }
      try #require(sent.wait(timeout: .now() + 30) == .success)
    }
  }
  #expect(events == 1)
  _ = try run(s, Command(.stop))
  var list = Command(.job_list)
  list.page = Page(1, after: nil)
  #expect(try run(s, list).first?.jobs?.first?.state == .succeeded)
}
@Test func pressureWaitersBackOff() throws {
  let t = Sandbox()
  defer { t.clean() }
  let calls = Mutex(0)
  let until = uptime() + 0.35
  let cfg = try ServiceConfig(
    t.env, config(t).caps, physicalMemory: fakePhysicalMemory,
    pressure: {
      calls.withLock { $0 += 1 }
      return uptime() < until ? "pressure" : nil
    })
  let s = try Service(cfg, t)
  DispatchQueue.concurrentPerform(iterations: 3) { _ in _ = try? run(s, generation()) }
  #expect(calls.withLock { $0 } <= 18)
}
@Test func sharedMutationIsNotDaemon() throws {
  let t = Sandbox()
  defer { t.clean() }
  #expect(Client.startupTimeout.code.exitCode == 4)
  let ep = try Endpoint(t.env)
  let lock = try t.dir(ep.runtime).serviceFile("daemon.lock", O_RDWR | O_CREAT)
  try #require(flock(lock.fileDescriptor, LOCK_SH | LOCK_NB) == 0)
  #expect(try !ep.held())
  try #require(flock(lock.fileDescriptor, LOCK_EX | LOCK_NB) == 0)
  #expect(try ep.held())
  withExtendedLifetime(lock) {}
  try FileManager.default.createSymbolicLink(atPath: t.root, withDestinationPath: ep.runtime)
  do {
    _ = try ep.dataDirectory()
    Issue.record("allowed symlink")
  } catch let e as StructuredError { #expect(e.code == .permission_denied) }
}
@Test func exportStageReplacement() throws {
  let t = Sandbox()
  defer { t.clean() }
  let root = try t.dir(t.root)
  let stage = try root.ensure("stage")
  try #require(renameat(root.fd, "stage", root.fd, "moved") == 0)
  _ = try root.ensure("stage")
  removeStage(stage, from: root, name: "stage")
  #expect(try root.child("stage") != nil)
  removeStage(stage, from: root, name: "moved")
  #expect(try root.child("moved") == nil)
}
@Test func publishBeforeCommitRecovery() throws {
  let t = Sandbox()
  defer { t.clean() }
  let req = try #require(generation().request)
  let settings = try EffectiveSettings.klein(req)
  var r = try Record(
    snapshot: JobSnapshot(
      config(t).caps.engine, "job-" + String(repeating: "0", count: 32), req, settings),
    plan: Plan.klein(512, 512, budget: Int.max))
  let name: String
  do {
    let h = try History(t.root)
    r.snapshot.state = .running
    try h.save(r, insert: true)
    let image = try Fake(.init(value: 0)).generate(req.prompt, settings) { _ in }
    name = try h.publish(image.png, req).id + ".png"
    #expect(try h.objects.serviceFile(name).metadata().st_size == bytes.count)
  }
  let next = try History(t.root)
  #expect(try next.get(r.id).snapshot.state == .interrupted)
  #expect(throws: (any Error).self) { try next.objects.file(name) }
}
@Test func cleanupFailureCommitsDeletion() throws {
  let t = Sandbox()
  defer { t.clean() }
  let dir = try t.dir(t.root + "/objects")
  for name in [".pending-png", String(repeating: "a", count: 64) + ".png"] {
    _ = try dir.ensure(name)
    #expect(throws: (any Error).self) { try History(t.root) }
    try dir.discard(name)
  }
  let h = try History(t.root)
  let req = try #require(generation().request)
  let settings = try EffectiveSettings.klein(req)
  var r = try Record(
    snapshot: JobSnapshot(
      config(t).caps.engine, "job-" + String(repeating: "1", count: 32), req, settings),
    plan: Plan.klein(512, 512, budget: Int.max))
  try h.save(r, insert: true)
  let a = try h.publish(bytes, req)
  try r.finish(JobOutcome(a, settings))
  r.completed_at = 1
  try h.save(r)
  try dir.unlink(a.id + ".png")
  _ = try dir.ensure(a.id + ".png")
  #expect(throws: (any Error).self) { try h.publish(Data([1]), req) }
  #expect(throws: StructuredError.self) { try h.get(r.id) }
}
private final class TinyStorage: WeightStorage {
  let pointer = UnsafeMutableRawPointer.allocate(byteCount: bytes.count, alignment: 16)
  deinit { pointer.deallocate() }
}

@Test func bufferedAdmissionAndHash() throws {
  let t = Sandbox()
  defer { t.clean() }
  let file = try t.dir(t.root).file("asset", O_RDWR | O_CREAT)
  try file.write(contentsOf: bytes)
  let backing = TinyStorage()
  let f = try IsolatedFile(
    file, "asset", buffered: true,
    allocate: { n in
      #expect(n == bytes.count)
      return backing
    })
  #expect(f.owned == nil && f.clone == nil)
  #expect(try f.hash() == asset.sha256)
  backing.pointer.storeBytes(of: UInt8(0), as: UInt8.self)
  #expect(try f.hash() != asset.sha256)
  let normal = try Plan.klein(512, 512, budget: Int.max)
  #expect(throws: StructuredError.self) {
    try Plan.klein(512, 512, budget: normal.peak_bytes, buffered: true)
  }
  let buffered = try Plan.klein(512, 512, budget: Int.max, buffered: true)
  #expect(
    try buffered.resident_bytes
      == Catalog().assets.filter { $0.path.hasSuffix(".safetensors") }.reduce(0) { $0 + $1.bytes })
}

@Test func dispatchRefreshesVerifiedSource() throws {
  let t = Sandbox()
  defer { t.clean() }
  let dir = try t.dir(t.store().snapshot)
  let started = DispatchSemaphore(value: 0)
  let gate = DispatchSemaphore(value: 0)
  let loads = Mutex([Data]())
  var profile = try ModelProfile.klein { files in
    let digest = try files.isolate(asset.path, nil).hash()
    #expect(digest == asset.sha256)
    loads.withLock { ids in
      #expect(ids.last != files.identity, "reloaded an unchanged source")
      ids.append(files.identity)
    }
    return Fake(started, gate)
  }
  profile.catalog = Catalog(testAssets: [asset])
  let s = try Service(config(t), t.root, profiles: [profile])
  Thread.detachNewThread { s.worker() }
  defer {
    gate.signal()
    s.shutdown()
  }
  func install() throws { try dir.file(asset.path, O_CREAT | O_RDWR).write(contentsOf: bytes) }
  try install()
  for remove in [false, true] {
    _ = try run(s, generation(.detach, "gate"))
    try #require(started.wait(timeout: .now() + 30) == .success)
    let before = loads.withLock { $0.count }
    var wait = Command(.job_wait)
    wait.events = false
    wait.job_id = try #require(run(s, generation()).first?.submission?.job_id)
    try dir.unlink(asset.path)
    if !remove { try install() }
    gate.signal()
    let outcome = try #require(run(s, wait).last?.result?.outcome)
    let after = loads.withLock { $0.count }
    if remove {
      #expect(after == before)
      #expect(outcome.error?.code == .integrity_failed)
    } else {
      #expect(outcome.state == .succeeded)
      #expect(after == before + 1)
    }
  }
  let beforeRestore = loads.withLock { $0.count }
  try install()
  #expect(try run(s, generation(.wait)).last?.result?.outcome.state == .succeeded)
  let totalLoads = loads.withLock { $0.count }
  #expect(totalLoads == beforeRestore + 1)
  try dir.unlink(asset.path)
  #expect(s.capabilities().models.first?.state != .resident)
  _ = try run(s, Command(.stop))
}

@Test func corruptPublicationAndExportErrors() throws {
  let t = Sandbox()
  defer { t.clean() }
  let s = try Service(config(t), t)
  Thread.detachNewThread { s.worker() }
  defer { s.shutdown() }
  var cmd = Command(.artifact_export)
  cmd.directory = t.base.path
  func reject(_ id: String, _ code: ErrorCode) throws {
    cmd.artifact_id = id
    do {
      _ = try run(s, cmd)
      Issue.record("exported invalid artifact")
    } catch let e as StructuredError {
      #expect(e.code == code)
      #expect(e.context.resource == id)
    }
  }
  try reject(String(repeating: "0", count: 64), .not_found)
  let id = try #require(run(s, generation(.wait)).first?.result?.outcome.outputs?.first?.id)
  let dir = try t.dir(t.root + "/objects")
  try dir.file(id + ".png", O_RDWR).truncate(atOffset: 0)
  try reject(id, .integrity_failed)
  let outcome = try #require(run(s, generation(.wait)).first?.result?.outcome)
  #expect(outcome.error?.code == .resource_refused)
  #expect(outcome.exitCode == 7)
  try dir.unlink(id + ".png")
  #expect(try run(s, generation(.events)).contains { $0.event?.event.stage == "model_load" })
  _ = try run(s, Command(.stop))
}

@Test func inheritedExportACL() throws {
  let t = Sandbox()
  defer { t.clean() }
  let dir = try t.dir(t.root)
  let destination = t.root + "/destination"
  _ = try dir.ensure("destination")
  let chmod = Process()
  chmod.executableURL = URL(fileURLWithPath: "/bin/chmod")
  chmod.arguments = [
    "+a", "everyone allow list,search,add_file,delete_child,directory_inherit", destination,
  ]
  chmod.environment = [:]
  try chmod.run()
  chmod.waitUntilExit()
  try #require(chmod.terminationStatus == 0)
  let file = try dir.file("source", O_RDWR | O_CREAT)
  try file.write(contentsOf: bytes)
  try file.seek(toOffset: 0)
  let req = try #require(generation().request)
  do {
    _ = try exportPNG(Artifact(asset.sha256, bytes.count, req), file, destination)
    Issue.record("exported through inherited ACL")
  } catch let e as StructuredError {
    #expect(e.code == .permission_denied)
    #expect(e.context.resource == "export_staging_not_private")
    #expect(e.context.field == "/command/directory")
  }
  #expect(try FileManager.default.contentsOfDirectory(atPath: destination).isEmpty)
}

@Test func shutdownStopsVerification() throws {
  let t = Sandbox()
  defer { t.clean() }
  let service = try Service(config(t), t)
  service.shutdown()
  var list = Command(.model_list)
  list.page = Page(1, after: nil)
  do {
    _ = try run(service, list)
    Issue.record("verified model during shutdown")
  } catch let e as StructuredError { #expect(e.code == .cancelled) }
  #expect(!FileManager.default.fileExists(atPath: t.root + "/model-verification"))
}

@Test func writeTimeoutDoesNotRetry() throws {
  let t = Sandbox()
  defer { t.clean() }
  let s = try Service(config(t), t)
  let (client, server) = try pair()
  try client.send(ClientHello.current)
  // Block the hello write. Retrying with a fresh error frame costs another five seconds.
  try Data(count: 4096).withUnsafeBytes { bytes in
    while send(server.fd, bytes.baseAddress, bytes.count, 0) > 0 {}
    try #require(errno == EWOULDBLOCK)
  }
  let start = uptime()
  s.handle(server, until: start + 0.15)
  #expect(uptime() - start < 1)
  withExtendedLifetime(client) {}
}

@Test func registeredPromptAdmission() throws {
  let t = Sandbox()
  defer { t.clean() }
  try t.dir(t.store().snapshot).file(asset.path, O_CREAT | O_RDWR).write(contentsOf: bytes)
  var bundle = BundleSpec.klein
  bundle.tokenizer = asset.path
  let calls = Mutex(0)
  let entered = DispatchSemaphore(value: 0)
  let responded = DispatchSemaphore(value: 0)
  var profile = ModelProfile(
    discovery: Capabilities.klein, cursor: pipeline,
    catalog: Catalog(testAssets: [asset], bundle: bundle),
    validate: { request in
      var settings = try EffectiveSettings.klein(request)
      settings.steps = 7
      return settings
    },
    plan: { _, _, budget, _ in try Plan.fit(100, 20, budget) }, make: { _ in Fake(.init(value: 0)) }
  )
  profile.tokenizer = { data in
    #expect(data == bytes)
    return { prompt in
      if prompt == "large" { return 1000 }
      calls.withLock { $0 += 1 }
      entered.signal()
      try #require(responded.wait(timeout: .now() + 30) == .success)
      return 13
    }
  }
  var env = t.env
  env["RESUT_MEMORY_BUDGET_BYTES"] = "200"
  let s = try Service(
    ServiceConfig(env, config(t).caps, physicalMemory: fakePhysicalMemory, pressure: { nil }),
    t.root, profiles: [profile])
  Thread.detachNewThread {
    guard entered.wait(timeout: .now() + 30) == .success else { return }
    _ = try? run(s, .init(.status))
    responded.signal()
  }
  do {
    _ = try run(s, generation(.detach, "large"))
    Issue.record("ignored prompt allowance")
  } catch let e as StructuredError { #expect(e.code == .resource_refused) }
  Thread.detachNewThread { s.worker() }
  defer { s.shutdown() }
  let result = try #require(run(s, generation(.wait, "validated")).first?.result)
  #expect(result.outcome.effective_settings?.steps == 7)
  #expect(calls.withLock { $0 } == 1)
  #if Telemetry
    #expect(
      result.outcome.measurements?.first { $0.metric == "activation_allowance_bytes" }?.observation
        .value == 33)
  #endif
  _ = try run(s, Command(.stop))
}

@Test func pressureRechecksAdmission() throws {
  let t = Sandbox()
  defer { t.clean() }
  let waiting = DispatchSemaphore(value: 0)
  let invalid = DispatchSemaphore(value: 0)
  let config = try ServiceConfig(
    t.env, config(t).caps, physicalMemory: fakePhysicalMemory,
    pressure: {
      waiting.signal()
      return invalid.wait(timeout: .now()) == .success ? nil : "pressure"
    })
  let s = try Service(config, t)
  let snapshot = try t.dir(t.store().snapshot)
  let done = DispatchSemaphore(value: 0)
  Thread.detachNewThread {
    defer { done.signal() }
    do {
      _ = try run(s, generation())
      Issue.record("acknowledged stale plan")
    } catch let e as StructuredError { #expect(e.code == .integrity_failed) } catch {
      Issue.record(error)
    }
  }
  try #require(waiting.wait(timeout: .now() + 30) == .success)
  try snapshot.unlink(asset.path)
  _ = s.capabilities()
  invalid.signal()
  #expect(done.wait(timeout: .now() + 30) == .success)
}

@Test func receiptMissPreservesVerification() throws {
  let t = Sandbox()
  defer { t.clean() }
  let s = try Service(config(t), t)
  var list = Command(.model_list)
  list.page = Page(1, after: nil)
  _ = try run(s, list)
  let receipt = try #require(Receipt(t.root, t.hub, shared: true))
  try receipt.invalidate()
  #expect(s.capabilities().models.first?.state == .available)
  let file = try t.dir(t.store().snapshot).file(asset.path, O_RDWR)
  try file.write(contentsOf: Data(repeating: 1, count: bytes.count))
  #expect(throws: StructuredError.self) { try run(s, generation()) }
  let damaged = try #require(s.capabilities().models.first)
  #expect(damaged.state == .error)
  #expect(damaged.installed_precisions?.isEmpty == true)
  #expect(damaged.admissible_max_square == 2048)
  withExtendedLifetime(receipt) {}
}

@Test func oversizedServerFrames() throws {
  let t = Sandbox()
  defer { t.clean() }
  let s = try Service(config(t), t)
  for hello in [true, false] {
    let (a, b) = try pair()
    Thread.detachNewThread { s.handle(b, until: uptime() + 30) }
    if !hello { _ = try Client(a) }
    try a.file.write(contentsOf: Data([0, 1, 0, 1]))
    let error = try Wire.decode(IpcResponse.self, a.read(until: uptime() + 30)).reply.error
    #expect(error?.code == .size_limit_exceeded)
  }
}

@Test func cancelDispatchVerification() throws {
  let t = Sandbox()
  defer { t.clean() }
  let s = try Service(config(t), t)
  var cancel = Command(.job_cancel)
  cancel.job_id = try #require(run(s, generation()).first?.submission?.job_id)
  s.verification.lock()
  defer { s.verification.unlock() }
  let done = DispatchSemaphore(value: 0)
  let blocked = DispatchSemaphore(value: 0)
  Thread.detachNewThread {
    Service.$verificationBlocked.withValue({ blocked.signal() }) { s.worker() }
    done.signal()
  }
  try #require(blocked.wait(timeout: .now() + 30) == .success)
  _ = try run(s, cancel)
  s.shutdown()
  #expect(done.wait(timeout: .now() + 1) == .success)
}

@Test func exportSyncError() throws {
  let t = Sandbox()
  defer { t.clean() }
  let f = try t.dir(t.root).file("source", O_RDWR | O_CREAT)
  try f.write(contentsOf: bytes)
  try f.seek(toOffset: 0)
  let req = try #require(generation().request)
  do {
    _ = try Dir.$syncDescriptor.withValue({ _ in
      errno = ENOSPC
      return -1
    }) {
      try exportPNG(Artifact(asset.sha256, bytes.count, req), f, t.root)
    }
    Issue.record("ignored staging failure")
  } catch let e as StructuredError {
    #expect(e.code == .execution_failed)
    #expect(e.context.resource == "export_destination_io")
    #expect(e.context.field == "/command/directory")
  }
}

@Test func lifecycleExclusion() throws {
  let t = Sandbox()
  defer { t.clean() }
  let s = try Service(config(t), t)
  #expect(try run(s, .init(.maintenance_drain)).first?.status?.state == .draining)
  #expect(try run(s, .init(.maintenance_health)).first?.status?.state == .draining)
  var lock = Command(.measurement_lock)
  lock.holder = "check"
  lock.ttl_seconds = 2
  #expect(throws: StructuredError.self) { try run(s, lock) }
  #expect(try run(s, .init(.maintenance_resume)).first?.status?.state == .ready)
  try s.execute(
    .init(.maintenance_lock),
    hold: { (expiry: Double?) throws in
      #expect(expiry == nil)
      #expect(try run(s, .init(.maintenance_status)).first?.status?.maintenance_locked == true)
      #expect(throws: StructuredError.self) { try run(s, generation()) }
      #expect(throws: StructuredError.self) { try run(s, lock) }
    }
  ) { _ in }
  let endpoint = try Endpoint(t.env)
  try s.execute(
    lock,
    hold: { (expiry: Double?) throws in
      #expect(expiry != nil)
      #expect(try run(s, .init(.status)).first?.status?.measurement_lease?.holder == "check")
      for op in [Command.Tag.stop, .maintenance_drain, .maintenance_lock] {
        #expect(throws: StructuredError.self) { try run(s, .init(op)) }
      }
      #expect(throws: StructuredError.self) { try endpoint.measurementGuard() }
    }
  ) { r in _ = try Wire.encode(r) }
  let held = try endpoint.measurementGuard()
  _ = withExtendedLifetime(held) {
    #expect(throws: StructuredError.self) { try run(s, lock) }
  }
  #expect(try run(s, .init(.status)).first?.status?.measurement_lease == nil)
}

@Test func leaseDisconnectAndTimeout() throws {
  let t = Sandbox()
  defer { t.clean() }
  let s = try Service(config(t), t)
  for measurement in [false, true] {
    let (peer, daemon) = try pair()
    let done = DispatchSemaphore(value: 0)
    Thread.detachNewThread {
      s.handle(daemon, until: uptime() + 3)
      shutdown(daemon.fd, SHUT_RDWR)
      done.signal()
    }
    let timeout = DispatchWorkItem { shutdown(daemon.fd, SHUT_RDWR) }
    DispatchQueue.global().asyncAfter(deadline: .now() + 4, execute: timeout)
    defer { timeout.cancel() }
    let client = try Client(peer)
    var command = Command(.maintenance_lock)
    if measurement {
      command = Command(.measurement_lock)
      command.holder = "check"
      command.ttl_seconds = 1
    }
    let start = uptime()
    try client.hold(command) { status in
      if measurement {
        #expect(status.measurement_lease?.holder == "check")
      } else {
        #expect(status.maintenance_locked)
        shutdown(peer.fd, SHUT_RDWR)
      }
    }
    #expect(done.wait(timeout: .now() + 2) == .success)
    if measurement { #expect((0.9...2.5).contains(uptime() - start)) }
    let after = try #require(run(s, Command(.status)).first?.status)
    #expect(!after.maintenance_locked && after.measurement_lease == nil)
  }
}

@Test func sampledTelemetry() throws {
  #if Telemetry
    let t = Sandbox()
    defer { t.clean() }
    let caps = try config(t).caps
    for (key, value) in [
      ("RESUT_TELEMETRY", "off"), ("RESUT_TRACE_CAPACITY", "129"), ("RESUT_TRACE_EVERY", "0"),
    ] {
      #expect(throws: Failure.self) { try ServiceConfig([key: value], caps) }
    }
    var env = t.env
    env["RESUT_TRACE_EVERY"] = "2"
    env["RESUT_TRACE_CAPACITY"] = "1"
    let cfg = try ServiceConfig(env, caps, physicalMemory: fakePhysicalMemory, pressure: { nil })
    let s = try Service(cfg, t)
    let done = DispatchSemaphore(value: 0)
    let blocked = DispatchSemaphore(value: 0)
    var cancel = Command(.job_cancel)
    cancel.job_id = try #require(run(s, generation()).first?.submission?.job_id)
    s.verification.lock()
    Thread.detachNewThread {
      Service.$verificationBlocked.withValue({ blocked.signal() }) { s.worker() }
      done.signal()
    }
    defer {
      s.shutdown()
      #expect(done.wait(timeout: .now() + 30) == .success)
    }
    do {
      defer { s.verification.unlock() }
      try #require(blocked.wait(timeout: .now() + 30) == .success)
      _ = try run(s, cancel)
    }
    for n in 0..<3 {
      let result = try #require(run(s, generation(.wait)).last?.result)
      let rows = result.outcome.measurements ?? []
      if n == 1 {
        #expect(rows.isEmpty)
        continue
      }
      #expect(rows.first { $0.metric == "model_loads" }?.observation.value == 1)
      #expect(
        rows.contains {
          $0.metric == "estimated_peak_bytes" && $0.observation.availability == .estimated
        })
      #expect(rows.filter { $0.metric == "stage_duration_ns" }.map(\.stage) == ["queue"])
      #expect((rows.first { $0.metric == "collector_dropped_events" }?.observation.value ?? 0) > 0)
    }
  #endif
}

@Test func collectorVariants() throws {
  let t = Sandbox()
  defer { t.clean() }
  let caps = try config(t).caps
  let variant = BuildIdentity.buildVariant
  #if Telemetry
    let disabled = try ServiceConfig(
      ["RESUT_TELEMETRY": "0", "RESUT_PROFILING": "0", "RESUT_DIAGNOSTICS": "0"], caps)
    var i = 0
    #expect(disabled.sampling.sample(&i, uptime()) == nil)
    let config = try ServiceConfig(["RESUT_DIAGNOSTICS": "1"], caps)
    let trace = try #require(config.sampling.sample(&i, uptime()))
    trace.stage("denoising_step_01", 1, deviceMS: 0.9)
    trace.stage("vae", 1)
    #if Diagnostics
      #expect(variant == .research)
      trace.tensor("denoising", [1, 2], false, [0, 1], step: 1, last: false)
      trace.tensor("denoising", [1, 2], false, [3, 4], step: 2)
    #elseif Profiling
      #expect(variant == .observable)
    #else
      #expect(variant == .standard)
    #endif
    let rows = try trace.finish(Plan.klein(512, 512, budget: Int.max), true, 1)
    #if Profiling
      #expect(
        rows.contains {
          $0.metric == "stage_device_duration_ns" && $0.stage == "vae"
            && $0.observation.availability == .unavailable
        })
      #expect(
        rows.contains {
          $0.metric == "stage_device_duration_ns" && $0.observation.method?.clock == .device
        })
    #endif
    #if Diagnostics
      #expect(rows.contains { $0.stage == "denoising_steps_01_to_02" && $0.metric == "tensor_dtype_f32" })
      #expect(
        rows.contains {
          $0.stage == "denoising_steps_01_to_02" && $0.metric == "tensor_mean"
            && $0.observation.value == 2
        })
    #endif
    let job = try #require(generation().request)
    var outcome = try JobOutcome(
      Artifact(asset.sha256, bytes.count, job), EffectiveSettings.klein(job))
    outcome.measurements = rows
    let snapshot = JobSnapshot(caps.engine, "job-test", job, try EffectiveSettings.klein(job))
    let terminal = JobEvent("job-test", 1, nowMS(), snapshot.result(outcome))
    _ = try Wire.decode(JobEvent.self, Wire.encode(terminal))
    let stored =
      try JSONSerialization.jsonObject(with: JSONEncoder().encode(rows)) as? [[String: Any]]
    #expect(stored?.contains { ($0["observation"] as? [String: Any])?["value"] is NSNull } == true)
    #expect(rows.contains { $0.stage == "denoising_step_01" && $0.metric == "stage_duration_ns" })
  #else
    #expect(variant == .minimal)
  #endif
}

@Test func unloadingKeepsQueueVisible() throws {
  let t = Sandbox()
  defer { t.clean() }
  let dir = try t.dir(t.store().snapshot)
  func install() throws { try dir.file(asset.path, O_CREAT | O_RDWR).write(contentsOf: bytes) }
  try install()
  let started = DispatchSemaphore(value: 0)
  let finish = DispatchSemaphore(value: 0)
  let unloading = DispatchSemaphore(value: 0)
  let release = DispatchSemaphore(value: 0)
  let done = DispatchSemaphore(value: 0)
  var profile = try ModelProfile.klein { _ in
    let adapter = Fake(started, finish)
    adapter.onRelease = {
      unloading.signal()
      _ = release.wait(timeout: .now() + 30)
    }
    return adapter
  }
  profile.catalog = Catalog(testAssets: [asset])
  let s = try Service(config(t), t.root, profiles: [profile])
  Thread.detachNewThread {
    s.worker()
    done.signal()
  }
  defer {
    finish.signal()
    release.signal()
    s.shutdown()
    #expect(done.wait(timeout: .now() + 30) == .success)
  }
  _ = try run(s, generation(.detach, "gate"))
  try #require(started.wait(timeout: .now() + 30) == .success)
  var cancel = Command(.job_cancel)
  cancel.job_id = try #require(run(s, generation()).first?.submission?.job_id)
  try dir.unlink(asset.path)
  try install()
  finish.signal()
  try #require(unloading.wait(timeout: .now() + 30) == .success)
  #expect(throws: StructuredError.self) { try run(s, .init(.maintenance_lock)) }
  _ = try run(s, cancel)
  #expect(try run(s, .init(.maintenance_lock)).first?.status?.maintenance_locked == true)
}

@Test func privateOriginalAndSharedResidency() throws {
  let t = Sandbox()
  defer { t.clean() }
  var store = try t.store()
  store.catalog = Catalog(testAssets: [asset])
  try t.dir(t.hub).file(asset.path, O_CREAT | O_RDWR).write(contentsOf: bytes)
  _ = try store.run("import", source: t.hub)
  let s = try Service(config(t), t)
  let job = try generation(.events)
  let done = DispatchSemaphore(value: 0)
  Thread.detachNewThread {
    s.worker()
    done.signal()
  }
  defer {
    s.shutdown()
    #expect(done.wait(timeout: .now() + 30) == .success)
  }
  #expect(try run(s, job).contains { $0.event?.event.stage == "model_load" })
  let receipt = try #require(Receipt(t.root, store.root, shared: false))
  try receipt.invalidate()
  #expect(s.capabilities().models.first?.state == .resident)
  #expect(try !run(s, job).contains { $0.event?.event.stage == "model_load" })
}

// Two real request contracts and a third synthetic adapter sharing the tiny
// Klein test source. Each costs 100 units resident plus 20 workspace.
private struct Mixed {
  let s: Service
  let started = DispatchSemaphore(value: 0), gate = DispatchSemaphore(value: 0)
  let done = DispatchSemaphore(value: 0)
  final class Pressure: Sendable {
    let flag = Mutex(false)
    let once = DispatchSemaphore(value: 0)
  }
  let pressure: Pressure
  static let names = [BundleSpec.klein.model, BundleSpec.z.model, "test/third"]
  init(
    _ t: Sandbox, _ budget: Int, buffered: Bool = false,
    setup: @escaping @Sendable (Int, Fake) throws -> Void = { _, _ in }
  ) throws {
    let signal = Pressure()
    pressure = signal
    var env = t.env
    env["RESUT_MEMORY_BUDGET_BYTES"] = String(budget)
    let cfg = try ServiceConfig(
      env, config(t).caps, physicalMemory: fakePhysicalMemory,
      pressure: {
        signal.once.wait(timeout: .now()) == .success
          ? "transient" : signal.flag.withLock { $0 ? "pressure" : nil }
      })
    var profiles = [ModelProfile]()
    for (i, name) in Self.names.enumerated() {
      let b: BundleSpec = i == 1 ? .z : .klein
      var store = try t.store()
      store.catalog = Catalog(testAssets: [asset], bundle: b)
      try t.dir(store.snapshot).file(asset.path, O_CREAT | O_RDWR).write(contentsOf: bytes)
      var discovery = b.capability
      discovery.model = name
      let real = try (i == 1 ? ModelProfile.z : ModelProfile.klein) { _ in throw Failure("unused") }
      profiles.append(
        ModelProfile(
          discovery: discovery, cursor: "m" + String(i), catalog: store.catalog,
          validate: { req in
            var copy = req
            copy.model = b.model
            var value = try EffectiveSettings.reference(copy, b)
            value.model = name
            return value
          },
          plan: { _, _, limit, kind in
            if buffered {
              return try real.plan(512, 512, limit, kind == .converted ? kind : .bufferedOriginal)
            }
            return try Plan.fit(100, 20, limit)
          },
          make: { [started, gate] _ in
            let fake = Fake(started, gate)
            fake.loading = buffered && i == 1
            fake.onRelease = { signal.flag.withLock { $0 = false } }
            try setup(i, fake)
            return fake
          }))
    }
    s = try Service(cfg, t.root, profiles: profiles)
  }
  func start() {
    Thread.detachNewThread { [s, done] in
      s.worker()
      done.signal()
    }
  }
  func stop() {
    gate.signal()
    s.shutdown()
    #expect(done.wait(timeout: .now() + 30) == .success)
  }
  func submit(_ i: Int, _ prompt: String = "ok") throws -> String {
    var c = try generation(.detach, prompt)
    let b: BundleSpec = i == 1 ? .z : .klein
    c.request?.model = Self.names[i]
    c.request?.revision = b.pin
    c.request?.parameters.scheduler = b.scheduler
    c.request?.parameters.guidance = Double(b.guidance)
    return try #require(run(s, c).first?.submission?.job_id)
  }
  func wait(_ id: String) throws -> JobOutcome {
    var c = Command(.job_wait)
    c.job_id = id
    c.events = false
    return try #require(run(s, c).last?.result?.outcome)
  }
  func states() -> [ModelState] { s.capabilities().models.map(\.state) }
}

@Test func drainsTeardownBeforeNextLoad() throws {
  final class Probe: NSObject {
    let released: DispatchSemaphore
    init(_ released: DispatchSemaphore) { self.released = released }
    deinit { released.signal() }
  }
  let released = DispatchSemaphore(value: 0)
  try checkModelSwitch { index, fake in
    if index == 1 {
      fake.onRelease = { _ = Unmanaged.passRetained(Probe(released)).autorelease() }
    } else if released.wait(timeout: .now()) != .success {
      throw Failure("teardown object still alive at next load")
    }
  }
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["RESUT_GPU_TESTS"] == "1"))
func releasesMetalBeforeNextLoad() throws {
  let device = try #require(MTLCreateSystemDefaultDevice())
  let before = Mutex(0)
  let size = 128 << 20
  try checkModelSwitch { index, fake in
    if index == 1 {
      let buffer = try #require(device.makeBuffer(length: size, options: .storageModeShared))
      let queue = try #require(device.makeCommandQueue())
      let command = try #require(queue.makeCommandBuffer())
      let blit = try #require(command.makeBlitCommandEncoder())
      blit.fill(buffer: buffer, range: 0..<size, value: 1)
      blit.endEncoding()
      command.commit()
      command.waitUntilCompleted()
      try #require(command.status == .completed)
      fake.onRelease = {
        withExtendedLifetime(buffer) { before.withLock { $0 = device.currentAllocatedSize } }
      }
    } else {
      let freed = before.withLock { $0 } - device.currentAllocatedSize
      guard freed >= size * 3 / 4 else { throw Failure("Metal bytes released: \(freed)") }
    }
  }
}

private func checkModelSwitch(_ setup: @escaping @Sendable (Int, Fake) throws -> Void) throws {
  let t = Sandbox()
  defer { t.clean() }
  let m = try Mixed(t, 150, setup: setup)
  m.start()
  defer { m.stop() }
  for i in [1, 0] {
    let result = try m.wait(m.submit(i))
    #expect(result.state == .succeeded, "\(String(describing: result.error))")
  }
}

@Test func fifoSwitchAfterQueuedKlein() throws {
  let t = Sandbox()
  defer { t.clean() }
  let m = try Mixed(t, 150)
  m.start()
  defer { m.stop() }
  let first = try m.submit(0, "gate")
  try #require(m.started.wait(timeout: .now() + 30) == .success)
  let second = try m.submit(0)
  let last = try m.submit(1)
  m.gate.signal()
  for id in [first, second, last] { #expect(try m.wait(id).state == .succeeded) }
  #expect(m.states().prefix(2) == [.available, .resident])
}

@Test(arguments: [false, true]) func dispatchQueueProtection(cancel: Bool) throws {
  let t = Sandbox()
  defer { t.clean() }
  let m = try Mixed(t, 220)
  let a = try m.submit(0)
  let b = try m.submit(1)
  let switchID = try m.submit(2)
  let queued = try m.submit(0)
  let last = try m.submit(1)
  if cancel {
    var c = Command(.job_cancel)
    c.job_id = queued
    _ = try run(m.s, c)
  }
  m.start()
  defer { m.stop() }
  for id in [a, b, last] { #expect(try m.wait(id).state == .succeeded) }
  let switched = try m.wait(switchID)
  if cancel {
    #expect(try m.wait(queued).state == .cancelled)
    #expect(switched.state == .succeeded)
    #expect(m.states() == [.available, .resident, .resident])
  } else {
    #expect(switched.error?.code == .resource_refused)
    #expect(try m.wait(queued).state == .succeeded)
    #expect(m.states() == [.resident, .resident, .available])
  }
}

@Test(arguments: [false, true]) func retainedHistoryAndPressure(reclaim: Bool) throws {
  let t = Sandbox()
  defer { t.clean() }
  let m = try Mixed(t, 320)
  let first = try m.submit(0)
  let second = try m.submit(1)
  let id = try m.submit(2, "gate")
  let queued = try m.submit(0)
  m.start()
  defer { m.stop() }
  try #require(m.started.wait(timeout: .now() + 30) == .success)
  m.pressure.flag.withLock { $0 = reclaim }
  m.gate.signal()
  let outcome = try m.wait(id)
  #expect(outcome.state == .succeeded)
  for job in [first, second, queued] { #expect(try m.wait(job).state == .succeeded) }
  #expect(m.states() == [.resident, reclaim ? .available : .resident, .resident])
  let policy = reclaim ? "unload_other" : "retain_other"
  let (json, plan) = try storedPlan(t, id)
  #expect(json == "{\"decision\":\"" + policy + "\",\"other_weights_bytes\":200}")
  #expect(plan.resident_bytes == (reclaim ? 200 : 300))
  #if Telemetry
    let rows = try #require(outcome.measurements)
    #expect(
      rows.first { $0.metric == "retained_other_model_bytes" }?.observation.value
        == (reclaim ? 100 : 200))
    #expect(
      rows.first { $0.metric == "unloaded_other_model_bytes" }?.observation.value
        == (reclaim ? 100 : 0))
    #if Profiling
      #expect(rows.contains { $0.metric == "residency_" + policy })
    #endif
  #endif
}

@Test func transientPressureProtectsQueuedSwitch() throws {
  let t = Sandbox()
  defer { t.clean() }
  let m = try Mixed(t, 220)
  m.start()
  defer { m.stop() }
  _ = try m.submit(0)
  _ = try m.submit(1, "gate")
  try #require(m.started.wait(timeout: .now() + 30) == .success)
  let switched = try m.submit(2)
  _ = try m.submit(0)
  m.pressure.once.signal()
  let last = try m.submit(1)
  m.gate.signal()
  #expect(try m.wait(switched).error?.code == .resource_refused)
  #expect(try m.wait(last).state == .succeeded)
  #expect(m.states() == [.resident, .resident, .available])
}

@Test func storedAndArithmeticPrecision() throws {
  var b = BundleSpec.klein
  b.fp32Arithmetic.insert("vae")
  b.fp32Weights.insert("denoiser")
  let settings = try EffectiveSettings.reference(#require(generation().request), b)
  let vae = try #require(settings.precision.first { $0.component == "vae" })
  let denoiser = try #require(settings.precision.first { $0.component == "denoiser" })
  #expect(vae.weights == .bf16 && vae.arithmetic == .f32)
  #expect(denoiser.weights == .f32 && denoiser.arithmetic == .bf16)
}

@Test func bufferedWarmDispatch() throws {
  let t = Sandbox()
  defer { t.clean() }
  let m = try Mixed(t, 48 << 30, buffered: true)
  let ids = try [m.submit(1, "gate"), m.submit(0), m.submit(1), m.submit(0)]
  m.start()
  defer { m.stop() }
  try #require(m.started.wait(timeout: .now() + 30) == .success)
  #expect(m.states()[1] == .loading)
  m.gate.signal()
  for id in ids { #expect(try m.wait(id).state == .succeeded) }
  #expect(m.states() == [.resident, .resident, .available])
}

@Test func failedPendingLoadIsNotCounted() throws {
  let t = Sandbox()
  defer { t.clean() }
  let m = try Mixed(t, 48 << 30, buffered: true)
  m.start()
  defer { m.stop() }
  #expect(try m.wait(m.submit(1, "fail")).state == .failed)
  let result = try m.wait(m.submit(1))
  #expect(result.state == .succeeded)
  #if Telemetry
    let loads = result.measurements?.first { $0.metric == "model_loads" }
    #expect(loads?.observation.value == 1)
  #endif
}

private func storedPlan(_ t: Sandbox, _ id: String) throws -> (String, Plan) {
  var db: OpaquePointer?
  var statement: OpaquePointer?
  try #require(
    sqlite3_open_v2(t.root + "/jobs.sqlite3", &db, SQLITE_OPEN_READONLY, nil) == SQLITE_OK)
  defer {
    sqlite3_finalize(statement)
    sqlite3_close(db)
  }
  try #require(
    sqlite3_prepare_v2(db, "SELECT residency_plan,record FROM jobs WHERE id=?", -1, &statement, nil)
      == SQLITE_OK)
  try #require(
    sqlite3_bind_text(statement, 1, id, -1, unsafeBitCast(-1, to: sqlite3_destructor_type.self))
      == SQLITE_OK)
  try #require(sqlite3_step(statement) == SQLITE_ROW)
  let json = String(cString: try #require(sqlite3_column_text(statement, 0)))
  let data = Data(String(cString: sqlite3_column_text(statement, 1)).utf8)
  return (json, try JSONDecoder().decode(Record.self, from: data).plan)
}

// This budget used to select simultaneous bindings. Only the admission
// check needs a large host: the fake generator reads one tiny asset.
@Test
func qwenDispatchAlwaysStages() throws {
  let t = Sandbox()
  defer { t.clean() }
  let allowance = 32 * (768 << 10)
  var profile = try ModelProfile.image(true, counter: { _ in { _ in allowance } }) { _ in
    Fake(.init(value: 0))
  }
  let weights = QwenWeights(profile.catalog)
  var b = profile.catalog.bundle
  b.tokenizer = asset.path
  profile.catalog = Catalog(testAssets: [asset], bundle: b)
  var store = try t.store()
  store.catalog = profile.catalog
  try t.dir(store.snapshot).file(asset.path, O_CREAT | O_RDWR).write(contentsOf: bytes)
  var env = t.env
  env["RESUT_MEMORY_BUDGET_BYTES"] = String(36 << 30)
  let cfg = try ServiceConfig(env, config(t).caps, physicalMemory: fakePhysicalMemory, pressure: { nil })
  var klein = try ModelProfile.klein { _ in Fake(.init(value: 0)) }
  klein.catalog = Catalog(testAssets: [asset])
  try t.dir(t.store().snapshot).file(asset.path, O_CREAT | O_RDWR).write(contentsOf: bytes)
  let s = try Service(cfg, t.root, profiles: [profile, klein])
  Thread.detachNewThread { s.worker() }
  defer { s.shutdown() }
  var c = try generation(.wait)
  c.request?.model = b.model
  c.request?.revision = b.pin
  c.request?.parameters.steps = nil
  c.request?.parameters.scheduler = nil
  c.request?.parameters.guidance = nil
  for side in [512, 1024, 512] {
    c.request?.width = side
    c.request?.height = side
    let job = try #require(run(s, c).first?.result)
    try #require(job.outcome.state == .succeeded)
    let plan = try storedPlan(t, job.job_id).1
    let resident = weights.text + weights.vae
    let peak = weights.peak(QwenMemory(side, side)) + allowance
    #expect(plan.resident_bytes == resident)
    #expect(plan.peak_bytes == peak)
    #expect(plan.headroom_bytes == cfg.budget - peak)
    #if Telemetry
      let rows = try #require(job.outcome.measurements)
      #expect(rows.first { $0.metric == "estimated_peak_bytes" }?.observation.value == Double(peak))
      #expect(rows.first { $0.metric == "resident_weights_bytes" }?.observation.value == Double(resident))
    #endif
  }
  let other = try #require(run(s, generation(.wait)).first?.result)
  let (decision, plan) = try storedPlan(t, other.job_id)
  #expect(decision.contains("retain_other"))
  #expect(try plan.resident_bytes == Plan.klein(256, 256, budget: cfg.budget).resident_bytes + weights.vae)
  _ = try run(s, Command(.stop))
}

@Test func modelPrecisionProfile() throws {
  for b in BundleSpec.all where !b.flux3 {
    var r = try #require(generation().request)
    r.model = b.model
    r.revision = b.pin
    r.parameters.guidance = nil
    r.parameters.steps = nil
    r.parameters.scheduler = nil
    let s = try EffectiveSettings.reference(r, b)
    let text = b == .z ? "bf16" : "f32"
    let vae = b.qwen && b.steps == 40 ? "f32" : "bf16"
    #expect(
      s.precision.map(\.weights.rawValue) == ["bf16", "bf16", "bf16", vae, b.qwen ? "f32" : "bf16"])
    #expect(
      s.precision.map(\.arithmetic.rawValue) == [
        text, "bf16", "f32", b.qwen ? "f32" : "bf16", "f32",
      ])
    #expect(s.precision.allSatisfy { $0.accumulator == .f32 })
    #if Telemetry
      let trace = try Trace(Sampling([:]) { _, d, _ in d }, uptime())
      trace.precision(s)
      let rows = try trace.finish(Plan.klein(512, 512, budget: Int.max), false, 1).filter {
        $0.source == "resut_profile"
      }
      let expected = [
        "text_encoder/arithmetic_dtype_" + text, "text_encoder/stored_weights_bf16",
        "denoiser/arithmetic_dtype_bf16", "denoiser/stored_weights_bf16",
        "scheduler/arithmetic_dtype_f32",
        "vae/arithmetic_dtype_" + (b.qwen ? "f32" : "bf16"), "vae/stored_weights_" + vae,
        "pixels/arithmetic_dtype_f32",
      ]
      #expect(rows.map { ($0.stage ?? "") + "/" + $0.metric } == (b == .z ? [] : expected))
      for row in rows {
        #expect(row.unit == .count && row.observation.value == 1)
        #expect(
          row.observation.method?.aggregation == .instant
            && row.observation.method?.clock == Clock.none)
      }
    #endif
  }
}

@Test func interruptedFluxFallback() throws {
  let t = Sandbox()
  defer { t.clean() }
  var req = try #require(generation().request)
  let b = BundleSpec.fluxThree
  req.model = b.model
  req.revision = b.pin
  req.parameters.steps = nil
  req.parameters.scheduler = nil
  req.parameters.guidance = nil
  var settings = try EffectiveSettings.reference(req, b)
  let id = "job-" + String(repeating: "1", count: 32)
  do {
    let history = try History(t.root)
    var record = try Record(snapshot: JobSnapshot(config(t).caps.engine, id, req, settings),
      plan: Plan.klein(256, 256, budget: Int.max))
    record.snapshot.state = .cancelling
    try history.save(record, insert: true)
    #expect(settings.optimizations.removeValue(forKey: EffectiveSettings.accelerated) == true)
    try history.resolve(id, settings)
    #expect(try history.get(id).snapshot.state == .cancelling)
  }
  let recovered = try History(t.root).get(id).snapshot
  #expect(recovered.state == .interrupted && recovered.effective_settings?.optimizations.isEmpty == true)
  #if Telemetry
    let trace = try Trace(Sampling([:]) { _, d, _ in d }, uptime())
    trace.fluxProducts(1, fallback: true)
    let rows = try trace.finish(Plan.klein(256, 256, budget: Int.max), false, 1)
    #expect(rows.first { $0.metric == "flux_strict_fallback" }?.observation.value == 1)
  #endif
}

@Test func fluxServiceLifecycle() throws {
  let t = Sandbox()
  defer { t.clean() }
  var b = BundleSpec.fluxThree
  b.tokenizer = asset.path
  let started = DispatchSemaphore(value: 0)
  var profile = try ModelProfile.fluxThree(counter: { data in
    #expect(data == bytes)
    return { prompt in
      if prompt == "long" { throw StructuredError(.invalid_input, "too long", field: "/prompt") }
      return 80 << 19
    }
  }) { _ in
    let adapter = Fake(started)
    adapter.strictFallback = true
    return adapter
  }
  profile.catalog = Catalog(testAssets: [asset], bundle: b)
  var store = try t.store()
  store.catalog = profile.catalog
  try t.dir(store.snapshot).file(asset.path, O_CREAT | O_RDWR).write(contentsOf: bytes)
  var cfg = try config(t)
  cfg.caps.models = [b.capability]
  let s = try Service(cfg, t.root, profiles: [profile])
  let done = DispatchSemaphore(value: 0)
  Thread.detachNewThread { s.worker(); done.signal() }
  defer {
    s.shutdown()
    #expect(done.wait(timeout: .now() + 7) == .success)
  }
  var c = try generation(.wait, "long")
  c.request?.model = b.model
  c.request?.revision = b.pin
  c.request?.parameters.steps = nil
  c.request?.parameters.scheduler = nil
  c.request?.parameters.guidance = nil
  do {
    _ = try run(s, c)
    Issue.record("prompt limit ignored")
  } catch let e as StructuredError { #expect(e.code == .invalid_input) }
  #expect(s.capabilities().models.first?.state == .available)
  c.request?.prompt = "ok"
  let job = try #require(run(s, c).first?.result)
  #expect(job.outcome.state == .succeeded)
  #expect(job.outcome.effective_settings?.steps == 16)
  #expect(job.outcome.effective_settings?.optimizations.isEmpty == true)
  #expect(s.capabilities().models.first?.state == .resident)
  var status = Command(.job_status)
  status.job_id = job.job_id
  #expect(try run(s, status).first?.job?.effective_settings?.optimizations.isEmpty == true)
  c.delivery = .detach
  c.request?.prompt = "hold"
  let id = try #require(run(s, c).first?.submission?.job_id)
  try #require(started.wait(timeout: .now() + 30) == .success)
  status.job_id = id
  let live = try #require(run(s, status).first?.job)
  #expect(live.state == .running && live.effective_settings?.optimizations.isEmpty == true)
  var cancel = Command(.job_cancel)
  cancel.job_id = id
  _ = try run(s, cancel)
  var wait = Command(.job_wait)
  wait.job_id = id
  wait.events = false
  #expect(try run(s, wait).first?.result?.outcome.state == .cancelled)
}

@Test func fatalShutdownClosesAdmissionBeforeUnload() throws {
  let t = Sandbox()
  defer { t.clean() }
  let entered = DispatchSemaphore(value: 0), release = DispatchSemaphore(value: 0)
  let m = try Mixed(t, 220) { _, fake in
    fake.onRelease = {
      entered.signal()
      _ = release.wait(timeout: .now() + 30)
    }
  }
  var db: OpaquePointer?
  try #require(sqlite3_open(t.root + "/jobs.sqlite3", &db) == SQLITE_OK)
  defer { sqlite3_close(db) }
  let trigger = """
    CREATE TRIGGER fail_finish BEFORE UPDATE ON jobs WHEN NEW.completed IS NOT NULL
    BEGIN SELECT RAISE(ABORT, 'injected completion failure'); END
    """
  try #require(sqlite3_exec(db, trigger, nil, nil, nil) == SQLITE_OK)
  m.start()
  defer { release.signal(); m.stop() }
  _ = try m.submit(0)
  try #require(entered.wait(timeout: .now() + 30) == .success)
  #expect(m.s.failed && !m.s.stopped)
  do {
    _ = try m.submit(1)
    Issue.record("admitted a job during fatal teardown")
  } catch let e as StructuredError { #expect(e.code == .unavailable) }
  #expect(throws: StructuredError.self) { try run(m.s, .init(.maintenance_resume)) }
}

@Test func staleDuringUnload() throws {
  let t = Sandbox()
  defer { t.clean() }
  let entered = DispatchSemaphore(value: 0), release = DispatchSemaphore(value: 0)
  let gone = DispatchSemaphore(value: 0)
  let m = try Mixed(t, 220) { index, fake in
    if index == 0 {
      fake.onRelease = {
        entered.signal()
        _ = release.wait(timeout: .now() + 30)
      }
    } else if index == 1 {
      fake.onRelease = { gone.signal() }
    } else if gone.wait(timeout: .now()) != .success {
      throw Failure("second stale adapter still resident")
    }
  }
  func replace(_ b: BundleSpec) throws {
    var store = try t.store()
    store.catalog = Catalog(testAssets: [asset], bundle: b)
    try bytes.write(to: URL(fileURLWithPath: store.snapshot + "/" + asset.path), options: .atomic)
    var c = Command(.model_inspect)
    c.model = b.model
    c.revision = b.pin
    _ = try run(m.s, c)
  }
  m.start()
  defer { release.signal(); m.stop() }
  try #require(m.wait(m.submit(0)).state == .succeeded)
  let second = try m.submit(1, "gate")
  try #require(m.started.wait(timeout: .now() + 30) == .success)
  try replace(.klein)
  let third = try m.submit(2)
  m.gate.signal()
  try #require(entered.wait(timeout: .now() + 30) == .success)
  try replace(.z)
  release.signal()
  #expect(try m.wait(second).state == .succeeded)
  #expect(try m.wait(third).state == .succeeded)
}


@Test
func fallbackChargeSurvivesRefresh() throws {
  let t = Sandbox()
  defer { t.clean() }
  try t.dir(t.store().snapshot).file(asset.path, O_CREAT | O_RDWR).write(contentsOf: bytes)
  let loads = Mutex(0)
  var profile = try ModelProfile.klein { files in
    try #require(files.kind == .mappedOriginal)
    let isolated = try files.isolate(asset.path, { _ in TinyStorage() }, buffered: true)
    try #require(isolated.storage != nil)
    loads.withLock { $0 += 1 }
    let adapter = Fake(.init(value: 0))
    adapter.onRelease = { withExtendedLifetime(isolated) {} }
    return adapter
  }
  profile.catalog = Catalog(testAssets: [asset], roles: [asset.path: [:]])
  var env = t.env
  env["RESUT_MEMORY_BUDGET_BYTES"] = String(24 << 30)
  let cfg = try ServiceConfig(env, config(t).caps, physicalMemory: fakePhysicalMemory, pressure: { nil })
  let s = try Service(cfg, t.root, profiles: [profile])
  Thread.detachNewThread { s.worker() }
  defer { s.shutdown() }
  let expected = try Plan.klein(256, 256, budget: cfg.budget, buffered: true)
  for _ in 0..<2 {
    let job = try #require(run(s, generation(.wait)).first?.result)
    try #require(job.outcome.state == .succeeded)
    let plan = try storedPlan(t, job.job_id).1
    #expect(plan.resident_bytes == expected.resident_bytes)
    #expect(plan.peak_bytes == expected.peak_bytes)
    #if Telemetry
      let rows = try #require(job.outcome.measurements)
      #expect(rows.first { $0.metric == "resident_weights_bytes" }?.observation.value == Double(expected.resident_bytes))
    #endif
  }
  #expect(loads.withLock { $0 } == 1)
  #expect(s.capabilities().models.first?.admissible_max_square == 1552)
  _ = try run(s, Command(.stop))
}

@Test func historyLockEndsWithOwner() throws {
  let t = Sandbox()
  defer { t.clean() }
  // dup shares the open file description, just like a child before exec.
  let inherited: Int32
  do {
    let owner = try History(t.root)
    inherited = dup(owner.lock.fileDescriptor)
    try #require(inherited >= 0)
    #expect(throws: Failure.self) { try History(t.root) }
    withExtendedLifetime(owner) {}
  }
  defer { close(inherited) }
  _ = try History(t.root)
}
