import Foundation
import ResutContracts

// Only the worker creates and calls the adapter. Dropping it releases residency.
package protocol Generator: AnyObject {
  func load(checkpoint: () throws -> Void) throws
  func generate(_ request: GenerationRequest, checkpoint: (Event?) throws -> Void) throws -> Data
}
struct ServiceConfig: Sendable {
  let env: [String: String], budget: Int
  var caps: Capabilities
  let pressure: @Sendable () -> String?
  init(
    _ env: [String: String], _ capabilities: Capabilities,
    pressure: @escaping @Sendable () -> String? = memoryPressure
  ) throws {
    self.env = env
    self.pressure = pressure
    func setting(_ name: String, _ value: Int, _ max: Int) throws -> Int {
      guard let s = env[name] else { return value }
      guard let n = Int(s), n > 0, n <= max else { throw Failure("invalid " + name) }
      return n
    }
    let physical = Int(ProcessInfo.processInfo.physicalMemory)
    budget = try setting("RESUT_MEMORY_BUDGET_BYTES", physical / 4 * 3, physical)
    caps = capabilities
    caps.limits.waiting_jobs = try setting("RESUT_WAITING_JOBS", 16, 16)
    caps.limits.concurrent_connections = try setting("RESUT_CONNECTIONS", 32, 32)
  }
  func store() throws -> ModelStore {
    try ModelStore(root: nil, readOnly: true, operation: Operation(), environment: env)
  }
}
func memoryPressure() -> String? {
  var level: UInt32 = 0
  var n = 4
  guard sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &n, nil, 0) == 0 else {
    return "cannot check macOS unified-memory pressure: " + String(cString: strerror(errno))
  }
  return level == 1 ? nil : "macOS unified-memory pressure level \(level); free memory and retry"
}

private struct Waiting {
  let id: String, accepted: Double
}
// The condition serializes mutable state and SQLite. A separate lock serializes verification.
final class Service: @unchecked Sendable {
  let config: ServiceConfig
  private let changed = NSCondition()
  private let verification = NSLock()
  private let history: History
  private let lease: FileHandle?
  private var inventory: IpcResponse
  private var cacheError: StructuredError?
  private var phase = DaemonState.ready, stop = false, fatal = false
  private var active: String?, resident = ModelState.available
  private var queue = [Waiting]()
  private var streams = [String: [UUID: [JobEvent]]]()
  private var reclaim = false
  private let simulated: Bool
  init(_ config: ServiceConfig, _ path: String, simulated: Bool = false) throws {
    self.config = config
    self.simulated = simulated
    let store = try config.store()
    history = try History(path)
    lease = try Dir.root(store.root, create: true)?.lock(store.op, shared: true)
    let m = try store.catalog.manifest()
    var info = ModelSummary(m)
    if simulated { info.install(.bf16, bytes: 14_078_577_094, shared: true) }
    inventory = IpcResponse(info, m)
    refresh(receiptOnly: true)
  }
  private func refresh(receiptOnly: Bool = false) {
    if simulated { return }
    verification.lock()
    defer { verification.unlock() }
    do {
      let r = try config.store().run("inspect", receiptOnly: receiptOnly)
      changed.withLock {
        inventory = r
        cacheError = nil
        if r.reply.model?.state != .available {
          reclaim = true
          changed.broadcast()
        }
      }
    } catch {
      let e =
        error as? StructuredError ?? StructuredError(.integrity_failed, String(describing: error))
      changed.withLock {
        cacheError = e
        reclaim = true
        changed.broadcast()
      }
    }
  }
  private func summary() -> ModelSummary? {
    guard var m = inventory.reply.model else { return nil }
    if cacheError != nil {
      m.state = .error
      m.installed_precisions = []
      m.cache_bytes = 0
    } else if let i = m.installed_precisions?.firstIndex(where: { $0.precision == .bf16 }) {
      m.state = resident
      m.installed_precisions?[i].state = resident
      m.referenced = active != nil || !queue.isEmpty
    }
    return m
  }
  func capabilities() -> Capabilities {
    changed.withLock {
      var caps = config.caps
      guard let m = summary() else { return caps }
      guard var c = caps.models.first else { return caps }
      c.state = m.state
      c.license = m.license
      c.store_bytes = m.store_bytes
      c.original_bytes = m.original_bytes
      c.partial_bytes = m.partial_bytes
      c.cache_bytes = m.cache_bytes
      c.installed_precisions = m.installed_precisions
      if let i = m.installed_precisions?.firstIndex(where: { $0.precision == .bf16 }) {
        let max =
          stride(from: 2048, through: 256, by: -16).first {
            (try? Plan.klein($0, $0, budget: config.budget)) != nil
          } ?? 0
        c.admissible_max_square = max
        c.installed_precisions?[i].admissible_max_square = max
      }
      caps.models[0] = c
      return caps
    }
  }
  func shutdown() {
    changed.withLock {
      stop = true
      if phase == .ready { phase = .draining }
      changed.broadcast()
    }
  }
  var failed: Bool { changed.withLock { fatal } }
  var stopped: Bool { changed.withLock { phase == .stopping } }
  private func status() -> IpcResponse {
    .init(DaemonStatus(phase, config.caps.engine, queue.count, active))
  }
  private func emit(_ r: Record, _ event: Event, offset: Int = 0) {
    guard let watchers = streams[r.id]?.keys else { return }
    let message = JobEvent(r.id, r.sequence + offset, nowMS(), event)
    for token in watchers { streams[r.id]?[token]?.append(message) }
    changed.broadcast()
  }
  private func transition(_ r: inout Record, _ to: JobState) throws {
    let old = r.snapshot.state
    r.sequence += 1
    r.snapshot.state = to
    try history.save(r)
    emit(r, Event(old, to))
  }
  private func finish(_ r: inout Record, _ outcome: JobOutcome) throws {
    let old = r.snapshot.state
    try r.finish(outcome)
    try history.save(r)
    emit(r, Event(old, r.snapshot.state), offset: -1)
    emit(r, r.snapshot.result(outcome))
  }
  private func fail(_ r: inout Record, _ code: ErrorCode, _ message: String) throws {
    var e = StructuredError(code, message)
    e.context.job_id = r.id
    try finish(&r, JobOutcome(e))
  }
  private func watch(
    _ r: Record, events: Bool, closed: () -> Bool, send: (IpcResponse) throws -> Void
  ) throws {
    let token = UUID()
    streams[r.id, default: [:]][token] = []
    defer {
      streams[r.id]?[token] = nil
      if streams[r.id]?.isEmpty == true { streams[r.id] = nil }
    }
    func deliver(_ message: JobEvent) throws {
      changed.unlock()
      defer { changed.lock() }
      try send(IpcResponse(message, events: events))
    }
    if let outcome = r.snapshot.outcome {
      return try deliver(JobEvent(r.id, r.sequence, nowMS(), r.snapshot.result(outcome)))
    }
    if events && r.snapshot.state == .queued { try deliver(JobEvent(r.id, 0, nowMS(), .queued)) }
    while !fatal && !closed() {
      if let next = streams[r.id]?[token]?.first {
        streams[r.id]?[token]?.removeFirst()
        if events || next.event.type == .result { try deliver(next) }
        if next.event.type == .result { return }
      } else {
        _ = changed.wait(until: Date(timeIntervalSinceNow: 0.25))
      }
    }
  }
  private func awaitPressure(check: () throws -> Void = {}) throws {
    let end = uptime() + 2
    while let reason = config.pressure() {
      try check()
      reclaim = true
      changed.broadcast()
      guard uptime() < end else { throw StructuredError(.resource_refused, reason) }
      _ = changed.wait(until: Date(timeIntervalSinceNow: 0.1))
    }
  }
  func execute(_ c: Command, closed: () -> Bool = { false }, send: (IpcResponse) throws -> Void)
    throws
  {
    if [.model_list, .model_inspect].contains(c.op)
      || (c.op == .generate && changed.withLock({ phase == .ready }))
    {
      refresh()
    }
    changed.lock()
    defer { changed.unlock() }
    var response: IpcResponse
    switch c.op {
    case .status: response = status()
    case .hardware: response = try .hardware()
    case .stop:
      stop = true
      phase = phase == .stopping ? .stopping : .draining
      changed.broadcast()
      let end = uptime() + 60
      while phase != .stopping {
        if uptime() >= end {
          throw StructuredError(
            .deadline_exceeded, "daemon is still draining; query status or retry stop")
        }
        _ = changed.wait(until: Date(timeIntervalSinceNow: 0.1))
      }
      if fatal {
        throw StructuredError(
          .execution_failed, "worker failed while draining; restart to reconcile jobs")
      }
      response = status()
    case .model_list:
      guard let page = c.page, (1...100).contains(page.limit),
        page.cursor == nil || page.cursor == pipeline
      else {
        throw StructuredError(
          .invalid_input,
          "model list requires a limit from 1 to 100 and a cursor issued by the daemon")
      }
      response = IpcResponse(
        models: page.cursor == nil ? [summary()].compactMap { $0 } : [], cursor: nil)
    case .model_inspect:
      guard c.model == modelID, c.revision == pin else {
        throw StructuredError(
          .unsupported_capability,
          "model and revision are not a pinned bundle; see resut capabilities")
      }
      if let cacheError { throw cacheError }
      response = inventory
      response.reply.model = summary()
    case .generate:
      guard phase == .ready else {
        throw failure(
          .unavailable, "generation deferred while draining or under an idle maintenance lease")
      }
      guard let req = c.request, let delivery = c.delivery else {
        throw Failure("missing generation request")
      }
      let settings = try EffectiveSettings.klein(req)
      if let cacheError { throw cacheError }
      guard inventory.reply.model?.state == .available else {
        throw StructuredError(
          .unavailable,
          "No installed conversion or complete verified pinned snapshot in the shared Hugging Face cache. Run resut model download "
            + modelID + " --precision bf16", field: "/parameters/precision")
      }
      let plan = try Plan.klein(req.width, req.height, budget: config.budget)
      try awaitPressure()
      guard phase == .ready else {
        throw failure(
          .unavailable, "generation deferred while draining or under an idle maintenance lease")
      }
      try expireLocked()
      guard queue.count < config.caps.limits.waiting_jobs else {
        var e = failure(
          .queue_full, "generation queue is full; wait for a job to finish or cancel a queued job",
          "generation_queue")
        e.retryable = true
        e.context.limit = config.caps.limits.waiting_jobs
        throw e
      }
      let id = "job-" + UUID().uuidString.lowercased().replacingOccurrences(of: "-", with: "")
      let record = Record(snapshot: JobSnapshot(config.caps.engine, id, req, settings), plan: plan)
      try history.save(record, insert: true)
      queue.append(Waiting(id: id, accepted: uptime()))
      changed.broadcast()
      if delivery != .detach {
        return try watch(record, events: delivery == .events, closed: closed, send: send)
      }
      response = IpcResponse(JobSubmission(id, record.accepted_at))
    case .job_list:
      guard let p = c.page else { throw Failure("missing page") }
      response = try history.page(p)
    case .job_cancel, .job_status, .job_wait:
      var r = try history.get(c.job_id ?? "")
      if c.op == .job_wait {
        return try watch(r, events: c.events == true, closed: closed, send: send)
      }
      if c.op == .job_cancel {
        if r.snapshot.state == .queued {
          try fail(&r, .cancelled, "job was cancelled")
          queue.removeAll { $0.id == r.id }
        } else if r.snapshot.state == .running {
          try transition(&r, .cancelling)
        }
      }
      response = IpcResponse(r.snapshot)
    case .artifact_export, .artifact_inspect:
      let (a, f) = try history.artifact(c.artifact_id ?? "")
      changed.unlock()
      defer { changed.lock() }
      if let path = c.directory { return try send(exportPNG(a, f, path)) }
      _ = try verifiedPNG(a, f)
      var r = IpcResponse(.artifact)
      r.reply.artifact = a
      return try send(r)
    default:
      throw StructuredError(
        .unsupported_capability, "operation is unavailable in this daemon build")
    }
    changed.unlock()
    defer { changed.lock() }
    try send(response)
  }
  func expire() throws {
    try changed.withLock {
      try expireLocked()
    }
  }
  private func expireLocked() throws {
    while let first = queue.first,
      uptime() - first.accepted >= Double(config.caps.limits.queue_timeout_ms) / 1000
    {
      var r = try history.get(first.id)
      try fail(&r, .deadline_exceeded, "job expired in the queue")
      queue.removeFirst()
    }
  }
  private func checkpoint(_ id: String, _ deadline: Double, _ event: Event?) throws {
    try changed.withLock {
      var r = try history.get(id)
      func check(_ record: Record) throws {
        guard record.snapshot.state != .cancelling else {
          throw StructuredError(.cancelled, "job was cancelled")
        }
        guard uptime() < deadline else {
          throw StructuredError(.deadline_exceeded, "execution deadline exceeded")
        }
      }
      try check(r)
      // A pressure wait releases the condition. Never write back a stale running state.
      if config.pressure() != nil {
        try awaitPressure { try check(history.get(id)) }
        r = try history.get(id)
        try check(r)
      }
      if let event {
        if event.stage == "text_encoder" { resident = .resident }
        r.sequence += 1
        try history.save(r)
        emit(r, event)
      }
    }
  }
  func worker(make: () throws -> any Generator) {
    var adapter: (any Generator)?
    changed.lock()
    defer {
      phase = .stopping
      changed.broadcast()
      changed.unlock()
    }
    do {
      while true {
        try expireLocked()
        if queue.isEmpty {
          if stop { return }
          if reclaim || (adapter != nil && config.pressure() != nil) {
            reclaim = false
            resident = .unloading
            changed.unlock()
            adapter = nil
            changed.lock()
            resident = .available
          }
          _ = changed.wait(until: Date(timeIntervalSinceNow: 0.1))
          continue
        }
        let id = queue.removeFirst().id
        var record = try history.get(id)
        active = id
        try transition(&record, .running)
        let deadline = uptime() + Double(config.caps.limits.job_timeout_ms) / 1000
        if adapter == nil { resident = .loading }
        changed.unlock()
        let result = autoreleasepool {
          Result<Data, Error> {
            func check(_ event: Event? = nil) throws { try checkpoint(id, deadline, event) }
            if adapter == nil {
              try check(Event("model_load"))
              let loaded = try make()
              try loaded.load { try check() }
              adapter = loaded
            }
            try check(Event("text_encoder"))
            guard let adapter else { throw Failure("model not loaded") }
            let png = try adapter.generate(record.snapshot.request, checkpoint: check)
            try check()
            return png
          }
        }
        changed.lock()
        record = try history.get(id)
        if record.snapshot.state == .cancelling {
          try fail(&record, .cancelled, "job was cancelled")
        } else {
          switch result {
          case .success(let png):
            guard let settings = record.snapshot.effective_settings else {
              throw Failure("missing settings")
            }
            let outcome: JobOutcome
            do {
              outcome = try JobOutcome(history.publish(png, record.snapshot.request), settings)
            } catch {
              let e = error as? StructuredError
              var problem = StructuredError(
                e?.code == .integrity_failed ? .integrity_failed : .resource_refused,
                e?.message ?? String(describing: error))
              problem.context.job_id = id
              outcome = JobOutcome(problem)
            }
            try finish(&record, outcome)
          case .failure(let error):
            let e = error as? StructuredError
            let code: ErrorCode
            switch e?.code {
            case .unavailable: code = .unavailable
            case .integrity_failed: code = .integrity_failed
            case .resource_refused: code = .resource_refused
            case .deadline_exceeded: code = .deadline_exceeded
            default: code = .execution_failed
            }
            try fail(&record, code, e?.message ?? String(describing: error))
          }
        }
        active = nil
        if record.snapshot.state != .succeeded {
          resident = .unloading
          changed.unlock()
          adapter = nil
          changed.lock()
          resident = .available
        }
        changed.broadcast()
      }
    } catch {
      fatal = true
      FileHandle.standardError.write(Data(("job worker: " + String(describing: error) + "\n").utf8))
    }
  }
}
