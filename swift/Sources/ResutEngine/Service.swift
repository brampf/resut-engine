import Foundation
import ResutContracts

// Only the worker creates and calls the adapter. Dropping it releases residency.
extension Generator {
  package var loading: Bool { false }
  package func resolve(_ settings: inout EffectiveSettings) throws {}
  package func releaseIdleResources() {}
}
package typealias GeneratedImage = (png: Data, warnings: [String])
package protocol Generator: AnyObject {
  var loading: Bool { get }
  func resolve(_ settings: inout EffectiveSettings) throws
  func releaseIdleResources()
  func load(checkpoint: () throws -> Void) throws
  func generate(
    _ prompt: String, _ settings: EffectiveSettings, trace: Trace?,
    checkpoint: (Event?) throws -> Void
  ) throws -> GeneratedImage
}
struct ServiceConfig: Sendable {
  #if Telemetry
    let sampling: Sampling
  #endif
  let env: [String: String], budget: Int, admissionLimit: Int
  var caps: Capabilities
  let pressure: @Sendable () -> String?
  init(
    _ env: [String: String], _ capabilities: Capabilities,
    physicalMemory: Int = Int(ProcessInfo.processInfo.physicalMemory),
    pressure: @escaping @Sendable () -> String? = memoryPressure
  ) throws {
    self.env = env
    self.pressure = pressure
    func setting(_ name: String, _ value: Int, _ max: Int) throws -> Int {
      guard let s = env[name] else { return value }
      guard let n = Int(s), n > 0, n <= max else {
        throw Failure(name + " must be an integer from 1 to " + String(max))
      }
      return n
    }
    budget = try setting("RESUT_MEMORY_BUDGET_BYTES", physicalMemory / 4 * 3, physicalMemory)
    admissionLimit = env["RESUT_MEMORY_BUDGET_BYTES"] == nil ? physicalMemory / 2 : budget
    #if Telemetry
      sampling = try Sampling(env, setting)
    #endif
    caps = capabilities
    caps.limits.waiting_jobs = try setting("RESUT_WAITING_JOBS", 16, 16)
    caps.limits.concurrent_connections = try setting("RESUT_CONNECTIONS", 32, 32)
  }
  func store(_ operation: Operation = Operation(), catalog: Catalog? = nil) throws -> ModelStore {
    try ModelStore(
      root: nil, readOnly: true, operation: operation, environment: env, catalog: catalog)
  }
}
package func memoryPressure() -> String? {
  var level: UInt32 = 0
  var n = 4
  guard sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &n, nil, 0) == 0 else {
    return "cannot check macOS unified-memory pressure: " + String(cString: strerror(errno))
  }
  return level == 1 ? nil : "macOS unified-memory pressure level \(level); free memory and retry"
}

private struct Waiting {
  let id: String, model: String, accepted: Double, allowance: Int
  let cancellation = Cancellation()
}
// The condition serializes mutable state and SQLite. A separate lock serializes verification.
final class Service: @unchecked Sendable {
  let config: ServiceConfig
  private let changed = NSCondition()
  let verification = NSLock()
  @TaskLocal static var verificationBlocked: (@Sendable () -> Void)?
  private let history: History
  private let lease: FileHandle?
  private struct Lifecycle {
    let owner: UUID
    var measurement: MeasurementLease?
    var expiry: Double?
    var guardFile: FileHandle?
  }
  private var lifecycle: Lifecycle?
  private var maintenanceLocked: Bool { lifecycle != nil && lifecycle?.measurement == nil }
  private func expireLease() {
    if let end = lifecycle?.expiry, uptime() >= end { lifecycle = nil }
  }
  private let registry: [String: Slot], ordered: [Slot]
  private let stopping = Cancellation()
  private var loaded: String?
  private var phase = DaemonState.ready, stop = false, fatal = false
  private var active: String?
  private var runningToken: Cancellation?
  private var queue = [Waiting]()
  private var streams = [String: [UUID: [JobEvent]]]()
  private var reclaim = false
  init(_ config: ServiceConfig, _ path: String, profiles: [ModelProfile]) throws {
    self.config = config
    let store = try config.store()
    history = try History(path)
    lease = try Dir.root(store.root, create: true)?.lock(store.op, shared: true)
    ordered = try profiles.map(Slot.init)
    registry = Dictionary(
      ordered.map { ($0.profile.discovery.model, $0) }, uniquingKeysWith: { first, _ in first })
    guard registry.count == profiles.count else { throw Failure("duplicate model registration") }
  }
  @discardableResult private func refresh(
    _ slot: Slot, receiptOnly: Bool = false, dispatch: Cancellation? = nil
  ) -> ModelFiles? {
    let token = dispatch ?? stopping
    while !verification.try() {
      Self.verificationBlocked?()
      if receiptOnly || token.requested { return nil }
      usleep(10000)
    }
    defer { verification.unlock() }
    do {
      let op = Operation(cancellation: token)
      try op.check()
      var store = try config.store(op, catalog: slot.profile.catalog)
      (store.previous, store.previousPrivate) = changed.withLock {
        (slot.identity, slot.privateIdentity)
      }
      var privateIdentity: Data?
      store.verifiedPrivate = { privateIdentity = $0 }
      var identity: Data?
      var snapshot: VerifiedSnapshot?
      store.verifiedSource = {
        identity = $0
        snapshot = $1
      }
      let response = try store.run("inspect", receiptOnly: receiptOnly)
      store.verifiedSource = nil
      let files = try identity.map { try ModelFiles(store, response, snapshot, identity: $0) }
      // Probe the actual descriptor and clone destination once per new source.
      // Hello uses metadata only. A surprise fallback still checks budget at allocation.
      if let snapshot, files?.kind == .mappedOriginal {
        if let prior = slot.cloneCheck, prior.identity == identity {
          files?.kind = prior.buffered ? .bufferedOriginal : .mappedOriginal
        } else if !receiptOnly {
          let buffered = try slot.profile.catalog.roles.keys.contains { path in
            try op.check()
            guard let source = snapshot.files[path]?.0 else { throw Failure("missing shard") }
            return try !IsolatedFile.canClone(source)
          }
          slot.cloneCheck = (snapshot.fingerprintData, buffered)
          files?.kind = buffered ? .bufferedOriginal : .mappedOriginal
        }
      }
      var counter = changed.withLock { slot.identity == identity ? slot.counter : nil }
      if !receiptOnly, let make = slot.profile.tokenizer, counter == nil, let files {
        let f = try files.isolate(files.catalog.bundle.tokenizer, nil)
        counter = try make(f.read(0, f.size))
      }
      changed.withLock {
        slot.counter = counter
        slot.inventory = response
        slot.cacheError = nil
        slot.privateIdentity = privateIdentity
        slot.identity = identity
        slot.kind = files?.kind ?? .mappedOriginal
        if slot.stale {
          changed.broadcast()
        }
      }
      return files
    } catch {
      if token.requested { return nil }
      let e = storeError(error)
      changed.withLock {
        let miss = receiptOnly && e.code == .unavailable
        if miss && slot.identity == nil { return }
        if miss {
          slot.inventory = slot.initial
        }
        slot.cacheError = miss ? nil : e
        slot.privateIdentity = nil
        slot.identity = nil
        if slot.stale {
          changed.broadcast()
        }
      }
      return nil
    }
  }
  private func summary(_ slot: Slot) -> ModelSummary? {
    guard var m = slot.inventory.reply.model else { return nil }
    let resident = slot.stale ? .available : slot.state
    if slot.cacheError != nil {
      m.state = .error
      m.installed_precisions = []
      m.cache_bytes = 0
    } else if let i = m.installed_precisions?.firstIndex(where: { $0.precision == .bf16 }) {
      m.state = resident
      m.installed_precisions?[i].state = resident
      m.referenced = needed(slot)
    }
    return m
  }
  func capabilities() -> Capabilities {
    for slot in ordered { refresh(slot, receiptOnly: true) }
    return changed.withLock {
      var caps = config.caps
      caps.models = ordered.map { slot in
        var c = slot.profile.discovery
        guard let m = summary(slot) else { return c }
        c.state = m.state
        c.license = m.license
        c.store_bytes = m.store_bytes
        c.original_bytes = m.original_bytes
        c.partial_bytes = m.partial_bytes
        c.cache_bytes = m.cache_bytes
        c.installed_precisions = m.installed_precisions
        let bf16 = m.installed_precisions?.firstIndex { $0.precision == .bf16 }
        // Without a verified source, plan for a fresh download in the local cache.
        let source = bf16 == nil ? .mappedOriginal : slot.backing
        let max =
          stride(
            from: min(c.width.max, c.height.max), through: c.width.min, by: -c.width.multiple_of
          ).first {
            $0 * $0 <= (c.max_image_area ?? Int.max)
              && (try? slot.plan($0, $0, config.budget, source, slot.profile.worstPromptBytes)) != nil
          } ?? 0
        c.admissible_max_square = max
        if let bf16 { c.installed_precisions?[bf16].admissible_max_square = max }
        return c
      }
      return caps
    }
  }
  func shutdown() {
    changed.withLock {
      stopping.cancel()
      stop = true
      if phase == .ready { phase = .draining }
      changed.broadcast()
    }
  }
  var failed: Bool { changed.withLock { fatal } }
  var stopped: Bool { changed.withLock { phase == .stopping } }
  private func status() -> IpcResponse {
    var status = DaemonStatus(phase, config.caps.engine, queue.count, active)
    status.maintenance_locked = maintenanceLocked
    status.measurement_lease = lifecycle?.measurement
    return .init(status)
  }
  private func emit(_ r: Record, _ event: Event, offset: Int = 0) {
    guard let watchers = streams[r.id]?.keys else { return }
    let message = JobEvent(r.id, r.sequence + offset, nowMS(), event)
    for token in watchers {
      if streams[r.id]?[token]?.count == 16 {
        streams[r.id]?[token] = nil
      } else {
        streams[r.id]?[token]?.append(message)
      }
    }
    changed.broadcast()
  }
  private func transition(_ r: inout Record, _ to: JobState) throws {
    let old = r.snapshot.state
    r.sequence += 1
    r.snapshot.state = to
    try history.save(r, dispatch: to == .running)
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
      try autoreleasepool { try send(IpcResponse(message, events: events)) }
    }
    if let outcome = r.snapshot.outcome {
      return try deliver(JobEvent(r.id, r.sequence, nowMS(), r.snapshot.result(outcome)))
    }
    if events && r.snapshot.state == .queued { try deliver(JobEvent(r.id, 0, nowMS(), .queued)) }
    while !fatal && streams[r.id]?[token] != nil && !closed() {
      if let next = streams[r.id]?[token]?.first {
        streams[r.id]?[token]?.removeFirst()
        if events || next.event.type == .result { try deliver(next) }
        if next.event.type == .result { return }
      } else {
        autoreleasepool { _ = changed.wait(until: Date(timeIntervalSinceNow: 0.25)) }
      }
    }
  }
  private func awaitPressure(running: Bool = false, check: () throws -> Void = {}) throws {
    let end = uptime() + 2
    guard var reason = config.pressure() else { return }
    if !running {
      reclaim = true
      changed.broadcast()
    }
    repeat {
      let next = min(end, uptime() + 0.1)
      while uptime() < next {
        try check()
        _ = changed.wait(until: Date(timeIntervalSinceNow: next - uptime()))
      }
      guard let current = config.pressure() else { return }
      reason = current
    } while uptime() < end
    throw StructuredError(.resource_refused, reason)
  }
  func execute(
    _ c: Command, closed: () -> Bool = { false }, hold: (Double?) throws -> Void = { _ in },
    send: (IpcResponse) throws -> Void
  )
    throws
  {
    if [.model_list, .model_inspect].contains(c.op)
      || (c.op == .generate && changed.withLock({ phase == .ready }))
    {
      for slot in ordered
      where c.op == .model_list || slot.profile.discovery.model == (c.model ?? c.request?.model) {
        refresh(slot)
        if stopping.requested && c.op != .generate {
          throw failure(.cancelled, "model operation cancelled")
        }
      }
    }
    changed.lock()
    defer { changed.unlock() }
    expireLease()
    var response: IpcResponse
    switch c.op {
    case .status, .maintenance_status, .maintenance_health: response = status()
    case .maintenance_drain, .maintenance_resume:
      guard lifecycle == nil, !stop else {
        throw failure(
          .unavailable, "maintenance deferred while a lifecycle lease or shutdown is in progress")
      }
      phase = c.op == .maintenance_drain ? .draining : .ready
      response = status()
    case .maintenance_lock, .measurement_lock:
      guard lifecycle == nil, !stop else {
        throw failure(.unavailable, "a lifecycle lease or shutdown is in progress")
      }
      let owner = UUID()
      if c.op == .measurement_lock {
        guard phase == .ready else { throw failure(.unavailable, "daemon is draining") }
        guard let holder = c.holder, let ttl = c.ttl_seconds, (1...3600).contains(ttl) else {
          throw failure(.invalid_input, "invalid measurement lease")
        }
        let file = try Endpoint(config.env).measurementGuard()
        lifecycle = Lifecycle(
          owner: owner, measurement: MeasurementLease(holder, nowMS(), ttl),
          expiry: uptime() + Double(ttl), guardFile: file)
      } else {
        guard active == nil, queue.isEmpty else {
          throw failure(.unavailable, "activation deferred while jobs are active or queued")
        }
        lifecycle = Lifecycle(owner: owner)
      }
      let deadline = lifecycle?.expiry
      response = status()
      changed.unlock()
      defer {
        changed.lock()
        if lifecycle?.owner == owner { lifecycle = nil }
      }
      try send(response)
      return try hold(deadline)
    case .hardware: response = try .hardware()
    case .stop:
      guard lifecycle == nil else {
        throw failure(.unavailable, "stop deferred while a lifecycle lease is held")
      }
      stopping.cancel()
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
      let start =
        c.page?.cursor.flatMap { cursor in
          ordered.firstIndex { $0.profile.cursor == cursor }.map { $0 + 1 }
        } ?? 0
      guard let page = c.page, (1...100).contains(page.limit), page.cursor == nil || start > 0
      else {
        throw StructuredError(
          .invalid_input,
          "model list requires a limit from 1 to 100 and a cursor issued by the daemon")
      }
      let slice = ordered.dropFirst(start).prefix(page.limit)
      response = IpcResponse(
        models: slice.compactMap(summary),
        cursor: start + slice.count < ordered.count ? slice.last?.profile.cursor : nil)
    case .model_inspect:
      guard let slot = registry[c.model ?? ""], c.revision == slot.profile.discovery.revision else {
        throw StructuredError(
          .unsupported_capability,
          "model and revision are not a pinned bundle; see resut capabilities")
      }
      if let error = slot.cacheError { throw error }
      response = slot.inventory
      response.reply.model = summary(slot)
    case .generate:
      guard phase == .ready, !maintenanceLocked else {
        throw failure(
          .unavailable, "generation deferred while draining or under an idle maintenance lease")
      }
      guard let req = c.request, let delivery = c.delivery else {
        throw Failure("missing generation request")
      }
      guard let slot = registry[req.model] else {
        throw StructuredError(
          .unsupported_capability,
          "model and revision are not a pinned bundle; see resut capabilities", field: "/model")
      }
      let settings = try slot.profile.validate(req)
      try slot.requireSource()
      var allowance = 0
      if slot.profile.tokenizer != nil {
        guard let counter = slot.counter else { throw Failure("missing verified tokenizer") }
        changed.unlock()
        let counted = Result { try counter(req.prompt) }
        changed.lock()
        allowance = try counted.get()
      }
      _ = try placement(slot, req, allowance, protectQueue: false).plan
      try awaitPressure()
      guard phase == .ready, !maintenanceLocked else {
        throw failure(
          .unavailable, "generation deferred while draining or under an idle maintenance lease")
      }
      let plan = try placement(slot, req, allowance, protectQueue: false).plan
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
      queue.append(Waiting(id: id, model: req.model, accepted: uptime(), allowance: allowance))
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
          queue.first { $0.id == r.id }?.cancellation.cancel()
          queue.removeAll { $0.id == r.id }
        } else if r.snapshot.state == .running {
          try transition(&r, .cancelling)
          runningToken?.cancel()
        }
      }
      response = IpcResponse(r.snapshot)
    case .artifact_export, .artifact_inspect:
      let id = c.artifact_id ?? ""
      do {
        let (a, f) = try history.artifact(id)
        changed.unlock()
        defer { changed.lock() }
        if let path = c.directory { return try send(exportPNG(a, f, path)) }
        _ = try verifiedPNG(a, f)
        var r = IpcResponse(.artifact)
        r.reply.artifact = a
        return try send(r)
      } catch var error as StructuredError {
        if c.directory != nil && error.context.resource == nil { error.context.resource = id }
        throw error
      }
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
    expireLease()
    while let first = queue.first,
      uptime() - first.accepted >= Double(config.caps.limits.queue_timeout_ms) / 1000
    {
      var r = try history.get(first.id)
      try fail(&r, .deadline_exceeded, "job expired in the queue")
      queue.removeFirst().cancellation.cancel()
    }
  }
  private func checkpoint(_ id: String, _ deadline: Double, _ event: Event?, _ plan: inout Plan)
    throws
  {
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
      if reclaim || config.pressure() != nil {
        plan.reclaimed(reclaimIdle())
        try awaitPressure(running: true) {
          try check(history.get(id))
          plan.reclaimed(reclaimIdle())
        }
        r = try history.get(id)
        try check(r)
      }
      if let event {
        r.sequence += 1
        try history.save(r)
        emit(r, event)
      }
    }
  }
  private func needed(_ slot: Slot) -> Bool {
    let id = slot.profile.discovery.model
    return (active != nil && loaded == id) || queue.contains { $0.model == id }
  }
  private func placement(
    _ slot: Slot, _ req: GenerationRequest, _ allowance: Int, protectQueue: Bool,
    buffered: Bool = false
  ) throws -> (
    plan: Plan, victims: [Slot]
  ) {
    try slot.requireSource()
    let others = ordered.filter { $0 !== slot && $0.residentBytes > 0 }
    let other = others.reduce(0) { $0 + $1.residentBytes }
    let solo = try slot.plan(
      req.width, req.height, config.budget, buffered ? .bufferedOriginal : slot.backing, allowance,
      warm: protectQueue && slot.adapter != nil && !slot.stale && !buffered, other: other)
    let protected = protectQueue ? others.filter(needed).reduce(0) { $0 + $1.residentBytes } : 0
    let decision = try solo.placement(
      other: other, protected: protected, limit: config.admissionLimit, current: slot.residentBytes)
    let victims = decision.retained == other ? [] : others.filter { !needed($0) }
    return (decision, victims)
  }

  // Only the worker releases adapters. Reserve the victims under the condition,
  // then let handlers proceed while destructors run.
  @discardableResult private func reclaimIdle() -> Int {
    reclaim = false
    var bytes = 0
    // Each destructor releases the condition. Check the next slot against
    // any jobs that arrived in the meantime.
    for slot in ordered where slot.state == .resident && !needed(slot) {
      bytes += slot.residentBytes
      unload([slot])
    }
    return bytes
  }
  private func unload(_ victims: [Slot]) {
    guard !victims.isEmpty else { return }
    for s in victims { s.state = .unloading }
    changed.unlock()
    // Drain teardown before reporting free memory or starting another load.
    autoreleasepool {
      for s in victims { s.adapter = nil }
    }
    changed.lock()
    for s in victims {
      s.loadedFiles = nil
      s.residentBytes = 0
      s.state = .available
    }
  }
  func worker() {
    #if Telemetry
      var loads = 0
      var nextSample = 0
    #endif
    changed.lock()
    defer {
      stop = true
      phase = .draining
      unload(ordered.filter { $0.adapter != nil })
      phase = .stopping
      changed.broadcast()
      changed.unlock()
    }
    do {
      func advance() throws {
        try expireLocked()
        if queue.isEmpty {
          if stop { return }
          unload(ordered.filter { $0.stale })
          if reclaim || config.pressure() != nil { reclaimIdle() }
          _ = changed.wait(until: Date(timeIntervalSinceNow: 0.1))
          return
        }
        let next = queue[0]
        guard let slot = registry[next.model] else { throw Failure("unknown queued model") }
        changed.unlock()
        #if Telemetry
          let verifyStart = uptime()
          var unloadSeconds = 0.0
        #endif
        let files = refresh(slot, dispatch: next.cancellation)
        #if Telemetry
          let verificationSeconds = uptime() - verifyStart
        #endif
        changed.lock()
        try expireLocked()
        guard queue.first?.id == next.id else { return }
        if files?.identity != slot.identity { return }
        let id = next.id
        var record = try history.get(id)
        while reclaim || ordered.contains(where: { $0.stale }) {
          unload(ordered.filter { $0.stale })
          if reclaim { reclaimIdle() }
          try expireLocked()
          guard queue.first?.id == id, files?.identity == slot.identity else { return }
        }
        do {
          let req = record.snapshot.request
          let selection = try placement(slot, req, next.allowance, protectQueue: true)
          if !selection.victims.isEmpty {
            #if Telemetry
              let start = uptime()
            #endif
            unload(selection.victims)
            #if Telemetry
              unloadSeconds = uptime() - start
            #endif
            try expireLocked()
            guard queue.first?.id == id, files?.identity == slot.identity else { return }
          }
          record.plan = selection.plan
        } catch {
          guard queue.first?.id == id else { throw error }
          queue.removeFirst()
          let e = storeError(error)
          try fail(
            &record, e.code == .resource_refused ? .resource_refused : .integrity_failed, e.message)
          return
        }
        guard var settings = record.snapshot.effective_settings else {
          throw Failure("missing settings")
        }
        queue.removeFirst()
        active = id
        runningToken = next.cancellation
        loaded = next.model
        if slot.adapter == nil { slot.loadedFiles = files }
        slot.residentBytes = record.plan.resident_bytes - record.plan.retained
        try transition(&record, .running)
        var dispatched = record.plan
        #if Telemetry
          let trace = config.sampling.sample(&nextSample, next.accepted)
          if unloadSeconds > 0 { trace?.duration("model_unload", unloadSeconds) }
        #else
          let trace: Trace? = nil
        #endif
        let deadline = uptime() + Double(config.caps.limits.job_timeout_ms) / 1000
        let cold = slot.adapter == nil
        if cold { slot.state = .loading }
        changed.unlock()
        if let source = slot.loadedFiles, source.kind == .mappedOriginal {
          let request = record.snapshot.request
          source.willBuffer = { [self] in
            try changed.withLock {
              let fallback = try placement(
                slot, request, next.allowance, protectQueue: true, buffered: true)
              guard fallback.victims.isEmpty else {
                throw failure(.resource_refused, "buffered weights exceed the memory budget", "unified_memory")
              }
              var plan = fallback.plan
              plan.other = dispatched.other
              var current = try history.get(id)
              current.plan = plan
              try history.save(current, dispatch: true)
              dispatched = plan
              slot.residentBytes = plan.resident_bytes - plan.retained
              source.kind = .bufferedOriginal
            }
          }
        }
        let result = Cancellation.$loading.withValue(next.cancellation) {
          autoreleasepool {
            Result<GeneratedImage, Error> {
              var pending = cold
              #if Telemetry
                let start = uptime()
              #endif
              func check(_ event: Event? = nil) throws {
                try checkpoint(id, deadline, event, &dispatched)
                if pending, let adapter = slot.adapter, !adapter.loading {
                  pending = false
                  changed.withLock { slot.state = .resident }
                  #if Telemetry
                    loads += 1
                    trace?.duration("model_load", verificationSeconds + uptime() - start)
                  #endif
                }
              }
              for other in ordered where other !== slot && other.adapter != nil {
                autoreleasepool { other.adapter?.releaseIdleResources() }
              }
              if slot.adapter == nil {
                try check(Event("model_load"))
                guard let files else { throw Failure("missing model files") }
                let loaded = try slot.profile.make(files)
                try loaded.load { try check() }
                slot.adapter = loaded
              }
              try check(Event("text_encoder"))
              guard let adapter = slot.adapter else { throw Failure("model not loaded") }
              let planned = settings.optimizations
              try adapter.resolve(&settings)
              if planned != settings.optimizations {
                try changed.withLock { try history.resolve(id, settings) }
                try check()
              }
              #if Telemetry
                trace?.precision(settings)
              #endif
              let image = try adapter.generate(
                record.snapshot.request.prompt, settings, trace: trace, checkpoint: check)
              try check()
              return image
            }
          }
        }
        slot.loadedFiles?.willBuffer = nil
        changed.lock()
        record = try history.get(id)
        record.snapshot.effective_settings = settings
        let adjusted = record.plan.resident_bytes != dispatched.resident_bytes
        record.plan = dispatched
        if adjusted { try history.save(record, dispatch: true) }
        if record.snapshot.state == .cancelling {
          try fail(&record, .cancelled, "job was cancelled")
        } else {
          switch result {
          case .success(let image):
            let outcome: JobOutcome
            do {
              let output = try history.publish(image.png, record.snapshot.request)
              var success = JobOutcome(output, settings)
              success.warnings = image.warnings
              #if Telemetry
                success.measurements = trace?.finish(record.plan, cold, loads)
              #endif
              outcome = success
            } catch {
              let e = error as? StructuredError
              var problem = StructuredError(
                .resource_refused,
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
        runningToken = nil
        if record.snapshot.state != .succeeded {
          unload([slot])
        } else if let idle = slot.profile.idleWeights {
          // Qwen has released both large components. Keep the job's full plan in history.
          slot.residentBytes = idle
        }
        changed.broadcast()
      }
      while !stop || !queue.isEmpty { try autoreleasepool(invoking: advance) }
    } catch {
      fatal = true
      FileHandle.standardError.write(Data(("job worker: " + String(describing: error) + "\n").utf8))
    }
  }
}
