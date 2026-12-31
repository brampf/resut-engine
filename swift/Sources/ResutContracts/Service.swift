import Foundation

extension MeasurementLease {
  package init(_ holder: String, _ now: Int, _ ttl: Int) {
    self.init(holder: holder, acquired_unix_ms: now, expires_unix_ms: now + ttl * 1000)
  }
}
extension ClientHello {
  package static let current = Self(discovery_revision: 1, ipc: .init(min: 1, max: 1))
}
extension ServerHello {
  package init(_ hello: ClientHello, _ caps: Capabilities) {
    if let version = hello.ipc.select(caps.interfaces.ipc) {
      self.init(status: .compatible, capabilities: caps, selected_ipc: version)
    } else {
      var e = StructuredError(
        .incompatible_version, "IPC revision 1 is required; run a matching resut client")
      e.context.supported_revisions = caps.interfaces.ipc
      self.init(status: .incompatible, capabilities: caps, error: e)
    }
  }
}
extension IpcRequest {
  package init(_ command: Command) { self.init(ipc_revision: 1, command: command) }
}
extension IpcResponse {
  package init(_ kind: Reply.Tag) { self.init(ipc_revision: 1, reply: .init(kind: kind)) }
  package init(_ error: StructuredError) {
    self.init(.error)
    reply.error = error
  }
  package init(_ status: DaemonStatus) {
    self.init(.daemon)
    reply.status = status
  }
  package init(_ job: JobSnapshot) {
    self.init(.job)
    reply.job = job
  }
  package init(_ event: JobEvent, events: Bool) {
    self.init(events ? .event : .result)
    if events { reply.event = event } else { reply.result = event.event.result }
  }
  package init(_ submission: JobSubmission) {
    self.init(.accepted)
    reply.submission = submission
  }
}
extension DaemonStatus {
  package init(_ state: DaemonState, _ engine: BuildIdentity, _ waiting: Int, _ active: String?) {
    self.init(
      state: state, engine: engine, waiting_jobs: waiting, maintenance_locked: false,
      active_job: active)
  }
}
extension JobSubmission {
  package init(_ id: String, _ time: Int) { self.init(job_id: id, accepted_at_unix_ms: time) }
}
extension JobSnapshot {
  package init(
    _ engine: BuildIdentity, _ id: String, _ request: GenerationRequest,
    _ settings: EffectiveSettings
  ) {
    self.init(
      engine: engine, job_id: id, state: .queued, request: request, effective_settings: settings)
  }
  package var summary: JobSummary {
    .init(job_id: job_id, state: state, model: request.model, model_revision: request.revision)
  }
  package func result(_ outcome: JobOutcome) -> Event {
    .init(
      type: .result,
      result: .init(result_revision: 1, engine: engine, job_id: job_id, outcome: outcome))
  }
}
extension JobOutcome {
  package init(_ error: StructuredError) {
    self.init(
      state: error.code == .cancelled
        ? .cancelled : error.code == .interrupted ? .interrupted : .failed, error: error)
  }
  package init(_ output: Artifact, _ settings: EffectiveSettings) {
    self.init(state: .succeeded, outputs: [output], effective_settings: settings, warnings: [])
  }
}
extension JobEvent {
  package init(_ id: String, _ seq: Int, _ time: Int, _ event: Event) {
    self.init(event_revision: 1, job_id: id, sequence: seq, timestamp_unix_ms: time, event: event)
  }
}
extension Event {
  package static let queued = Event(type: .queued)
  package init(_ from: JobState, _ to: JobState) {
    self.init(type: .transition, transition: .init(from: from, to: to))
  }
  package init(_ stage: String, _ completed: Int? = nil, _ total: Int? = nil) {
    self.init(
      type: .progress, stage: stage,
      progress: .init(
        kind: completed == nil ? .indeterminate : .steps, completed: completed, total: total))
  }
}
extension Artifact {
  package init(_ hash: String, _ count: Int, _ request: GenerationRequest) {
    self.init(
      id: hash, media_type: "image/png", size_bytes: count, sha256: hash,
      image: .init(width: request.width, height: request.height))
  }
}
extension EffectiveSettings {
  package static let accelerated = "accelerated_fp32_products"
  package static let splitProducts = "split_bf16_products"
  package static let accelerationLimit = 2_088_960
  package static func fluxProducts(_ pixels: Int) -> String {
    pixels > accelerationLimit ? splitProducts : accelerated
  }
  package static func klein(_ r: GenerationRequest) throws -> Self {
    try reference(r, .klein)
  }
  package static func reference(_ r: GenerationRequest, _ b: BundleSpec) throws -> Self {
    let p = r.parameters
    guard r.model == b.model, r.revision == b.pin else {
      throw StructuredError(
        .unsupported_capability,
        "model and revision are not a pinned bundle; see resut capabilities", field: "/model")
    }
    if let precision = p.precision, precision != .bf16 {
      throw StructuredError(
        .unsupported_capability,
        r.model + " does not support precision " + precision.rawValue.uppercased(),
        field: "/parameters/precision")
    }
    if (b.qwen || b.flux3) && p.guidance != nil {
      throw StructuredError(
        .unsupported_capability, "This model has no guidance input. Omit guidance.",
        field: "/parameters/guidance")
    }
    guard b.qwen || b.flux3 || r.prompt.unicodeScalars.count <= 16384 else {
      throw StructuredError(
        .invalid_input, "Prompt exceeds the maximum of 16384 Unicode scalar values",
        field: "/prompt")
    }
    for (field, ok) in [
      ("/profile", r.profile == .reference),
      ("/parameters/scheduler", (p.scheduler ?? b.scheduler) == b.scheduler),
      ("/parameters/guidance", (p.guidance ?? Double(b.guidance)) == Double(b.guidance)),
      ("/parameters/optimizations", p.optimizations?.isEmpty != false),
      ("/output_directory", r.output_directory == nil),
    ] where !ok {
      throw StructuredError(
        .unsupported_capability,
        "requested setting is unavailable in the configured model profile; see resut capabilities",
        field: field)
    }
    for (field, n) in [("/width", r.width), ("/height", r.height)]
    where !(256...2560).contains(n) || n % b.capability.width.multiple_of != 0 {
      throw StructuredError(
        .invalid_input,
        "dimension must be 256 to 2560 and divisible by \(b.capability.width.multiple_of)",
        field: field)
    }
    guard r.width * r.height <= 4_194_304 else {
      throw StructuredError(
        .invalid_input, "width times height must not exceed 4194304 pixels", field: "/height")
    }
    let steps = p.steps ?? b.steps
    guard (b.minSteps...b.maxSteps).contains(steps) else {
      throw StructuredError(
        .invalid_input, "step count must be \(b.minSteps) to \(b.maxSteps)",
        field: "/parameters/steps")
    }
    let precision = ["text_encoder", "denoiser", "scheduler", "vae", "pixels"].map {
      ComponentPrecision(
        component: $0, weights: b.fp32Weights.contains($0) ? .f32 : .bf16,
        arithmetic: b.fp32Arithmetic.contains($0)
          ? .f32 : .bf16, accumulator: .f32)
    }
    return Self(
      model: r.model, revision: r.revision, width: r.width, height: r.height, seed: r.seed,
      profile: r.profile, steps: steps, guidance: Double(b.guidance), scheduler: b.scheduler,
      hardware_path: "apple_metal_mpsgraph", precision: precision,
      optimizations: b.flux3 ? [fluxProducts(r.width * r.height): true] : [:])
  }
}

extension Measurement {
  package init(
    _ metric: String, _ source: String, _ unit: Unit, _ value: Double?, stage: String? = nil,
    aggregation: MeasurementMethod.Tag = .instant, clock: Clock = .none, reason: String? = nil
  ) {
    self.init(
      metric: metric, unit: unit, source: source,
      observation: .init(
        availability: value == nil ? .unavailable : reason == nil ? .measured : .estimated,
        value: value,
        method: value == nil ? nil : .init(aggregation: aggregation, clock: clock), reason: reason),
      stage: stage)
  }
}
