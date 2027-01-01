// Revision 1 wire fields and revision 2 evidence. The wire codec checks
// scalar bounds, transitions and the exact fields for each discriminator.

package struct Artifact: Codable, Sendable {
  package var id, media_type: String
  package var size_bytes: Int
  package var sha256: String
  package var image: ImageSize?
}

package struct BuildIdentity: Contract {
  package static let schema = "v1/build-identity"
  package var engine_version, git_commit: String
  package var dirty: Bool
  package var target, toolchain, cargo_lock_sha256, profile: String
  package var variant: BuildVariant
  package var features: [Feature]
  package var compiler_flags: [String]
  package var binary_sha256: String
}
package enum BuildVariant: String, Codable, Sendable {
  case minimal, standard, observable, research
}

package struct BundleArtifact: Codable, Sendable {
  package var artifact: Artifact
  package var path: String
}

package struct Capabilities: Contract {
  package static let schema = "v1/capabilities"
  package var discovery_revision: Int
  package var engine: BuildIdentity
  package var interfaces: InterfaceSupport
  package var models: [ModelCapability]
  package var limits: ProtocolLimits
}

package struct ClientHello: Contract {
  package static let schema = "v1/client-hello"
  package var discovery_revision: Int
  package var ipc: RevisionRange
}
package enum Clock: String, Codable, Sendable {
  case `none`, host_monotonic, device
}

package struct Command: Codable, Sendable {
  package enum Tag: String, Codable, Sendable {
    case status, stop, hardware, generate, job_list, job_status, job_wait, job_cancel, model_list,
      model_inspect, model_import, model_download, model_convert, model_load, model_unload,
      model_remove, artifact_inspect, artifact_export, maintenance_status, maintenance_drain,
      maintenance_resume, maintenance_lock, maintenance_health, measurement_lock, metrics,
      trace_list, trace_export
  }
  package var op: Tag
  package var request: GenerationRequest?
  package var delivery: Delivery?
  package var page: Page?
  package var job_id: String?
  package var events: Bool?
  package var model, revision, directory, artifact_id, holder: String?
  package var ttl_seconds: Int?
  package var trace_id: String?
}

package struct ComponentPrecision: Codable, Sendable {
  package var component: String
  package var weights, arithmetic, accumulator: DType
}
package enum ComponentRole: String, Codable, Sendable {
  case transformer, text_encoder, tokenizer, vae, scheduler, pipeline_config, license
}

package struct Conversion: Codable, Sendable {
  package var format: String
  package var revision: Int
  package var files: [ModelFile]
  package var quantization: Quantization
}
package enum DType: String, Codable, Sendable {
  case bf16, f16, f32, f64, i8, i16, i32, i64, u4, u8, u16, u32, u64, bool
}
package enum DaemonState: String, Codable, Sendable {
  case stopped, starting, ready, draining, stopping
}

package struct DaemonStatus: Contract {
  package static let schema = "v1/daemon-status"
  package var state: DaemonState
  package var engine: BuildIdentity
  package var waiting_jobs: Int
  package var maintenance_locked: Bool
  package var active_job: String?
  package var measurement_lease: MeasurementLease?
}

package struct DaemonTransition: Contract {
  package static let schema = "v1/daemon-transition"
  package var from, to: DaemonState
}
package enum Delivery: String, Codable, Sendable {
  case detach, wait, events
}

package struct DimensionLimit: Codable, Sendable {
  package var min, max, multiple_of: Int
}

package struct DownloadPlan: Contract {
  package static let schema = "v1/model-download-plan"
  package var supported: Bool
  package var model, revision: String
  package var revision_defaulted: Bool
  package var license: String
  package var precisions: [DType]
  package var files: [PlannedFile]
  package var transfer_bytes, cache_bytes, staged_bytes, original_bytes_needed: UInt64
  package var conversion_bytes_needed, free_bytes, required_free_bytes: UInt64
}

package struct DownloadResult: Contract {
  package static let schema = "v1/model-download-result"
  package var download: DownloadPlan
  package var response: IpcResponse
}

package struct EffectiveSettings: Codable, Sendable {
  package var model, revision: String
  package var width, height: Int
  package var seed: String
  package var profile: Profile
  package var steps: Int
  package var guidance: Double
  package var scheduler, hardware_path: String
  package var precision: [ComponentPrecision]
  package var optimizations: [String: Bool]
}

package struct Environment: Codable, Sendable {
  package var os, os_version, architecture, hardware: String
  package var memory_bytes: Int
}
package enum ErrorCode: String, Codable, Sendable {
  case invalid_input, unsafe_path, unsupported_field, unsupported_capability, incompatible_version,
    unavailable, not_found, permission_denied, execution_failed, integrity_failed,
    deadline_exceeded, cancelled, interrupted, queue_full, resource_refused, size_limit_exceeded
}

package struct ErrorContext: Codable, Sendable {
  package var field, job_id: String?
  package var limit: Int?
  package var model, resource: String?
  package var retry_after_ms: Int?
  package var supported_models: [PinnedModel]?
  package var supported_revisions: [Int]?
}

package struct Event: Codable, Sendable {
  package enum Tag: String, Codable, Sendable {
    case queued, transition, progress, result
  }
  package var type: Tag
  package var transition: JobTransition?
  package var stage: String?
  package var progress: Progress?
  package var result: GenerationResult?
}

package struct EvidenceBundle: Contract {
  package static let schema = "v1/evidence-bundle"
  package var bundle_revision: Int
  package var run_id, trial_id, job_id, suite, suite_revision, model, model_revision: String
  package var engine: BuildIdentity
  package var environment: Environment
  package var measurements: [Measurement]
  package var outputs: [BundleArtifact]
}

package struct EvidenceBundleV2: Contract {
  package static let schema = "v2/evidence-bundle"
  package var bundle_revision: Int
  package var run_id, trial_id, suite, suite_revision, model, model_revision: String
  package var producer: ProducerIdentity
  package var environment: Environment
  package var measurements: [Measurement]
  package var outputs: [BundleArtifact]
}
package enum Feature: String, Codable, Sendable {
  case telemetry, profiling, diagnostics, mcp
}

package struct GenerationParameters: Codable, Sendable {
  package var guidance: Double?
  package var optimizations: [String: Bool]?
  package var precision: DType?
  package var scheduler: String?
  package var steps: Int?
}

package struct GenerationRequest: Contract {
  package static let schema = "v1/generation-request"
  package var request_revision: Int
  package var task: Task
  package var model, revision, prompt: String
  package var width, height: Int
  package var seed: String
  package var profile: Profile
  package var parameters: GenerationParameters
  package var output_directory: String?
}

package struct GenerationResult: Contract {
  package static let schema = "v1/generation-result"
  package var result_revision: Int
  package var engine: BuildIdentity
  package var job_id: String
  package var outcome: JobOutcome
}

package struct ImageSize: Codable, Sendable {
  package var width, height: Int
}

package struct InstalledPrecision: Codable, Sendable {
  package var precision: DType
  package var profile: Profile
  package var state: ModelState
  package var store_bytes: Int
  package var admissible_max_square: Int?
  package var source: ModelSource?
}

package struct InterfaceSupport: Codable, Sendable {
  package var cli, ipc, evidence_bundle, mcp_tools: [Int]
}

package struct IpcRequest: Contract {
  package static let schema = "v1/ipc-request"
  package var ipc_revision: Int
  package var command: Command
}

package struct IpcResponse: Contract {
  package static let schema = "v1/ipc-response"
  package var ipc_revision: Int
  package var reply: Reply
}

package struct JobEvent: Contract {
  package static let schema = "v1/job-event"
  package var event_revision: Int
  package var job_id: String
  package var sequence, timestamp_unix_ms: Int
  package var event: Event
}

package struct JobOutcome: Codable, Sendable {
  package enum Tag: String, Codable, Sendable {
    case succeeded, failed, cancelled, interrupted
  }
  package var state: Tag
  package var outputs: [Artifact]?
  package var effective_settings: EffectiveSettings?
  package var warnings: [String]?
  package var measurements: [Measurement]?
  package var error: StructuredError?
}

package struct JobSnapshot: Contract {
  package static let schema = "v1/job-snapshot"
  package var engine: BuildIdentity
  package var job_id: String
  package var state: JobState
  package var request: GenerationRequest
  package var effective_settings: EffectiveSettings?
  package var outcome: JobOutcome?
}
package enum JobState: String, Codable, Sendable {
  case queued, running, cancelling, succeeded, failed, cancelled, interrupted
}

package struct JobSubmission: Contract {
  package static let schema = "v1/job-submission"
  package var job_id: String
  package var accepted_at_unix_ms: Int
}

package struct JobSummary: Codable, Sendable {
  package var job_id: String
  package var state: JobState
  package var model, model_revision: String
}

package struct JobTransition: Contract {
  package static let schema = "v1/job-transition"
  package var from, to: JobState
}

package struct Measurement: Codable, Sendable {
  package var metric: String
  package var unit: Unit
  package var source: String
  package var observation: Observation
  package var stage: String?
}

package struct MeasurementLease: Codable, Sendable {
  package var holder: String
  package var acquired_unix_ms, expires_unix_ms: Int
}

package struct MeasurementMethod: Codable, Sendable {
  package enum Tag: String, Codable, Sendable {
    case instant, duration, sum, mean, sampled_peak, high_water
  }
  package var aggregation: Tag
  package var clock: Clock
  package var sample_count, target_interval_ns: Int?
}

package struct ModelCapability: Codable, Sendable {
  package var model, revision: String
  package var state: ModelState
  package var tasks: [Task]
  package var profiles: [Profile]
  package var precision: [DType]
  package var schedulers, optimizations: [String]
  package var width, height: DimensionLimit
  package var steps: PositiveRange
  package var admissible_max_square, cache_bytes: Int?
  package var guidance: NumberRange?
  package var installed_precisions: [InstalledPrecision]?
  package var license: String?
  package var max_image_area, max_prompt_tokens, original_bytes, partial_bytes, store_bytes: Int?
}

package struct ModelEvent: Codable, Sendable {
  package enum Tag: String, Codable, Sendable {
    case progress, result
  }
  package var type: Tag
  package var phase: ModelOperationPhase?
  package var file: String?
  package var completed_bytes, total_bytes: UInt64?
  package var result: ModelOperationResult?
}

package struct ModelFile: Codable, Sendable {
  package var path: String
  package var role: ComponentRole
  package var size_bytes: Int
  package var sha256: String
  package var tensors: [Tensor]?
}

package struct ModelManifest: Contract {
  package static let schema = "v1/model-manifest"
  package var manifest_revision: Int
  package var model, upstream_repository, revision, license, pipeline: String
  package var pipeline_revision: Int
  package var files: [ModelFile]
  package var conversion: Conversion?
}

package struct ModelOperationEvent: Contract {
  package static let schema = "v1/model-operation-event"
  package var event_revision: Int
  package var event: ModelEvent
}
package enum ModelOperationPhase: String, Codable, Sendable {
  case download, `import`, convert, rehash
}

package struct ModelOperationResult: Codable, Sendable {
  package enum Tag: String, Codable, Sendable {
    case succeeded, failed
  }
  package var status: Tag
  package var output: ModelOutput?
  package var error: StructuredError?
}
package enum ModelSource: String, Codable, Sendable {
  case engine_store, hugging_face_cache
}
package enum ModelState: String, Codable, Sendable {
  case absent, available, loading, resident, unloading, error
}

package struct ModelSummary: Codable, Sendable {
  package var model, revision: String
  package var state: ModelState
  package var store_bytes: Int
  package var referenced: Bool
  package var cache_bytes: Int?
  package var installed_precisions: [InstalledPrecision]?
  package var license: String?
  package var original_bytes, partial_bytes: Int?
}

package struct ModelTransition: Contract {
  package static let schema = "v1/model-transition"
  package var from, to: ModelState
}

package struct NumberRange: Codable, Sendable {
  package var min, max: Double
}

package struct Observation: Codable, Sendable {
  // History writes Codable directly. Rust requires an explicit null for unavailable samples.
  package func encode(to encoder: Encoder) throws {
    var c = encoder.container(keyedBy: CodingKeys.self)
    try c.encode(availability, forKey: .availability)
    try c.encode(value, forKey: .value)
    try c.encodeIfPresent(method, forKey: .method)
    try c.encodeIfPresent(reason, forKey: .reason)
  }
  package enum Tag: String, Codable, Sendable {
    case measured, estimated, unavailable
  }
  package var availability: Tag
  package var value: Double?
  package var method: MeasurementMethod?
  package var reason: String?
}

package struct Page: Codable, Sendable {
  package var limit: Int
  package var cursor: String?
}

package struct PinnedModel: Codable, Sendable {
  package var model, revision: String
}

package struct PlannedFile: Codable, Sendable {
  package var file: String
  package var size_bytes: UInt64
  package var sha256: String
  package var transfer_bytes, cache_bytes, staged_bytes: UInt64
}

package struct PositiveRange: Codable, Sendable {
  package var min, max: Int
}

package struct ProducerIdentity: Codable, Sendable {
  package enum Tag: String, Codable, Sendable {
    case engine, external
  }
  package var kind: Tag
  package var provider: String
  package var build: BuildIdentity?
  package var job_id, version: String?
  package var digests: [String: String]?
}
package enum Profile: String, Codable, Sendable {
  case reference, optimized, experimental
}

package struct Progress: Codable, Sendable {
  package enum Tag: String, Codable, Sendable {
    case indeterminate, steps
  }
  package var kind: Tag
  package var completed, total: Int?
}

package struct ProtocolLimits: Codable, Sendable {
  package var request_bytes, response_bytes, event_bytes, waiting_jobs: Int
  package var concurrent_connections, handshake_timeout_ms, frame_timeout_ms, rpc_timeout_ms: Int
  package var startup_timeout_ms, queue_timeout_ms, job_timeout_ms, drain_timeout_ms: Int
}

package struct PromptCount: Contract {
  package static let schema = "v1/prompt-count"
  package enum Policy: String, Codable, Sendable { case ignored, refused }
  package let prompt_count_revision: Int
  package let model, revision: String
  package let tokens, max_tokens: Int
  package let over_limit: Policy

  package init(_ bundle: BundleSpec, rendered: Int, fixed: Int) {
    prompt_count_revision = 1
    model = bundle.model
    revision = bundle.pin
    tokens = max(0, rendered - fixed)
    max_tokens = (bundle.capability.max_prompt_tokens ?? 512) - fixed
    over_limit = bundle.qwen || bundle.flux3 ? .refused : .ignored
  }
}

package struct Quantization: Codable, Sendable {
  package enum Tag: String, Codable, Sendable {
    case `none`, grouped
  }
  package var mode: Tag
  package var bits: QuantizedBits?
  package var group_size: Int?
  package var algorithm: String?
  package var algorithm_revision: Int?
  package var scale_dtype: DType?
  package var zero_point, packing: String?
  package var exceptions: [String]?
  package var source_sha256: String?
}
package enum QuantizedBits: String, Codable, Sendable {
  case int4, int8
}

package struct Reply: Codable, Sendable {
  package enum Tag: String, Codable, Sendable {
    case error, accepted, job, jobs, result, event, models, model, daemon, hardware, artifact,
      artifact_export, lock, metrics, traces, export
  }
  package var kind: Tag
  package var error: StructuredError?
  package var submission: JobSubmission?
  package var job: JobSnapshot?
  package var jobs: [JobSummary]?
  package var next_cursor: String?
  package var result: GenerationResult?
  package var event: JobEvent?
  package var models: [ModelSummary]?
  package var model: ModelSummary?
  package var manifest: ModelManifest?
  package var status: DaemonStatus?
  package var environment: Environment?
  package var artifact: Artifact?
  package var path: String?
  package var measurements: [Measurement]?
  package var trace_ids: [String]?
  package var bundle: Artifact?
}

package struct RevisionRange: Codable, Sendable {
  package var min, max: Int
}

package struct ServerHello: Contract {
  package static let schema = "v1/server-hello"
  package enum Tag: String, Codable, Sendable {
    case compatible, incompatible
  }
  package var status: Tag
  package var capabilities: Capabilities
  package var selected_ipc: Int?
  package var error: StructuredError?
}

package struct StructuredError: Contract {
  package static let schema = "v1/structured-error"
  package var error_revision: Int
  package var code: ErrorCode
  package var message: String
  package var retryable: Bool
  package var context: ErrorContext
}
package enum Task: String, Codable, Sendable {
  case text_to_image
}

package struct Tensor: Codable, Sendable {
  package var name: String
  package var shape: [Int]
  package var dtype: DType
}
package enum Unit: String, Codable, Sendable {
  case nanoseconds, bytes, count, ratio
}

package enum ModelOutput: Codable, Sendable {
  case plan(DownloadPlan)
  case downloaded(DownloadResult)
  case model(IpcResponse)
  package init(from decoder: Decoder) throws {
    let c = try decoder.singleValueContainer()
    if let plan = try? c.decode(DownloadPlan.self) {
      self = .plan(plan)
    } else if let result = try? c.decode(DownloadResult.self) {
      self = .downloaded(result)
    } else {
      self = .model(try c.decode(IpcResponse.self))
    }
  }
  package func encode(to encoder: Encoder) throws {
    switch self {
    case .plan(let x): try x.encode(to: encoder)
    case .downloaded(let x): try x.encode(to: encoder)
    case .model(let x): try x.encode(to: encoder)
    }
  }
}

extension Wire {
  package static let documents: [any Contract.Type] = [
    BuildIdentity.self,
    Capabilities.self,
    ClientHello.self,
    DaemonStatus.self,
    DaemonTransition.self,
    EvidenceBundle.self,
    GenerationRequest.self,
    GenerationResult.self,
    IpcRequest.self,
    IpcResponse.self,
    JobEvent.self,
    JobSnapshot.self,
    JobSubmission.self,
    JobTransition.self,
    DownloadPlan.self,
    DownloadResult.self,
    ModelManifest.self,
    ModelOperationEvent.self,
    ModelTransition.self,
    PromptCount.self,
    ServerHello.self,
    StructuredError.self,
    EvidenceBundleV2.self,
  ]
}
