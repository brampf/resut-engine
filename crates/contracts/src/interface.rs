use serde::{Deserialize, Serialize};

use crate::{
    AbsolutePath, Artifact, Count, DType, DaemonState, FiniteNumber, GenerationRequest,
    GenerationResult, GitHash, Identifier, InterfaceRevision, JobEvent, JobSnapshot, JobSubmission,
    Measurement, Message, ModelId, ModelManifest, ModelState, PortablePath, Positive, Profile,
    Revision1, SemVer, Sha256, Task,
};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct BuildIdentity {
    pub engine_version: SemVer,
    pub git_commit: GitHash,
    pub dirty: bool,
    pub target: Identifier,
    pub toolchain: Message,
    pub cargo_lock_sha256: Sha256,
    pub profile: Identifier,
    pub variant: BuildVariant,
    pub features: Vec<Feature>,
    pub compiler_flags: Vec<Message>,
    pub binary_sha256: Sha256,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum BuildVariant {
    Minimal,
    Standard,
    Observable,
    Research,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum Feature {
    Telemetry,
    Profiling,
    Diagnostics,
    Mcp,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct StructuredError<C = ErrorCode> {
    pub error_revision: Revision1,
    pub code: C,
    pub message: Message,
    pub retryable: bool,
    pub context: ErrorContext,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ErrorCode {
    InvalidInput,
    UnsafePath,
    UnsupportedField,
    UnsupportedCapability,
    IncompatibleVersion,
    Unavailable,
    NotFound,
    PermissionDenied,
    ExecutionFailed,
    IntegrityFailed,
    DeadlineExceeded,
    Cancelled,
    Interrupted,
    QueueFull,
    ResourceRefused,
    SizeLimitExceeded,
}

impl ErrorCode {
    pub const fn exit_code(self) -> u8 {
        match self {
            Self::InvalidInput | Self::UnsafePath => 2,
            Self::UnsupportedField | Self::UnsupportedCapability | Self::IncompatibleVersion => 3,
            Self::Unavailable | Self::NotFound | Self::PermissionDenied => 4,
            Self::ExecutionFailed | Self::IntegrityFailed | Self::DeadlineExceeded => 5,
            Self::Cancelled | Self::Interrupted => 6,
            Self::QueueFull | Self::ResourceRefused | Self::SizeLimitExceeded => 7,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PinnedModel {
    pub model: ModelId,
    pub revision: GitHash,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ErrorContext {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supported_models: Option<Vec<PinnedModel>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field: Option<Message>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job_id: Option<Identifier>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<ModelId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resource: Option<Identifier>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<Count>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry_after_ms: Option<Count>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supported_revisions: Option<Vec<InterfaceRevision>>,
}

/// This discovery document is stable across revision negotiations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Capabilities {
    pub discovery_revision: Revision1,
    pub engine: BuildIdentity,
    pub interfaces: InterfaceSupport,
    pub models: Vec<ModelCapability>,
    pub limits: ProtocolLimits,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct InterfaceSupport {
    pub cli: Vec<InterfaceRevision>,
    pub ipc: Vec<InterfaceRevision>,
    pub evidence_bundle: Vec<InterfaceRevision>,
    pub mcp_tools: Vec<InterfaceRevision>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RevisionRange {
    pub min: InterfaceRevision,
    pub max: InterfaceRevision,
}

impl RevisionRange {
    /// Selects the highest mutually supported revision. Inverted ranges have no match.
    pub fn select(self, supported: &[InterfaceRevision]) -> Option<InterfaceRevision> {
        supported
            .iter()
            .copied()
            .filter(|r| (self.min..=self.max).contains(r))
            .max()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ClientHello {
    pub discovery_revision: Revision1,
    pub ipc: RevisionRange,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields, tag = "status", rename_all = "snake_case")]
pub enum ServerHello {
    Compatible {
        capabilities: Box<Capabilities>,
        selected_ipc: InterfaceRevision,
    },
    Incompatible {
        capabilities: Box<Capabilities>,
        error: Box<StructuredError<IncompatibleVersionCode>>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum IncompatibleVersionCode {
    IncompatibleVersion,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ModelSource {
    EngineStore,
    HuggingFaceCache,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct InstalledPrecision {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<ModelSource>,
    pub precision: DType,
    pub profile: Profile,
    pub state: ModelState,
    pub store_bytes: Count,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub admissible_max_square: Option<Count>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ModelCapability {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license: Option<Box<Message>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub store_bytes: Option<Count>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_bytes: Option<Count>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub installed_precisions: Option<Vec<InstalledPrecision>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub original_bytes: Option<Count>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partial_bytes: Option<Count>,

    pub model: ModelId,
    pub revision: GitHash,
    pub state: ModelState,
    pub tasks: Vec<Task>,
    pub profiles: Vec<Profile>,
    pub precision: Vec<DType>,
    pub schedulers: Vec<Identifier>,
    pub optimizations: Vec<Identifier>,
    pub width: DimensionLimit,
    pub height: DimensionLimit,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_image_area: Option<Positive>,
    /// Maximum rendered prompt tokens, including the model's chat delimiters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_prompt_tokens: Option<Positive>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub admissible_max_square: Option<Count>,
    pub steps: PositiveRange,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guidance: Option<NumberRange>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DimensionLimit {
    pub min: Positive,
    pub max: Positive,
    pub multiple_of: Positive,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PositiveRange {
    pub min: Positive,
    pub max: Positive,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct NumberRange {
    pub min: FiniteNumber,
    pub max: FiniteNumber,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ProtocolLimits {
    pub request_bytes: Positive,
    pub response_bytes: Positive,
    pub event_bytes: Positive,
    pub waiting_jobs: Positive,
    pub concurrent_connections: Positive,
    pub handshake_timeout_ms: Positive,
    pub frame_timeout_ms: Positive,
    pub rpc_timeout_ms: Positive,
    pub startup_timeout_ms: Positive,
    pub queue_timeout_ms: Positive,
    pub job_timeout_ms: Positive,
    pub drain_timeout_ms: Positive,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct IpcRequest {
    pub ipc_revision: Revision1,
    pub command: Command,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields, tag = "op", rename_all = "snake_case")]
pub enum Command {
    Status {},
    Stop {},
    Hardware {},
    Generate {
        request: GenerationRequest,
        delivery: Delivery,
    },
    JobList {
        page: Page,
    },
    JobStatus {
        job_id: Identifier,
    },
    JobWait {
        job_id: Identifier,
        events: bool,
    },
    JobCancel {
        job_id: Identifier,
    },
    ModelList {
        page: Page,
    },
    ModelInspect {
        model: ModelId,
        revision: GitHash,
    },
    ModelImport {
        model: ModelId,
        revision: GitHash,
        directory: AbsolutePath,
    },
    ModelDownload {
        model: ModelId,
        revision: GitHash,
    },
    ModelConvert {
        model: ModelId,
        revision: GitHash,
    },
    ModelLoad {
        model: ModelId,
        revision: GitHash,
    },
    ModelUnload {
        model: ModelId,
        revision: GitHash,
    },
    ModelRemove {
        model: ModelId,
        revision: GitHash,
    },
    ArtifactInspect {
        artifact_id: Identifier,
    },
    ArtifactExport {
        artifact_id: Identifier,
        directory: AbsolutePath,
    },
    MaintenanceStatus {},
    MaintenanceDrain {},
    MaintenanceResume {},
    MaintenanceLock {},
    MaintenanceHealth {},
    MeasurementLock {
        holder: Identifier,
        ttl_seconds: crate::MeasurementTtl,
    },
    Metrics {},
    TraceList {
        page: Page,
    },
    TraceExport {
        trace_id: Identifier,
        directory: AbsolutePath,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum Delivery {
    Detach,
    Wait,
    Events,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Page {
    pub limit: Positive,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cursor: Option<Identifier>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct IpcResponse {
    pub ipc_revision: Revision1,
    pub reply: Reply,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields, tag = "kind", rename_all = "snake_case")]
pub enum Reply {
    Error {
        error: StructuredError,
    },
    Accepted {
        submission: JobSubmission,
    },
    Job {
        job: Box<JobSnapshot>,
    },
    Jobs {
        jobs: Vec<JobSummary>,
        next_cursor: Option<Identifier>,
    },
    Result {
        result: Box<GenerationResult>,
    },
    Event {
        event: Box<JobEvent>,
    },
    Models {
        models: Vec<ModelSummary>,
        next_cursor: Option<Identifier>,
    },
    Model {
        model: ModelSummary,
        manifest: Option<ModelManifest>,
    },
    Daemon {
        status: DaemonStatus,
    },
    Hardware {
        environment: crate::Environment,
    },
    Artifact {
        artifact: Artifact,
    },
    ArtifactExport {
        artifact: Artifact,
        path: PortablePath,
    },
    Lock {
        status: DaemonStatus,
    },
    Metrics {
        measurements: Vec<Measurement>,
    },
    Traces {
        trace_ids: Vec<Identifier>,
        next_cursor: Option<Identifier>,
    },
    Export {
        bundle: Artifact,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct JobSummary {
    pub job_id: Identifier,
    pub state: crate::JobState,
    pub model: ModelId,
    pub model_revision: GitHash,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ModelSummary {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license: Option<Box<Message>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_bytes: Option<Count>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub installed_precisions: Option<Vec<InstalledPrecision>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub original_bytes: Option<Count>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partial_bytes: Option<Count>,

    pub model: ModelId,
    pub revision: GitHash,
    pub state: ModelState,
    pub store_bytes: Count,
    pub referenced: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DaemonStatus {
    pub state: DaemonState,
    pub engine: BuildIdentity,
    pub active_job: Option<Identifier>,
    pub waiting_jobs: Count,
    pub maintenance_locked: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measurement_lease: Option<MeasurementLease>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MeasurementLease {
    pub holder: Identifier,
    pub acquired_unix_ms: Count,
    pub expires_unix_ms: Count,
}
