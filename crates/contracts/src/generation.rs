use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::{
    AbsolutePath, Artifact, BuildIdentity, Count, DType, ErrorCode, FiniteNumber, GitHash,
    Identifier, JobState, JobTransition, Measurement, Message, ModelId, Positive, Prompt,
    Revision1, Seed, StructuredError,
};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GenerationRequest {
    pub request_revision: Revision1,
    pub task: Task,
    pub model: ModelId,
    pub revision: GitHash,
    pub prompt: Prompt,
    pub width: Positive,
    pub height: Positive,
    pub seed: Seed,
    pub profile: Profile,
    pub parameters: GenerationParameters,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_directory: Option<AbsolutePath>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum Task {
    TextToImage,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum Profile {
    Reference,
    Optimized,
    Experimental,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GenerationParameters {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steps: Option<Positive>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guidance: Option<FiniteNumber>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scheduler: Option<Identifier>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precision: Option<DType>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    #[cfg_attr(
        any(test, feature = "schema"),
        schemars(schema_with = "optimization_schema")
    )]
    pub optimizations: BTreeMap<Identifier, bool>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct EffectiveSettings {
    pub model: ModelId,
    pub revision: GitHash,
    pub width: Positive,
    pub height: Positive,
    pub seed: Seed,
    pub profile: Profile,
    pub steps: Positive,
    pub guidance: FiniteNumber,
    pub scheduler: Identifier,
    pub hardware_path: Identifier,
    pub precision: Vec<ComponentPrecision>,
    #[cfg_attr(
        any(test, feature = "schema"),
        schemars(schema_with = "optimization_schema")
    )]
    pub optimizations: BTreeMap<Identifier, bool>,
}

#[cfg(any(test, feature = "schema"))]
fn optimization_schema(generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
    schemars::json_schema!({
        "type": "object",
        "propertyNames": generator.subschema_for::<Identifier>(),
        "additionalProperties": {"type": "boolean"}
    })
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ComponentPrecision {
    pub component: Identifier,
    pub weights: DType,
    pub arithmetic: DType,
    pub accumulator: DType,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GenerationResult {
    pub result_revision: Revision1,
    pub engine: BuildIdentity,
    pub job_id: Identifier,
    pub outcome: JobOutcome,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields, tag = "state", rename_all = "snake_case")]
pub enum JobOutcome {
    Succeeded {
        outputs: Vec<Artifact>,
        effective_settings: Box<EffectiveSettings>,
        warnings: Vec<Message>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        measurements: Vec<Measurement>,
    },
    Failed {
        error: StructuredError<JobFailureCode>,
    },
    Cancelled {
        error: StructuredError<CancelledCode>,
    },
    Interrupted {
        error: StructuredError<InterruptedCode>,
    },
}

impl JobOutcome {
    pub const fn exit_code(&self) -> u8 {
        match self {
            Self::Succeeded { .. } => 0,
            Self::Failed { error } => error.code.as_error_code().exit_code(),
            Self::Cancelled { .. } => ErrorCode::Cancelled.exit_code(),
            Self::Interrupted { .. } => ErrorCode::Interrupted.exit_code(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum JobFailureCode {
    Unavailable,
    ExecutionFailed,
    IntegrityFailed,
    DeadlineExceeded,
    ResourceRefused,
}

impl JobFailureCode {
    pub const fn as_error_code(self) -> ErrorCode {
        match self {
            Self::Unavailable => ErrorCode::Unavailable,
            Self::ExecutionFailed => ErrorCode::ExecutionFailed,
            Self::IntegrityFailed => ErrorCode::IntegrityFailed,
            Self::DeadlineExceeded => ErrorCode::DeadlineExceeded,
            Self::ResourceRefused => ErrorCode::ResourceRefused,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum CancelledCode {
    Cancelled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum InterruptedCode {
    Interrupted,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct JobSnapshot {
    pub engine: BuildIdentity,
    pub job_id: Identifier,
    pub state: JobState,
    pub request: GenerationRequest,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_settings: Option<Box<EffectiveSettings>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outcome: Option<Box<JobOutcome>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct JobSubmission {
    pub job_id: Identifier,
    pub accepted_at_unix_ms: Count,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct JobEvent {
    pub event_revision: Revision1,
    pub job_id: Identifier,
    pub sequence: Count,
    pub timestamp_unix_ms: Count,
    pub event: Event,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields, tag = "type", rename_all = "snake_case")]
pub enum Event {
    Queued {},
    Transition {
        transition: JobTransition,
    },
    Progress {
        stage: Identifier,
        progress: Progress,
    },
    Result {
        result: Box<GenerationResult>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields, tag = "kind", rename_all = "snake_case")]
pub enum Progress {
    Indeterminate {},
    Steps { completed: Count, total: Positive },
}
