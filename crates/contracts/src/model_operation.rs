use serde::{Deserialize, Serialize};

use crate::{DType, GitHash, IpcResponse, ModelId, Revision1, Sha256, StructuredError};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DownloadPlan {
    pub supported: bool,
    pub model: ModelId,
    pub revision: GitHash,
    pub revision_defaulted: bool,
    pub license: String,
    pub precisions: Vec<DType>,
    pub files: Vec<PlannedFile>,
    pub transfer_bytes: u64,
    pub cache_bytes: u64,
    pub staged_bytes: u64,
    pub original_bytes_needed: u64,
    pub conversion_bytes_needed: u64,
    pub free_bytes: u64,
    /// Estimated peak additional disk space for transfer, import and conversion, accounting for expected same-volume clones.
    pub required_free_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlannedFile {
    pub file: String,
    pub size_bytes: u64,
    pub sha256: Sha256,
    pub transfer_bytes: u64,
    pub cache_bytes: u64,
    pub staged_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DownloadResult {
    pub download: DownloadPlan,
    pub response: IpcResponse,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(untagged)]
pub enum ModelOutput {
    Plan(DownloadPlan),
    Downloaded(DownloadResult),
    Model(IpcResponse),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ModelOperationPhase {
    Download,
    Import,
    Convert,
    Rehash,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ModelOperationEvent {
    pub event_revision: Revision1,
    pub event: ModelEvent,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields, tag = "type", rename_all = "snake_case")]
pub enum ModelEvent {
    Progress {
        phase: ModelOperationPhase,
        file: String,
        completed_bytes: u64,
        total_bytes: u64,
    },
    Result {
        result: ModelOperationResult,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields, tag = "status", rename_all = "snake_case")]
pub enum ModelOperationResult {
    Succeeded { output: Box<ModelOutput> },
    Failed { error: Box<StructuredError> },
}
