use serde::{Deserialize, Serialize};

use crate::{
    BuildIdentity, Count, FiniteNumber, GitHash, Identifier, Message, MimeType, ModelId,
    PortablePath, Positive, Revision1, Sha256,
};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Artifact {
    pub id: Identifier,
    pub media_type: MimeType,
    pub size_bytes: Count,
    pub sha256: Sha256,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image: Option<ImageSize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ImageSize {
    pub width: Positive,
    pub height: Positive,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct BundleArtifact {
    pub artifact: Artifact,
    pub path: PortablePath,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct EvidenceBundle {
    pub bundle_revision: Revision1,
    pub run_id: Identifier,
    pub trial_id: Identifier,
    pub job_id: Identifier,
    pub suite: Identifier,
    pub suite_revision: Identifier,
    pub model: ModelId,
    pub model_revision: GitHash,
    pub engine: BuildIdentity,
    pub environment: Environment,
    pub measurements: Vec<Measurement>,
    pub outputs: Vec<BundleArtifact>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct EvidenceBundleV2 {
    pub bundle_revision: crate::Revision2,
    /// Exporter's identifier for the measurement run grouping trials, for either producer kind.
    pub run_id: Identifier,
    /// Exporter's identifier for one measured trial within the run, for either producer kind.
    pub trial_id: Identifier,
    /// Identifier of the workload and metric definitions used by the run, for either producer kind.
    pub suite: Identifier,
    /// Revision of the named suite definition used for this trial, for either producer kind.
    pub suite_revision: Identifier,
    pub model: ModelId,
    pub model_revision: GitHash,
    pub producer: ProducerIdentity,
    pub environment: Environment,
    pub measurements: Vec<Measurement>,
    pub outputs: Vec<BundleArtifact>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields, tag = "kind", rename_all = "snake_case")]
pub enum ProducerIdentity {
    /// An Engine trial records the job returned by the daemon.
    Engine {
        provider: Identifier,
        build: BuildIdentity,
        /// Engine job ID returned by the daemon for the measured generation.
        job_id: Identifier,
    },
    /// An external trial uses the exporter's run and trial IDs and omits job_id.
    External {
        provider: Identifier,
        version: Message,
        #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
        #[cfg_attr(any(test, feature = "schema"), schemars(schema_with = "digest_schema"))]
        digests: std::collections::BTreeMap<Identifier, Sha256>,
    },
}

#[cfg(any(test, feature = "schema"))]
fn digest_schema(generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
    schemars::json_schema!({
        "type": "object",
        "propertyNames": generator.subschema_for::<Identifier>(),
        "additionalProperties": generator.subschema_for::<Sha256>(),
    })
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Environment {
    pub os: Identifier,
    pub os_version: Identifier,
    pub architecture: Identifier,
    pub hardware: Message,
    pub memory_bytes: Positive,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Measurement {
    pub metric: Identifier,
    pub unit: Unit,
    pub source: Identifier,
    pub observation: Observation,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage: Option<Identifier>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields, tag = "availability", rename_all = "snake_case")]
pub enum Observation {
    Measured {
        value: FiniteNumber,
        method: MeasurementMethod,
    },
    Estimated {
        value: FiniteNumber,
        method: MeasurementMethod,
        reason: Message,
    },
    Unavailable {
        value: (),
        reason: Message,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields, tag = "aggregation", rename_all = "snake_case")]
pub enum MeasurementMethod {
    Instant {
        clock: Clock,
    },
    Duration {
        clock: DurationClock,
    },
    Sum {
        clock: Clock,
        sample_count: Positive,
    },
    Mean {
        clock: Clock,
        sample_count: Positive,
    },
    SampledPeak {
        clock: DurationClock,
        sample_count: Positive,
        target_interval_ns: Positive,
    },
    HighWater {
        clock: Clock,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum Unit {
    Nanoseconds,
    Bytes,
    Count,
    Ratio,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum Clock {
    None,
    HostMonotonic,
    Device,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum DurationClock {
    HostMonotonic,
    Device,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ModelManifest {
    pub manifest_revision: Revision1,
    pub model: ModelId,
    pub upstream_repository: ModelId,
    pub revision: GitHash,
    pub license: Message,
    pub pipeline: Identifier,
    pub pipeline_revision: Positive,
    pub files: Vec<ModelFile>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conversion: Option<Conversion>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ModelFile {
    pub path: PortablePath,
    pub role: ComponentRole,
    pub size_bytes: Count,
    pub sha256: Sha256,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tensors: Vec<Tensor>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Tensor {
    pub name: Message,
    pub shape: Vec<Count>,
    pub dtype: DType,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ComponentRole {
    Transformer,
    TextEncoder,
    Tokenizer,
    Vae,
    Scheduler,
    PipelineConfig,
    License,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum DType {
    Bf16,
    F16,
    F32,
    F64,
    I8,
    I16,
    I32,
    I64,
    U4,
    U8,
    U16,
    U32,
    U64,
    Bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Conversion {
    pub format: Identifier,
    pub revision: Positive,
    pub files: Vec<ModelFile>,
    pub quantization: Quantization,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields, tag = "mode", rename_all = "snake_case")]
pub enum Quantization {
    None {},
    Grouped {
        bits: QuantizedBits,
        group_size: Positive,
        algorithm: Identifier,
        algorithm_revision: Positive,
        scale_dtype: DType,
        zero_point: Identifier,
        packing: Identifier,
        exceptions: Vec<Message>,
        source_sha256: Sha256,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum QuantizedBits {
    Int4,
    Int8,
}

impl QuantizedBits {
    pub const fn bits(self) -> i32 {
        match self {
            Self::Int4 => 4,
            Self::Int8 => 8,
        }
    }

    pub const fn tag(self) -> &'static str {
        match self {
            Self::Int4 => "q4",
            Self::Int8 => "q8",
        }
    }
}

pub const EVIDENCE_MANIFEST_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug)]
pub enum EvidenceDecodeError {
    SizeLimitExceeded,
    InvalidInput(serde_json::Error),
    UnsupportedRevision(u64),
}

impl EvidenceDecodeError {
    pub const fn code(&self) -> crate::ErrorCode {
        match self {
            Self::SizeLimitExceeded => crate::ErrorCode::SizeLimitExceeded,
            Self::InvalidInput(_) => crate::ErrorCode::InvalidInput,
            Self::UnsupportedRevision(_) => crate::ErrorCode::IncompatibleVersion,
        }
    }
}

impl std::fmt::Display for EvidenceDecodeError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::SizeLimitExceeded => formatter.write_str("evidence manifest exceeds size limit"),
            Self::InvalidInput(error) => write!(formatter, "invalid evidence manifest: {error}"),
            Self::UnsupportedRevision(revision) => {
                write!(formatter, "unsupported evidence bundle revision {revision}")
            }
        }
    }
}

impl std::error::Error for EvidenceDecodeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidInput(error) => Some(error),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum EvidenceDocument {
    V1(EvidenceBundle),
    V2(EvidenceBundleV2),
}

fn bundle_revision(bytes: &[u8]) -> Result<u64, EvidenceDecodeError> {
    #[derive(Deserialize)]
    struct Header {
        bundle_revision: crate::InterfaceRevision,
    }

    if bytes.len() > EVIDENCE_MANIFEST_BYTES {
        return Err(EvidenceDecodeError::SizeLimitExceeded);
    }
    let header: Header =
        serde_json::from_slice(bytes).map_err(EvidenceDecodeError::InvalidInput)?;
    Ok(header.bundle_revision.get())
}

impl EvidenceDocument {
    /// Selects the revision before decoding its body. The caller authorizes the
    /// root and verifies actual files separately.
    pub fn from_json(bytes: &[u8]) -> Result<Self, EvidenceDecodeError> {
        match bundle_revision(bytes)? {
            1 => crate::json::decode_object(bytes).map(Self::V1),
            2 => crate::json::decode_object(bytes).map(Self::V2),
            revision => return Err(EvidenceDecodeError::UnsupportedRevision(revision)),
        }
        .map_err(EvidenceDecodeError::InvalidInput)
    }
}

impl EvidenceBundle {
    /// Decodes a revision 1 document. Use EvidenceDocument to accept both revisions.
    pub fn from_json(bytes: &[u8]) -> Result<Self, EvidenceDecodeError> {
        let revision = bundle_revision(bytes)?;
        if revision != Revision1::V1.get() {
            return Err(EvidenceDecodeError::UnsupportedRevision(revision));
        }
        serde_json::from_slice(bytes).map_err(EvidenceDecodeError::InvalidInput)
    }
}
