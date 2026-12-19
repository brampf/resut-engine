//! Offline store and converter for pinned model bundles.
#![deny(unsafe_code)]

mod affine;
mod catalog;
mod download;
mod files;
mod progress;
mod safetensors;
mod store;
mod verification;
mod volume;

use std::path::{Path, PathBuf};

use resut_contracts::{
    Command, ErrorCode, ErrorContext, IpcResponse, Message, Revision1, StructuredError,
};

pub const MODEL: &str = catalog::FLUX.model;
pub const REVISION: &str = catalog::FLUX.revision;
pub use affine::Packer;
pub use download::Acquisition;
pub use progress::{Observer, Phase, observe};
pub use safetensors::{Bf16Shard, Bf16TensorRange};
pub use store::{
    ReadLease, Removal, open_klein_text_weights, open_klein_text_weights_for, runtime_paths,
};

type Result<T> = std::result::Result<T, Failure>;

#[derive(Debug)]
pub struct Failure {
    code: ErrorCode,
    message: String,
    field: Option<String>,
    resource: Option<&'static str>,
    supported: Option<Vec<resut_contracts::PinnedModel>>,
}

impl Failure {
    fn new(code: ErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            field: None,
            resource: None,
            supported: None,
        }
    }

    fn at(mut self, field: &str) -> Self {
        self.field = Some(field.into());
        self
    }

    fn resource(mut self, resource: &'static str) -> Self {
        self.resource = Some(resource);
        self
    }

    fn integrity(path: &str, message: impl std::fmt::Display) -> Self {
        Self::new(ErrorCode::IntegrityFailed, format!("{path}: {message}")).at(path)
    }

    fn io(action: &str, error: impl Into<std::io::Error>) -> Self {
        let error = error.into();
        let code = match error.kind() {
            std::io::ErrorKind::NotFound => ErrorCode::NotFound,
            std::io::ErrorKind::PermissionDenied => ErrorCode::PermissionDenied,
            std::io::ErrorKind::StorageFull | std::io::ErrorKind::QuotaExceeded => {
                ErrorCode::ResourceRefused
            }
            _ if matches!(
                error.raw_os_error(),
                Some(code)
                    if code == rustix::io::Errno::LOOP.raw_os_error()
                        || code == rustix::io::Errno::NOTDIR.raw_os_error()
            ) =>
            {
                ErrorCode::UnsafePath
            }
            _ => ErrorCode::ExecutionFailed,
        };
        Self::new(code, format!("{action}: {error}"))
    }

    pub fn structured(&self) -> StructuredError {
        StructuredError {
            error_revision: Revision1::V1,
            code: self.code,
            message: Message::new(
                self.message
                    .replace('\0', "\\0")
                    .chars()
                    .take(4096)
                    .collect(),
            )
            .expect("nonempty diagnostic"),
            retryable: matches!(
                self.code,
                ErrorCode::DeadlineExceeded | ErrorCode::Unavailable
            ),
            context: ErrorContext {
                field: self
                    .field
                    .as_ref()
                    .and_then(|value| Message::new(value.clone()).ok()),
                resource: self
                    .resource
                    .map(|resource| resut_contracts::Identifier::new(resource.into()).unwrap()),
                supported_models: self.supported.clone(),
                ..ErrorContext::default()
            },
        }
    }
}

impl std::fmt::Display for Failure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for Failure {}

/// Resolve the default per-user data root given an absolute home directory.
pub fn default_root(home: &Path) -> PathBuf {
    home.join("Library/Application Support/de.brampf.resut.engine")
}

/// Locate the original runtime profile's pinned entry. Verify it before loading assets.
pub fn pinned_entry_path(root: &Path) -> PathBuf {
    root.join("models")
        .join(catalog::FLUX.pipeline)
        .join(REVISION)
}

/// Run one offline model command under the store lock. Network and GPU access are
/// outside this crate. The caller supplies the per-user data root.
pub fn execute(root: &Path, command: Command) -> Result<IpcResponse> {
    store::execute(root, &catalogs(), command, None)
}

/// Convert an imported bundle using the pinned R3 packer under the store lock.
pub fn convert_affine(
    root: &Path,
    model: resut_contracts::ModelId,
    revision: resut_contracts::GitHash,
    bits: resut_contracts::QuantizedBits,
    packer: Packer,
) -> Result<IpcResponse> {
    store::execute_with_packer(
        root,
        &catalogs(),
        Command::ModelConvert { model, revision },
        None,
        Some((bits, packer)),
        Removal::All,
    )
}

/// Use a private, separate cache for offline list and inspect. Cache access
/// failures fall back to complete verification.
pub fn execute_cached(
    root: &Path,
    command: Command,
    cache_root: &Path,
    rehash: bool,
) -> Result<IpcResponse> {
    let cache = verification::Cache {
        root: cache_root,
        store: root,
        rehash,
    };
    store::execute(root, &catalogs(), command, Some(&cache))
}

fn catalogs() -> Vec<catalog::Catalog> {
    catalog::BUNDLES
        .iter()
        .map(|bundle| catalog::Catalog::pinned(bundle))
        .collect()
}

/// Resolve a supported model and revision to its store entry without opening it.
/// Callers must verify the entry before loading its converted tensors.
pub fn model_entry_path(root: &Path, model: &str, revision: &str) -> Option<PathBuf> {
    let bundle = catalog::BUNDLES
        .iter()
        .find(|bundle| bundle.model == model && bundle.revision == revision)?;
    Some(
        root.join("models")
            .join(bundle.pipeline)
            .join(bundle.revision),
    )
}

pub fn remove(root: &Path, command: Command, removal: Removal) -> Result<IpcResponse> {
    store::execute_with_packer(root, &catalogs(), command, None, None, removal)
}
