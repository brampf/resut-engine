//! Offline store and converter for pinned model bundles.
#![deny(unsafe_code)]

mod affine;
mod catalog;
mod download;
mod files;
mod hub;
mod progress;
mod safetensors;
mod store;
mod verification;
mod volume;

use std::path::{Path, PathBuf};

use resut_contracts::{
    Command, ErrorCode, ErrorContext, IpcResponse, Message, Revision1, StructuredError,
};

pub use affine::Packer;
pub use catalog::{BUNDLES, Bundle, FLUX, FLUX3, QWEN_IMAGE, QWEN_LOAD_TEMPORARY_BYTES, Z_IMAGE};
pub use download::Acquisition;
pub use hub::{CacheInfo, CachedWeights};
pub use progress::{Observer, Phase, observe};
pub use safetensors::{WeightRange, WeightShard};
pub use store::{ReadLease, Removal, model_page, open_bf16_weights, runtime_paths};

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

impl Bundle {
    /// Resolve the pinned entry without opening it. Verify before loading assets.
    pub fn entry_path(&self, root: &Path) -> PathBuf {
        root.join("models").join(self.pipeline).join(self.revision)
    }
}

/// Run one offline model command under the store lock. Network and GPU access are
/// outside this crate. The caller supplies the per-user data root.
pub fn execute(root: &Path, command: Command) -> Result<IpcResponse> {
    execute_cached(root, command, root, false)
}

/// Convert an imported bundle using the pinned R3 packer under the store lock.
pub fn convert_affine(
    root: &Path,
    model: resut_contracts::ModelId,
    revision: resut_contracts::GitHash,
    bits: resut_contracts::QuantizedBits,
    packer: Packer,
) -> Result<IpcResponse> {
    let hub = download::cache_root();
    let cache = verification::Cache {
        root,
        store: root,
        hub: hub.as_deref(),
        rehash: false,
    };
    store::execute_with_packer(
        root,
        &catalogs(),
        Command::ModelConvert { model, revision },
        Some(&cache),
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
    let hub = download::cache_root();
    let cache = verification::Cache {
        hub: hub.as_deref(),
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

pub fn lookup(model: &str, revision: &str) -> Option<&'static Bundle> {
    BUNDLES
        .iter()
        .copied()
        .find(|bundle| bundle.model == model && bundle.revision == revision)
}

pub fn remove(root: &Path, command: Command, removal: Removal) -> Result<IpcResponse> {
    let hub = download::cache_root();
    let cache = verification::Cache {
        root,
        store: root,
        hub: hub.as_deref(),
        rehash: false,
    };
    store::execute_with_packer(root, &catalogs(), command, Some(&cache), None, removal)
}
