//! Offline store and converter for the pinned FLUX.2 Klein 4B bundle.
#![forbid(unsafe_code)]

mod catalog;
mod files;
mod safetensors;
mod store;

use std::path::{Path, PathBuf};

use resut_contracts::{
    Command, ErrorCode, ErrorContext, IpcResponse, Message, Revision1, StructuredError,
};

pub use catalog::{MODEL, REVISION};
pub use store::ReadLease;

type Result<T> = std::result::Result<T, Failure>;

#[derive(Debug)]
pub struct Failure {
    code: ErrorCode,
    message: String,
    field: Option<String>,
}

impl Failure {
    fn new(code: ErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            field: None,
        }
    }

    fn at(mut self, field: &str) -> Self {
        self.field = Some(field.into());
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
            retryable: matches!(self.code, ErrorCode::DeadlineExceeded),
            context: ErrorContext {
                field: self
                    .field
                    .as_ref()
                    .and_then(|value| Message::new(value.clone()).ok()),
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

/// Locate the pinned entry. Callers must verify the store before loading assets.
pub fn pinned_entry_path(root: &Path) -> PathBuf {
    root.join("models").join(store::PIPELINE_DIR).join(REVISION)
}

/// Run one G5a model command under the store lock. Network and GPU access are
/// outside this crate. The caller supplies the per-user data root.
pub fn execute(root: &Path, command: Command) -> Result<IpcResponse> {
    let catalog = catalog::Catalog::pinned();
    store::execute(root, &catalog, command)
}
