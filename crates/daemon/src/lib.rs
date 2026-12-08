use std::{
    fs,
    io::{self, Read},
    time::{SystemTime, UNIX_EPOCH},
};

use resut_contracts::*;
use sha2::{Digest, Sha256 as Digest256};

pub mod client;
mod local;
pub mod runtime;
mod wire;

pub fn id(value: &str) -> Identifier {
    Identifier::new(value.into()).expect("valid identifier")
}

pub fn count(value: u64) -> Count {
    Count::new(value).expect("safe count")
}

pub fn positive(value: u64) -> Positive {
    Positive::new(value).expect("positive safe count")
}

pub fn message(value: &str) -> Message {
    Message::new(value.replace('\0', "\\0").chars().take(4096).collect()).expect("nonempty message")
}

pub fn failure<C>(code: C, text: &str) -> StructuredError<C> {
    StructuredError {
        error_revision: Revision1::V1,
        code,
        message: message(text),
        retryable: false,
        context: ErrorContext::default(),
    }
}

fn now() -> Count {
    count(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64,
    )
}

fn digest(bytes: &[u8]) -> Sha256 {
    Sha256::new(hex(&Digest256::digest(bytes))).unwrap()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

pub fn build_identity() -> io::Result<BuildIdentity> {
    let mut hash = Digest256::new();
    let mut executable = fs::File::open(std::env::current_exe()?)?;
    let mut bytes = vec![0; 64 * 1024];
    loop {
        let read = executable.read(&mut bytes)?;
        if read == 0 {
            break;
        }
        hash.update(&bytes[..read]);
    }
    Ok(BuildIdentity {
        engine_version: SemVer::new(env!("CARGO_PKG_VERSION").into()).unwrap(),
        git_commit: GitHash::new(env!("RESUT_BUILD_COMMIT").into()).unwrap(),
        dirty: env!("RESUT_BUILD_DIRTY") == "true",
        target: id(env!("RESUT_BUILD_TARGET")),
        toolchain: message(env!("RESUT_BUILD_COMPILER")),
        cargo_lock_sha256: Sha256::new(env!("RESUT_BUILD_LOCK").into()).unwrap(),
        profile: id(env!("RESUT_BUILD_PROFILE")),
        variant: if cfg!(feature = "diagnostics") {
            BuildVariant::Research
        } else if cfg!(feature = "profiling") {
            BuildVariant::Observable
        } else if cfg!(feature = "telemetry") {
            BuildVariant::Standard
        } else {
            BuildVariant::Minimal
        },
        features: vec![
            #[cfg(feature = "telemetry")]
            Feature::Telemetry,
            #[cfg(feature = "profiling")]
            Feature::Profiling,
            #[cfg(feature = "diagnostics")]
            Feature::Diagnostics,
        ],
        compiler_flags: env!("RESUT_BUILD_FLAGS")
            .split('\t')
            .filter(|s| !s.is_empty())
            .map(message)
            .collect(),
        binary_sha256: Sha256::new(hex(&hash.finalize())).unwrap(),
    })
}

pub fn response(reply: Reply) -> IpcResponse {
    IpcResponse {
        ipc_revision: Revision1::V1,
        reply,
    }
}
