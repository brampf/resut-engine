//! MLX primitives and model blocks shared by the pinned inference profiles.
#![deny(unsafe_code)]

pub mod ops;
#[allow(unsafe_code)]
mod png;
#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
mod precision;
pub use png::{encode as encode_rgb8, encode_with_rounding};
pub mod affine;
pub mod qwen3;
pub mod service;
#[cfg(feature = "telemetry")]
pub mod telemetry;
pub mod vae;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

pub fn invalid(message: impl Into<String>) -> Box<dyn std::error::Error + Send + Sync> {
    std::io::Error::new(std::io::ErrorKind::InvalidData, message.into()).into()
}
