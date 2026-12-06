//! MLX primitives and model blocks shared by the pinned inference profiles.
#![forbid(unsafe_code)]

pub mod ops;
pub mod qwen3;
pub mod vae;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

pub fn invalid(message: impl Into<String>) -> Box<dyn std::error::Error + Send + Sync> {
    std::io::Error::new(std::io::ErrorKind::InvalidData, message.into()).into()
}
