use common::digest;
use resut_model_store::QWEN_IMAGE;
use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
};
#[path = "../../../../tests/support/allocator.rs"]
pub mod allocator;
#[path = "../../../../tests/support/reference.rs"]
pub mod reference;
pub mod common {
    use sha2::{Digest, Sha256};
    pub fn digest(bytes: impl AsRef<[u8]>) -> String {
        Sha256::digest(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }
}

pub fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

// Attempt 1 is internally reproducible but has invalid language attention.
pub const MANIFEST_SHA256: &str =
    "f28c2904fc50f6954dc38f8d54ccc49b024fd9c26b74d96028ec00b66ed70614";

pub fn manifest() -> (PathBuf, Value) {
    let dir = repo()
        .join("artifacts/q1-reference")
        .join(QWEN_IMAGE.pipeline);
    let bytes = fs::read(dir.join("manifest.json"))
        .expect("copy the complete Q1 summary and three passes first");
    let hash = digest(&bytes);
    assert_eq!(hash, MANIFEST_SHA256);
    println!("Q1 attempt 2 manifest SHA-256 {hash}");
    let files: Value = serde_json::from_slice(&bytes).unwrap();
    (dir, files)
}
