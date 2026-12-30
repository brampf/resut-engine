use common::digest;
use resut_model_store::{QWEN_IMAGE, QWEN_IMAGE_TURBO};
use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
};
#[path = "../../../../tests/support/allocator.rs"]
pub mod allocator;
#[path = "../../../../tests/support/reference.rs"]
pub mod reference;
pub mod turbo_gate;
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

pub fn checked_bytes(dir: &Path, files: &Value, name: &str) -> Vec<u8> {
    let bytes = fs::read(dir.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
    assert_eq!(files[name]["bytes"], bytes.len(), "{name}");
    assert_eq!(files[name]["sha256"], digest(&bytes), "{name}");
    bytes
}

pub const TURBO_MANIFEST_SHA256: &str =
    "92bffa2e6117df9a6538494624a3fe600516a96237c26f9f6ff96bfd057b9730";

pub fn turbo_manifest() -> (PathBuf, Value) {
    let dir = repo()
        .join("artifacts/t2-reference")
        .join(QWEN_IMAGE_TURBO.pipeline);
    let bytes = fs::read(dir.join("manifest.json")).expect("copy the complete T2 summary first");
    let files = parse_manifest(&bytes, TURBO_MANIFEST_SHA256);
    println!("T2 manifest SHA-256 {TURBO_MANIFEST_SHA256}");
    (dir, files)
}

fn parse_manifest(bytes: &[u8], expected: &str) -> Value {
    assert_eq!(digest(bytes), expected, "T2 manifest SHA-256");
    let files: Value = serde_json::from_slice(bytes).unwrap();
    for path in files.as_object().unwrap().keys() {
        assert!(
            path.split('/').all(|part| !matches!(part, "" | "." | "..")),
            "invalid manifest path {path}"
        );
    }
    files
}

#[test]
fn turbo_manifest_requires_exact_digest_and_relative_paths() {
    let bytes = br#"{"bf16/pear/image.png":{"bytes":10}}"#;
    let expected = digest(bytes);
    assert_eq!(
        parse_manifest(bytes, &expected)["bf16/pear/image.png"]["bytes"],
        10
    );
    for wrong in ["", "other digest"] {
        assert!(std::panic::catch_unwind(|| parse_manifest(bytes, wrong)).is_err());
    }
    for path in ["../image.png", "/image.png", "bf16/../image.png"] {
        let bytes = serde_json::to_vec(&serde_json::json!({path: {"bytes":10}})).unwrap();
        assert!(std::panic::catch_unwind(|| parse_manifest(&bytes, &digest(&bytes))).is_err());
    }
}
