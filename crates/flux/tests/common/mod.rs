use std::path::PathBuf;

use resut_flux::Geometry;
use serde_json::Value;
use sha2::{Digest, Sha256};

pub fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

pub fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "../../../../tests/fixtures/reference/flux2-klein-4b.json"
    ))
    .unwrap()
}

pub fn geometry(case: &Value) -> Geometry {
    let inputs = &case["inputs"];
    Geometry::new(
        inputs["width"].as_i64().unwrap() as i32,
        inputs["height"].as_i64().unwrap() as i32,
    )
    .unwrap()
}

pub fn digest(bytes: impl AsRef<[u8]>) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}
