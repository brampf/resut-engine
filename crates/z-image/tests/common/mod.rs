use std::path::PathBuf;

use resut_z_image::Geometry;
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
        "../../../../tests/fixtures/reference/z-image-turbo.json"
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

pub fn floats_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn exact_schedule(case: &Value, schedule: &resut_z_image::Schedule) {
    for (stage, actual) in [
        ("timesteps", &schedule.timesteps),
        ("sigmas", &schedule.sigmas),
    ] {
        let meta = &case["stages"][stage];
        let expected: Vec<_> = meta["values"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect();
        assert_eq!(floats_bytes(actual), floats_bytes(&expected), "{stage}");
        assert_eq!(digest(floats_bytes(actual)), meta["sha256"]);
    }
}
