use std::{collections::HashMap, fs, path::Path};

use mlx_rs::{Array, Device, Dtype, with_device};
use serde_json::Value;

use super::common::digest;

pub type Tensors = HashMap<String, Array>;

pub fn checked_load(root: &Path, relative: &str, manifest: &Value) -> Tensors {
    let path = root.join(relative);
    let entry = &manifest["files"][relative];
    let bytes = fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(
        Some(bytes.len() as u64),
        entry["bytes"].as_u64(),
        "{relative} size"
    );
    let hash = digest(bytes);
    assert_eq!(
        Some(hash.as_str()),
        entry["sha256"].as_str(),
        "{relative} SHA-256"
    );
    println!("verified {relative} {hash}");
    with_device(Device::cpu(), || Array::load_safetensors(path)).unwrap()
}

pub fn values(x: &Array) -> Vec<f32> {
    let x = x.as_dtype(Dtype::Float32).unwrap().contiguous().unwrap();
    let data = x.as_slice::<f32>();
    assert!(data.iter().all(|v| v.is_finite()), "non-finite sample");
    data.to_vec()
}

pub const METRICS: [&str; 5] = [
    "max_absolute",
    "rmse",
    "cosine_distance",
    "max_channel_relative_l2",
    "p99_channel_relative_l2",
];

pub fn measure(x: &Array, target: &Array, axis: usize, norm_floor: f64) -> [f64; 5] {
    distances(x, target, axis, norm_floor, None)
}

pub fn distances(
    x: &Array,
    target: &Array,
    axis: usize,
    norm_floor: f64,
    cosine_floor: Option<f64>,
) -> [f64; 5] {
    assert_eq!(x.shape(), target.shape());
    let stride: usize = x.shape()[axis + 1..].iter().map(|&v| v as usize).product();
    let channels = x.shape()[axis] as usize;
    let (a, b) = (values(x), values(target));
    let mut err = vec![0.0; channels];
    let mut norm = vec![0.0; channels];
    let (mut max, mut dot, mut left, mut right, mut squared) = (0.0_f64, 0.0, 0.0, 0.0, 0.0);
    for (i, (&a, &b)) in a.iter().zip(&b).enumerate() {
        let (a, b) = (f64::from(a), f64::from(b));
        let diff = (a - b).abs();
        let ch = i / stride % channels;
        max = max.max(diff);
        dot += a * b;
        left += a * a;
        right += b * b;
        squared += diff * diff;
        err[ch] += diff * diff;
        norm[ch] += b * b;
    }
    let cosine = if squared == 0.0 {
        0.0
    } else if let Some(floor) = cosine_floor {
        1.0 - (dot / (left.sqrt() * right.sqrt()).max(floor)).clamp(-1., 1.)
    } else {
        assert!(
            left > 0.0 && right > 0.0,
            "cosine undefined for zero-norm pair"
        );
        (1.0 - dot / (left.sqrt() * right.sqrt())).max(0.0)
    };
    let mut relative: Vec<_> = err
        .into_iter()
        .zip(norm)
        .map(|(e, n)| e.sqrt() / n.sqrt().max(norm_floor))
        .collect();
    relative.sort_unstable_by(f64::total_cmp);
    let p = (channels - 1) as f64 * 0.99;
    let quantile = relative[p.floor() as usize]
        + p.fract() * (relative[p.ceil() as usize] - relative[p.floor() as usize]);
    [
        max,
        (squared / a.len() as f64).sqrt(),
        cosine,
        relative[channels - 1],
        quantile,
    ]
}
