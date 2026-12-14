use mlx_rs::Array;
use resut_contracts::QuantizedBits;

use super::reference::{METRICS, measure};

pub fn milestone(bits: QuantizedBits) -> &'static str {
    match bits {
        QuantizedBits::Int4 => "G8c",
        QuantizedBits::Int8 => "G8b",
    }
}

pub struct Comparison<'a> {
    pub bits: QuantizedBits,
    pub label: &'a str,
    pub ceiling: &'a toml::Value,
    pub gated: bool,
}

pub fn compare(
    comparison: Comparison<'_>,
    actual: &Array,
    target: &Array,
    axis: usize,
    floor: f64,
    failures: &mut Vec<String>,
) {
    let Comparison {
        bits,
        label,
        ceiling,
        gated,
    } = comparison;
    let milestone = milestone(bits);
    assert_eq!(actual.dtype(), target.dtype(), "{label} dtype");
    let observed = measure(actual, target, axis, floor);
    if ceiling.as_str() == Some("diagnostic") {
        println!("{milestone} {label} diagnostic: {observed:?}");
        return;
    }
    let ceiling = ceiling.as_array().unwrap();
    assert_eq!(ceiling.len(), METRICS.len());
    for ((metric, value), maximum) in METRICS.into_iter().zip(observed).zip(ceiling) {
        let maximum = maximum
            .as_float()
            .or_else(|| maximum.as_integer().map(|value| value as f64))
            .unwrap();
        println!("{milestone} {label}/{metric}: {value:.14e} / {maximum:.14e}");
        if !gated {
            let ratio = if maximum > 0.0 {
                format!("{:.14e}", value / maximum)
            } else if value == 0.0 {
                "exact".to_owned()
            } else {
                "inf".to_owned()
            };
            println!("{milestone} ratio {label}/{metric}: {ratio}");
        }
        if gated && value > maximum {
            failures.push(format!("{label}/{metric}: {value:.14e} > {maximum:.14e}"));
        }
    }
}

#[link(name = "z")]
unsafe extern "C" {
    fn uncompress(
        dst: *mut u8,
        dst_len: *mut std::ffi::c_ulong,
        src: *const u8,
        src_len: std::ffi::c_ulong,
    ) -> std::ffi::c_int;
    fn crc32(crc: std::ffi::c_ulong, bytes: *const u8, len: u32) -> std::ffi::c_ulong;
}

pub fn image(
    bits: QuantizedBits,
    directory: &std::path::Path,
    model: &str,
    name: &str,
    mode: &str,
    inputs: &serde_json::Value,
    tensor: &Array,
) {
    use std::{ffi::c_ulong, fs};

    let prompt = inputs["prompt"].as_str().unwrap();
    let width = u32::try_from(inputs["width"].as_u64().unwrap()).unwrap();
    let height = u32::try_from(inputs["height"].as_u64().unwrap()).unwrap();
    assert_eq!(tensor.dtype(), mlx_rs::Dtype::Float32);
    assert_eq!(tensor.shape(), &[1, height as i32, width as i32, 3]);
    let pixels = super::reference::values(tensor);
    assert!(pixels.iter().all(|value| (0.0..=1.0).contains(value)));
    assert!(
        pixels
            .as_chunks::<3>()
            .0
            .iter()
            .any(|pixel| pixel != &pixels[..3])
    );
    let png = resut_model_mlx::encode_rgb8(width, height, &pixels).unwrap();
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    let mut remaining = &png[8..];
    let mut chunks = Vec::new();
    while !remaining.is_empty() {
        let size = u32::from_be_bytes(remaining[..4].try_into().unwrap()) as usize;
        let (chunk, rest) = remaining[4..].split_at(size + 8);
        let (data, crc) = chunk.split_at(size + 4);
        // The entire chunk type and payload is initialized and fits the CRC length.
        let actual = unsafe { crc32(0, data.as_ptr(), u32::try_from(data.len()).unwrap()) };
        assert_eq!(
            actual,
            c_ulong::from(u32::from_be_bytes(crc.try_into().unwrap()))
        );
        chunks.push(data);
        remaining = rest;
    }
    let [header, image, end] = chunks.as_slice() else {
        panic!("expected an RGB8 PNG with one image data chunk");
    };
    assert_eq!(&header[..4], b"IHDR");
    assert_eq!(&header[4..8], &width.to_be_bytes());
    assert_eq!(&header[8..12], &height.to_be_bytes());
    assert_eq!(&header[12..], &[8, 2, 0, 0, 0]);
    assert_eq!(&image[..4], b"IDAT");
    assert_eq!(*end, b"IEND");
    let compressed = &image[4..];
    let row = width as usize * 3;
    let mut scans = vec![0u8; (row + 1) * height as usize];
    let mut size = scans.len() as c_ulong;
    // The compressed input and destination are disjoint, initialized slices.
    let status = unsafe {
        uncompress(
            scans.as_mut_ptr(),
            &mut size,
            compressed.as_ptr(),
            compressed.len() as c_ulong,
        )
    };
    assert_eq!(status, 0);
    assert_eq!(size as usize, scans.len());
    for (decoded, source) in scans.chunks_exact(row + 1).zip(pixels.chunks_exact(row)) {
        assert_eq!(decoded[0], 0);
        assert!(
            decoded[1..]
                .iter()
                .zip(source)
                .all(|(&sample, &value)| sample == (value * 255.0).round() as u8)
        );
    }
    let hash = super::common::digest(&png);
    fs::create_dir_all(directory).unwrap();
    fs::write(directory.join(format!("{hash}.png")), png).unwrap();
    println!(
        "{} image {}",
        milestone(bits),
        serde_json::json!({"model": model, "fixture": name, "prompt": prompt, "mode": mode, "width": width, "height": height, "sha256": hash})
    );
}

pub fn tensor_digest(tensor: &Array) -> String {
    // All supported finite BF16 words, including signed zeros, survive widening.
    let bytes: Vec<_> = super::reference::values(tensor)
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    super::common::digest(bytes)
}
