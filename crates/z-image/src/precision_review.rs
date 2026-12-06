use std::{fs, path::Path};

use mlx_rs::{Device, Dtype, with_device};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::{DenoiserInput, ROLES, TRANSFORMER_SHARDS, denoiser, entry_path, ops::Weights};

#[path = "../../../tests/support/reference.rs"]
mod reference;

use reference::{METRICS, checked_load, measure};

mod common {
    use super::*;

    pub(super) fn digest(bytes: impl AsRef<[u8]>) -> String {
        Sha256::digest(bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }
}

fn read_manifest(artifacts: &Path) -> Value {
    let receipt = fs::read(artifacts.join("manifest.json")).unwrap();
    assert!(
        [
            "7996601d271a67878815cf21d20ccc17ab1d14c7ef2cba6c1d338c466c8b6aba",
            "2f35b67b566b322ca77f7de223eabfa32f5a5b91fe4adbae117e205bc2481264",
        ]
        .contains(&common::digest(&receipt).as_str())
    );
    serde_json::from_slice(&receipt).unwrap()
}

#[test]
#[ignore = "set RESUT_GPU_TESTS=1; diagnostic using original FP32 denoiser and G3a witness"]
fn fp32_denoiser_witness() {
    assert_eq!(std::env::var("RESUT_GPU_TESTS").as_deref(), Ok("1"));
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let artifacts = root.join("artifacts/g3a");
    let manifest = read_manifest(&artifacts);
    let original = entry_path(&root.join("build/g6a-model-store")).join("original");
    with_device(Device::gpu(), || {
        let weights = Weights::load(&original, TRANSFORMER_SHARDS, ROLES, Dtype::Float32).unwrap();
        for case in ["pear", "boat", "pitcher"] {
            let path = format!("z-image-turbo/fp32/{case}/tensors.safetensors");
            let witness = checked_load(&artifacts, &path, &manifest);
            let input = DenoiserInput {
                latent: &witness["denoiser_input_hidden_states_00"],
                conditioning: &witness["denoiser_input_encoder_hidden_states_00"],
                time: &witness["model_time_00"],
            };
            let actual = denoiser::predict(&weights, input).unwrap();
            let expected = &witness["denoiser_00"];
            assert_eq!(actual.dtype(), Dtype::Float32);
            assert_eq!(expected.dtype(), Dtype::Float32);
            for (metric, value) in METRICS
                .into_iter()
                .zip(measure(&actual, expected, 0, 1e-12))
            {
                println!("fp32 {case}/denoiser_00/{metric}: {value:.14e}");
            }
        }
        println!(
            "FP32 denoiser peak MLX bytes: {}",
            mlx_rs::memory::peak_memory().unwrap()
        );
    });
}

fn r1_blocks() -> Value {
    let fixture: Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/r1/block-inputs.json")).unwrap();
    fixture["models"]["z-image-turbo"]["components"]["transformer"]["blocks"].clone()
}

#[test]
fn r1_rotary_phases_and_eligibility_are_bit_exact() {
    use super::{caption_positions, image_positions, phases};

    let blocks = r1_blocks();
    with_device(Device::cpu(), || {
        let image: Vec<_> = image_positions(16, 16, 23).collect();
        let caption: Vec<_> = caption_positions(23).collect();
        let joint: Vec<_> = image.iter().chain(&caption).copied().collect();
        for (name, positions) in [
            ("image-refiner-0", image),
            ("caption-refiner-0", caption),
            ("joint-stream-0", joint),
        ] {
            let inputs = &blocks[name]["positional"]["tuple"];
            let count = positions.len();
            assert_eq!(
                common::digest(vec![1; count]),
                inputs[1]["sha256"],
                "{name} eligible keys"
            );
            let (cos, sin) = phases(positions);
            let interleaved: Vec<_> = cos
                .as_slice::<f32>()
                .iter()
                .zip(sin.as_slice::<f32>())
                .flat_map(|(c, s)| c.to_le_bytes().into_iter().chain(s.to_le_bytes()))
                .collect();
            assert_eq!(
                common::digest(interleaved),
                inputs[2]["sha256"],
                "{name} phases"
            );
        }
        let boat: Vec<_> = image_positions(16, 20, 24).collect();
        assert_eq!(boat[19..21], [[33, 0, 19], [33, 1, 0]]);
        let unaligned: Vec<_> = image_positions(1, 2, 33).collect();
        assert_eq!(unaligned[..3], [[65, 0, 0], [65, 0, 1], [0, 0, 0]]);
    });
}

fn bf16_digest(array: &mlx_rs::Array) -> String {
    use reference::values;
    assert_eq!(array.dtype(), Dtype::Bfloat16);
    common::digest(
        values(array)
            .into_iter()
            .flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes())
            .collect::<Vec<_>>(),
    )
}

#[test]
#[ignore = "set RESUT_GPU_TESTS=1; checks first-refiner inputs against the sanitized R1 digests"]
fn r1_denoiser_embedded_inputs() {
    use super::{
        block, caption_embedding, caption_positions, image_embedding, image_positions, phases,
        time_embedding,
    };

    assert_eq!(std::env::var("RESUT_GPU_TESTS").as_deref(), Ok("1"));
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let artifacts = root.join("artifacts/g3a");
    let manifest = read_manifest(&artifacts);
    let converted = entry_path(&root.join("build/g6a-model-store")).join("converted");
    let blocks = r1_blocks();
    with_device(Device::gpu(), || {
        let weights =
            Weights::load(&converted, &TRANSFORMER_SHARDS[..1], ROLES, Dtype::Bfloat16).unwrap();
        let pear = checked_load(
            &artifacts,
            "z-image-turbo/bf16/pear/tensors.safetensors",
            &manifest,
        );
        let image =
            image_embedding(&weights, &pear["denoiser_input_hidden_states_00"], 16, 16).unwrap();
        let caption =
            caption_embedding(&weights, &pear["denoiser_input_encoder_hidden_states_00"]).unwrap();
        let time = time_embedding(&weights, &pear["model_time_00"], Dtype::Bfloat16).unwrap();
        for (name, index, input) in [
            ("image-refiner-0", 0, &image),
            ("caption-refiner-0", 0, &caption),
            ("image-refiner-0", 3, &time),
            ("joint-stream-0", 3, &time),
        ] {
            let expected = blocks[name]["positional"]["tuple"][index]["sha256"]
                .as_str()
                .unwrap();
            assert_eq!(bf16_digest(input), expected, "{name} input {index}");
            println!("R1 {name} input {index} bit-exact");
        }
        // R1 publishes only digests for the refiner outputs in this checkout.
        // Report the first computed block fingerprints without a numeric gate.
        let image_out = block(
            &weights,
            &image,
            "noise_refiner.0",
            &phases(image_positions(16, 16, 23)),
            Some(&time),
        )
        .unwrap();
        let caption_out = block(
            &weights,
            &caption,
            "context_refiner.0",
            &phases(caption_positions(23)),
            None,
        )
        .unwrap();
        for (name, output) in [
            ("image-refiner-0", image_out),
            ("caption-refiner-0", caption_out),
        ] {
            let expected = blocks[name]["expected"]["sha256"].as_str().unwrap();
            let actual = bf16_digest(&output);
            println!(
                "R1 {name} output: matches={} {actual}, reference {expected}",
                actual == expected
            );
        }
    });
}
