use std::path::PathBuf;

use resut_flux3::{Geometry, PromptTokenizer, STEPS, Schedule};
use serde_json::Value;
use sha2::{Digest, Sha256};

fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "../../../tests/fixtures/reference/flux3-image-klein-inputs.json"
    ))
    .unwrap()
}

fn digest(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn positions(rows: Vec<[f32; 4]>) -> String {
    digest(
        &rows
            .into_iter()
            .flatten()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>(),
    )
}

#[test]
fn geometry_and_seeded_packed_samples_match_all_cases() {
    for (name, case) in fixture()["cases"].as_object().unwrap() {
        let input = &case["inputs"];
        let geometry = Geometry::new(
            input["width"].as_i64().unwrap() as i32,
            input["height"].as_i64().unwrap() as i32,
        )
        .unwrap();
        assert_eq!(
            positions(geometry.image_positions()),
            case["image_positions_sha256"],
            "{name}"
        );
        let noise = geometry.noise(input["seed"].as_u64().unwrap());
        let bytes: Vec<_> = noise.iter().flat_map(|x| x.to_le_bytes()).collect();
        assert_eq!(digest(&bytes), case["initial_noise_sha256"], "{name}");
        if matches!(name.as_str(), "pear" | "boat") {
            let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!(
                "../../tests/fixtures/reference/flux3-image-klein-{name}-noise.bin"
            ));
            let mut reference = std::fs::read(path).unwrap();
            assert_eq!(geometry.noise_from_bytes(&reference).unwrap(), noise);
            assert!(geometry.noise_from_bytes(&reference[2..]).is_err());
            reference[..2].copy_from_slice(&0x7f80_u16.to_le_bytes());
            assert!(geometry.noise_from_bytes(&reference).is_err());
        }
    }
    for (width, height) in [(0, 256), (256, -16), (255, 256), (256, 257), (65536, 65536)] {
        assert!(Geometry::new(width, height).is_err());
    }
}

#[test]
fn schedule_matches_fp32_times_and_their_primary_bf16_rounding() {
    let expected = fixture();
    let schedule = Schedule::new(16).unwrap();
    let bits = |key: &str, i: usize| (expected[key][i].as_f64().unwrap() as f32).to_bits();
    for i in 0..=STEPS {
        assert_eq!(schedule.sigmas[i].to_bits(), bits("sigmas", i));
    }
    for (i, (source, destination)) in schedule.model_times.iter().enumerate() {
        assert_eq!(schedule.timesteps[i].to_bits(), bits("timesteps", i));
        let normalized = |i| {
            if i == STEPS {
                0.
            } else {
                f32::from_bits(bits("timesteps", i)) / 1000.
            }
        };
        assert_eq!((*source, *destination), (normalized(i), normalized(i + 1)));
        assert_eq!(
            half::bf16::from_f32(*source).to_f32().to_bits(),
            bits("model_times_bf16", i)
        );
    }
    for steps in [0, 15, 17] {
        assert!(Schedule::new(steps).is_err());
    }
}

#[test]
#[ignore = "set RESUT_FLUX3_TOKENIZER to the authorized text_encoder/tokenizer.json"]
fn bundled_tokenizer_matches_all_rendered_prompts() {
    let path = PathBuf::from(std::env::var_os("RESUT_FLUX3_TOKENIZER").unwrap());
    assert_eq!(
        digest(&std::fs::read(&path).unwrap()),
        "a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7"
    );
    let tokenizer = PromptTokenizer::load(&path).unwrap();
    for (name, case) in fixture()["cases"].as_object().unwrap() {
        let actual = tokenizer
            .encode(case["inputs"]["prompt"].as_str().unwrap())
            .unwrap();
        assert_eq!(
            case["token_ids"],
            serde_json::json!(actual.token_ids),
            "{name}"
        );
        assert_eq!(
            case["attention_mask"],
            serde_json::json!(actual.attention_mask),
            "{name}"
        );
        assert_eq!(
            case["position_ids"],
            serde_json::json!(actual.position_ids),
            "{name}"
        );
        assert_eq!(
            positions(actual.text_positions()),
            case["text_positions_sha256"],
            "{name}"
        );
    }
    for (real, padded) in [
        (79, 80),
        (80, 80),
        (81, 160),
        (239, 240),
        (240, 240),
        (241, 320),
        (8159, 8160),
        (8160, 8160),
        (8161, 8192),
        (8191, 8192),
        (8192, 8192),
    ] {
        let input = tokenizer.encode(&" a".repeat(real - 8)).unwrap();
        assert_eq!(input.token_ids.len(), padded);
        assert!(input.attention_mask[..real].iter().all(|&x| x == 1));
        assert!(input.attention_mask[real..].iter().all(|&x| x == 0));
        assert_eq!(input.position_ids[real - 1], (real - 1) as u32);
        assert!(input.position_ids[real..].iter().all(|&x| x == 1));
    }
    assert_eq!(
        tokenizer
            .encode(&" a".repeat(8185))
            .unwrap_err()
            .to_string(),
        "rendered prompt has 8193 tokens, maximum is 8192"
    );
    let literal = tokenizer.encode("<|endoftext|>").unwrap();
    assert_eq!(literal.token_ids[3], 151643);
    assert_eq!(literal.attention_mask[3], 1);
    assert_ne!(
        tokenizer.encode(" a ").unwrap().token_ids,
        tokenizer.encode("a").unwrap().token_ids
    );
}

#[test]
fn fp32_sampler_preserves_changes_below_one_bf16_increment() {
    use mlx_rs::{Array, Device, Dtype, with_device};
    with_device(Device::cpu(), || {
        let s = Schedule::new(16).unwrap();
        let value = Array::from_f32(1.);
        let v = Array::from_f32(0.001);
        let x = s.update(0, s.timesteps[0], &value, &v).unwrap();
        assert_eq!(x.dtype(), Dtype::Float32);
        assert_eq!(
            x.as_slice::<f32>(),
            &[1. + 0.001 * (s.sigmas[1] - s.sigmas[0])]
        );
        assert_ne!(x.as_slice::<f32>(), &[1.]);
        assert!(
            s.update(
                0,
                s.timesteps[0],
                &value,
                &v.as_dtype(Dtype::Bfloat16).unwrap()
            )
            .is_err()
        );
    });
}
