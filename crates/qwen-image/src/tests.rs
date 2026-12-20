use super::*;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "../../../tests/fixtures/reference/qwen-image-2.1-inputs.json"
    ))
    .unwrap()
}

fn digest(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn geometry(case: &Value) -> Geometry {
    let input = &case["inputs"];
    Geometry::new(
        input["width"].as_i64().unwrap() as i32,
        input["height"].as_i64().unwrap() as i32,
    )
    .unwrap()
}

#[test]
fn exact_geometry_or_refusal() {
    for (w, h) in [(256, 256), (2048, 2048), (2560, 1632), (1632, 2560)] {
        let g = Geometry::new(w, h).unwrap();
        assert_eq!((g.rows(), g.columns()), (h as usize / 16, w as usize / 16));
    }
    for (w, h) in [
        (224, 256),
        (256, -32),
        (272, 288),
        (288, 272),
        (256, 2592),
        (2560, 1664),
        (2400, 1792),
        (i32::MAX, i32::MAX),
    ] {
        let message = Geometry::new(w, h).unwrap_err().to_string();
        assert!(message.contains("32") && message.contains("4,194,304"));
    }
}

#[test]
fn schedule_matches_every_fp32_and_bf16_bit() {
    for (name, case) in fixture()["cases"].as_object().unwrap() {
        let schedule = Schedule::new(geometry(case));
        let check = |key: &str, values: &[f32]| {
            let expected = case[key].as_array().unwrap();
            assert_eq!(values.len(), expected.len());
            for (i, (&x, y)) in values.iter().zip(expected).enumerate() {
                assert_eq!(
                    x.to_bits(),
                    (y.as_f64().unwrap() as f32).to_bits(),
                    "{name} {key} {i}"
                );
            }
        };
        check("sigmas", &schedule.sigmas);
        check("timesteps", &schedule.timesteps);
        check("model_times_bf16", &schedule.model_times.map(bf16::to_f32));
    }
}

#[test]
fn seeded_draws_and_packed_replay_are_bit_exact() {
    for (name, case) in fixture()["cases"].as_object().unwrap() {
        let g = geometry(case);
        let noise = g.noise(case["inputs"]["seed"].as_u64().unwrap());
        let bytes: Vec<_> = noise.iter().flat_map(|x| x.to_le_bytes()).collect();
        assert_eq!(digest(&bytes), case["initial_noise_sha256"], "{name}");
        let reference: &[u8] = match name.as_str() {
            "pear" => include_bytes!("../../../tests/fixtures/reference/qwen-image-2.1-pear.bf16"),
            "boat" => include_bytes!("../../../tests/fixtures/reference/qwen-image-2.1-boat.bf16"),
            _ => continue,
        };
        let replay = g.noise_from_bytes(reference).unwrap();
        assert!(
            replay
                .iter()
                .zip(&noise)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert!(g.noise_from_bytes(&reference[2..]).is_err());
        let mut bad = reference.to_vec();
        bad[..2].copy_from_slice(&bf16::NAN.to_le_bytes());
        assert!(g.noise_from_bytes(&bad).is_err());
    }
}

#[test]
fn exact_prefix_validity_positions_and_compact_slots() {
    let fixture = fixture();
    assert_eq!(fixture["drop"], DROP);
    for (name, case) in fixture["cases"].as_object().unwrap() {
        let ids: Vec<u32> = serde_json::from_value(case["token_ids"].clone()).unwrap();
        let text = ConditioningInput::new(&ids).unwrap();
        assert_eq!(json!(text.token_ids()), case["token_ids"]);
        assert_eq!(json!(text.attention_mask()), case["attention_mask"]);
        assert_eq!(json!(text.position_ids()), case["position_ids"]);
        assert_eq!(case["retained"], text.retained());
        let g = geometry(case);
        let bytes: Vec<_> = text
            .joint_positions(g)
            .into_iter()
            .flatten()
            .flat_map(i64::to_le_bytes)
            .collect();
        assert_eq!(digest(&bytes), case["joint_positions_sha256"], "{name}");
        let slots = text.slot_mask(g);
        assert_eq!(slots.len(), text.retained() + g.tokens() / 4);
        assert!(
            slots
                .iter()
                .enumerate()
                .all(|(i, &slot)| slot == (i >= text.retained()))
        );
    }
}

#[test]
fn literal_caption_and_retained_limit() {
    assert_eq!(render(""), render(" "));
    assert_eq!(
        render(" \n猫  "),
        "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n<|im_start|>user\n \n猫  <|im_end|>\n<|im_start|>assistant\n"
    );
    let mut ids = PREFIX.to_vec();
    ids.resize(8205, 151643);
    assert_eq!(ConditioningInput::new(&ids).unwrap().retained(), 8191);
    ids.push(0);
    let error = ConditioningInput::new(&ids).unwrap_err().to_string();
    assert!(error.contains("8192") && error.contains("8191"));
    ids.pop();
    for id in [151655, 151656] {
        ids[DROP] = id;
        assert!(
            ConditioningInput::new(&ids)
                .unwrap_err()
                .to_string()
                .contains(&id.to_string())
        );
    }
}

#[test]
#[ignore = "set RESUT_QWEN_TOKENIZER to the pinned processor/tokenizer.json"]
fn bundled_tokenizer() {
    let bytes = std::fs::read(std::env::var_os("RESUT_QWEN_TOKENIZER").unwrap()).unwrap();
    assert_eq!(
        digest(&bytes),
        "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
    );
    let tokenizer = PromptTokenizer::from_bytes(&bytes).unwrap();
    for (name, case) in fixture()["cases"].as_object().unwrap() {
        let text = tokenizer
            .encode(case["inputs"]["prompt"].as_str().unwrap())
            .unwrap();
        assert_eq!(json!(text.token_ids()), case["token_ids"], "{name}");
    }
    let encode = |s| tokenizer.encode(s).unwrap().token_ids;
    assert_eq!(encode(""), encode(" "));
    assert_ne!(encode(" a "), encode("a"));
    assert_eq!(encode("e\u{301}"), encode("é"));
    assert!(encode("<|endoftext|>").contains(&151643));
    for media in ["<|image_pad|>", "<|video_pad|>"] {
        assert!(tokenizer.encode(media).is_err());
    }
    assert_eq!(
        tokenizer.encode(&" a".repeat(8183)).unwrap().retained(),
        8191
    );
    assert!(
        tokenizer
            .encode(&" a".repeat(8184))
            .unwrap_err()
            .to_string()
            .contains("8192")
    );
}
