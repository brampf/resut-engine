use super::*;
use crate::inputs::{PREFIX, render};
use half::bf16;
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
        check(
            "model_times_bf16",
            &schedule
                .model_times
                .iter()
                .copied()
                .map(bf16::to_f32)
                .collect::<Vec<_>>(),
        );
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
        let text = ConditioningInput::from_token_ids(&ids).unwrap();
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
    assert_eq!(
        ConditioningInput::from_token_ids(&ids).unwrap().retained(),
        8191
    );
    ids.push(0);
    let error = ConditioningInput::from_token_ids(&ids)
        .unwrap_err()
        .to_string();
    assert!(error.contains("8192") && error.contains("8191"));
    ids.pop();
    for id in [151655, 151656] {
        ids[DROP] = id;
        assert!(
            ConditioningInput::from_token_ids(&ids)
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
    let encode = |s| tokenizer.encode(s).unwrap().token_ids().to_vec();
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

// A small, reproducible instance of the pinned topology. Keep head width,
// packing, time features and all decoder branches intact.
pub(crate) fn random(shape: &[i32], state: &mut u32, scale: f32) -> Array {
    let v: Vec<_> = (0..shape.iter().product::<i32>())
        .map(|_| {
            *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (*state as i32 as f32 / 2147483648.) * scale
        })
        .collect();
    Array::from_slice(&v, shape)
}

pub(crate) fn miniature(component: &str) -> Weights {
    let mut state = 971;
    let mut map = std::collections::HashMap::new();
    for row in ROLES.lines().skip(1) {
        let c: Vec<_> = row.split('\t').collect();
        if c[4] != "active" || !c[0].starts_with(component) {
            continue;
        }
        let mut shape: Vec<i32> = c[3].split('×').map(|s| s.parse().unwrap()).collect();
        match component {
            "vae" => {
                for d in &mut shape {
                    if *d >= 144 {
                        *d /= 72;
                    }
                }
            }
            "transformer" => {
                if c[1].starts_with("transformer_blocks.")
                    && !c[1].starts_with("transformer_blocks.0.")
                    && !c[1].starts_with("transformer_blocks.1.")
                {
                    continue;
                }
                for d in &mut shape {
                    if *d >= 4096 {
                        *d /= 32
                    }
                }
            }
            "text_encoder" => {
                for (i, d) in shape.iter_mut().enumerate() {
                    if *d == 12288 {
                        *d = 12;
                    }
                    if *d == 4096
                        && !(i == 0 && c[1].ends_with("q_proj.weight")
                            || i == 1 && c[1].ends_with("o_proj.weight"))
                    {
                        *d = 4;
                    }
                }
            }
            _ => unreachable!(),
        }
        let fan = shape[1..].iter().product::<i32>() as f32;
        let mut a = random(&shape, &mut state, 1. / fan.sqrt());
        if c[1].contains("norm") && !c[1].contains("linear") {
            a = a.add(Array::from_f32(1.)).unwrap();
        }
        if c[2] == "BF16" {
            a = a.as_dtype(Dtype::Bfloat16).unwrap();
        }
        map.insert(c[1].to_owned(), a);
    }
    Weights::from_named_arrays(map)
}

#[test]
fn language_retains_only_the_causal_post_block_35_states() {
    mlx_rs::with_device(mlx_rs::Device::cpu(), || {
        let w = miniature("text_encoder");
        let ids = [PREFIX.as_slice(), &[3, 4, 5]].concat();
        let mut count = 0;
        let x = language(
            &w,
            &ConditioningInput::from_token_ids(&ids).unwrap(),
            || {
                count += 1;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(count, 36);
        assert_eq!(x.shape(), &[1, 3, 4]);
        let taps = qwen3::encode_positioned(
            &w,
            &ids,
            &[true; 17],
            &[34, 35],
            qwen3::Rotary {
                positions: &(0..17).map(|p| [p]).collect::<Vec<_>>(),
                base: 5_000_000.,
                prefix: "model.language_model",
            },
            || Ok(()),
        )
        .unwrap();
        let actual = x.as_slice::<bf16>();
        assert!(actual.iter().all(|n| n.is_finite()));
        assert_eq!(actual, &taps[1].as_slice::<bf16>()[56..]);
        assert_ne!(actual, &taps[0].as_slice::<bf16>()[56..]);
        let y = language(
            &w,
            &ConditioningInput::from_token_ids(&ids[..16]).unwrap(),
            || Ok(()),
        )
        .unwrap();
        assert_eq!(&actual[..8], y.as_slice::<bf16>());
    })
}

#[test]
fn euler_keeps_delta_in_fp32_until_after_the_product() -> Result<()> {
    mlx_rs::with_device(mlx_rs::Device::cpu(), || {
        let s = Schedule::new(Geometry::new(256, 256)?);
        let delta = s.sigmas[40] - s.sigmas[39];
        assert_eq!(delta, -0.01999998_f32);
        // Δσ × 7 is just above the midpoint between these two BF16 values.
        let old = bf16::from_f32(bf16::from_f32(delta).to_f32() * 7.);
        assert_eq!(old.to_f32(), -144. / 1024.);
        let x = Array::from_slice(&[bf16::ZERO], &[1]);
        let v = Array::from_slice(&[bf16::from_f32(7.)], &[1]);
        let next = s.update(39, &x, &v)?;
        assert_eq!(next.as_slice::<bf16>()[0].to_f32(), -143. / 1024.);
        Ok(())
    })
}

#[test]
fn euler_rounds_product_then_sum_including_step_39() {
    mlx_rs::with_device(mlx_rs::Device::cpu(), || {
        let s = Schedule::new(Geometry::new(2048, 2048).unwrap());
        let sample = random(&[512], &mut 12, 0.3)
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let v = random(&[512], &mut 5, 10.)
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let b = |x| bf16::from_f32(x).to_f32();
        for i in 0..STEPS {
            let d = s.sigmas[i + 1] - s.sigmas[i];
            let want: Vec<_> = sample
                .as_slice::<bf16>()
                .iter()
                .zip(v.as_slice::<bf16>())
                .map(|(x, v)| bf16::from_f32(x.to_f32() + b(d * v.to_f32())))
                .collect();
            assert_eq!(s.update(i, &sample, &v).unwrap().as_slice::<bf16>(), want);
        }
        assert!(s.update(40, &sample, &v).is_err());
    })
}

#[test]
fn grouped_language_attention_matches_causal_means_and_scalar_mlp() -> Result<()> {
    mlx_rs::with_device(mlx_rs::Device::cpu(), || {
        // Zero Q and K make allowed keys equiprobable. Query heads 3 and
        // 4 straddle the first KV group boundary and read different features.
        let mut map = std::collections::HashMap::new();
        let mut put = |name: &str, dims: &[i32], v: Vec<f32>| {
            map.insert(
                format!("model.{name}.weight"),
                Array::from_slice(&v, dims)
                    .as_dtype(Dtype::Bfloat16)
                    .unwrap(),
            );
        };
        put("embed_tokens", &[2, 2], vec![1., -1., -1., -1.]);
        for name in ["input_layernorm", "post_attention_layernorm"] {
            put(&format!("layers.0.{name}"), &[2], vec![1.; 2]);
        }
        for (axis, d) in [("q", 4096), ("k", 1024)] {
            put(
                &format!("layers.0.self_attn.{axis}_norm"),
                &[128],
                vec![1.; 128],
            );
            put(
                &format!("layers.0.self_attn.{axis}_proj"),
                &[d, 2],
                vec![0.; 2 * d as usize],
            );
        }
        let mut v = vec![0.; 2048];
        v[0] = 1.;
        v[257] = 1.;
        put("layers.0.self_attn.v_proj", &[1024, 2], v);
        let mut o = vec![0.; 8192];
        o[3 * 128] = 1.;
        o[4096 + 4 * 128] = 1.;
        put("layers.0.self_attn.o_proj", &[2, 4096], o);
        for name in ["gate_proj", "up_proj", "down_proj"] {
            put(
                &format!("layers.0.mlp.{name}"),
                &[2, 2],
                vec![1., 0., 0., 1.],
            );
        }
        let w = Weights::from_named_arrays(map);
        let out = qwen3::encode_positioned_chunked(
            &w,
            &[0, 1],
            &[true, true],
            &[0],
            qwen3::Rotary {
                positions: &[[0], [1]],
                base: 5_000_000.,
                prefix: "model",
            },
            1,
            || Ok(()),
        )?;
        let b = |x| bf16::from_f32(x).to_f32();
        let mut expected = Vec::new();
        for row in [[2f32, -2.], [-1., -2.]] {
            let rms = ((row[0] * row[0] + row[1] * row[1]) * 0.5 + 1e-6).sqrt();
            for x in row {
                let n = b(x / rms);
                let silu = b(n / (1. + (-n).exp()));
                expected.push(bf16::from_f32(x + b(silu * n)));
            }
        }
        assert_eq!(out[0].as_slice::<bf16>(), expected);
        Ok(())
    })
}

pub(super) const TURBO_SIGMA_BITS: [u32; 9] = [
    0x3f800000, 0x3f7a7be5, 0x3f744524, 0x3f6d375d, 0x3f6523f6, 0x3f585b9f, 0x3f345c57, 0x3ed44242,
    0,
];

#[test]
fn turbo_schedule_is_bit_exact_at_every_geometry() {
    for case in fixture()["cases"].as_object().unwrap().values() {
        let schedule = Variant::Turbo.schedule(geometry(case));
        assert_eq!(
            schedule
                .sigmas
                .iter()
                .map(|n| n.to_bits())
                .collect::<Vec<_>>(),
            TURBO_SIGMA_BITS
        );
        assert_eq!(
            schedule
                .timesteps
                .iter()
                .map(|n| n.to_bits())
                .collect::<Vec<_>>(),
            [
                0x447a0000, 0x44749cfe, 0x446e8b85, 0x4467a811, 0x445fc51e, 0x44534979, 0x4430222d,
                0x43cf48b4
            ]
        );
        assert_eq!(
            schedule
                .model_times
                .iter()
                .map(|n| n.to_bits())
                .collect::<Vec<_>>(),
            [
                0x3f80, 0x3f7b, 0x3f75, 0x3f6e, 0x3f65, 0x3f58, 0x3f34, 0x3ed4
            ]
        );
    }
}

#[test]
fn decoder_widening_preserves_bf16_coefficients_exactly() -> Result<()> {
    mlx_rs::with_device(mlx_rs::Device::cpu(), || {
        let bits = [0x3f81_u16, 0x8000, 0xc031, 0x4155];
        let stored = Array::from_slice(&bits.map(bf16::from_bits), &[2, 2]);
        let weights = Weights::from_named_arrays([("weight".into(), stored)].into());
        let widened = weights.widen_bf16(|| Ok(()))?;
        let value = widened.get("weight")?;
        assert_eq!(value.dtype(), Dtype::Float32);
        assert_eq!(value.shape(), &[2, 2]);
        let actual: Vec<_> = value
            .try_as_slice::<f32>()?
            .iter()
            .map(|n| n.to_bits())
            .collect();
        assert_eq!(actual, bits.map(|n| u32::from(n) << 16));
        Ok(())
    })
}

#[test]
#[ignore = "requires two publisher tokenizer JSON files, with no weights or Metal"]
fn turbo_tokenizer_matches_base_metadata() -> Result<()> {
    let dir = PathBuf::from(std::env::var_os("RESUT_T1_METADATA").expect("set RESUT_T1_METADATA"));
    check_turbo_tokenizers(
        &std::fs::read(dir.join("base/processor/tokenizer.json"))?,
        &std::fs::read(dir.join("turbo/processor/tokenizer.json"))?,
    )
}

pub(super) fn check_turbo_tokenizers(base: &[u8], turbo: &[u8]) -> Result<()> {
    let base_json: Value = serde_json::from_slice(base)?;
    let turbo_json: Value = serde_json::from_slice(turbo)?;
    let added = base_json["added_tokens"].as_array().unwrap();
    assert_eq!(added, turbo_json["added_tokens"].as_array().unwrap());
    let base_tokenizer = tokenizers::Tokenizer::from_bytes(base)?;
    let turbo_tokenizer = tokenizers::Tokenizer::from_bytes(turbo)?;
    for token in added {
        let name = token["content"].as_str().unwrap();
        let id = token["id"].as_u64().unwrap() as u32;
        let rendered = render(name);
        let expected = base_tokenizer.encode(rendered.as_str(), false)?;
        let actual = turbo_tokenizer.encode(rendered.as_str(), false)?;
        assert_eq!(base_tokenizer.token_to_id(name), Some(id));
        assert!(actual.get_ids().contains(&id), "{name}");
        assert_eq!(actual.get_ids(), expected.get_ids(), "{name}");
        assert!(actual.get_ids().starts_with(&PREFIX));
    }
    let base = PromptTokenizer::from_bytes(base)?;
    let turbo = PromptTokenizer::from_bytes(turbo)?;
    for (name, case) in fixture()["cases"].as_object().unwrap() {
        let prompt = case["inputs"]["prompt"].as_str().unwrap();
        let baseline = base.encode(prompt)?;
        let actual = turbo.encode(prompt)?;
        assert_eq!(json!(actual.token_ids()), case["token_ids"], "{name}");
        assert_eq!(actual.token_ids(), baseline.token_ids(), "{name}");
    }
    Ok(())
}
