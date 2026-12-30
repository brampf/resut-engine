use super::*;
use std::path::Path;

pub(super) const INPUTS: &str =
    include_str!("../../../../tests/fixtures/reference/qwen-image-2.1-turbo-inputs.json");
const CAPTURE_FILES: [&str; 5] = [
    "image.png",
    "run.json",
    "tensors.safetensors",
    "trajectory.json",
    "trajectory.safetensors",
];

pub(super) fn manifest() -> (PathBuf, Value) {
    let expected = std::env::var("RESUT_T2_MANIFEST_SHA256")
        .expect("set RESUT_T2_MANIFEST_SHA256 to the reviewed Turbo manifest digest");
    let dir = repo()
        .join("artifacts/t2-reference")
        .join(QWEN_IMAGE_TURBO.pipeline);
    let bytes = fs::read(dir.join("manifest.json")).expect("copy the complete T2 summary first");
    let files = parse_manifest(&bytes, &expected);
    println!("T2 manifest SHA-256 {expected}");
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

fn has_repeat(files: &Value, name: &str) -> bool {
    name != "native"
        || files
            .as_object()
            .unwrap()
            .keys()
            .any(|path| path.starts_with("repeat/native/"))
}

fn passes(files: &Value, name: &str) -> &'static [&'static str] {
    if has_repeat(files, name) {
        &["bf16", "fp32", "repeat"]
    } else {
        &["bf16", "fp32"]
    }
}

pub(super) fn validate_summary(
    files: &Value,
    fixtures: &Value,
    measurements: &Value,
    proposal: &Value,
) {
    assert_eq!(fixtures["environment"]["inputs_sha256"], digest(INPUTS));
    assert_eq!(proposal["channel_norm_floor"], 1e-12);
    assert_eq!(proposal["multiplier"], 1.25);
    let limits = &proposal["trajectory"];
    assert_eq!(limits.as_object().unwrap().len(), CASES.len());
    let stages = Variant::Turbo.stages();
    for name in CASES {
        let case = &measurements["cases"][name];
        for &pass in passes(files, name) {
            assert!(
                case["runs"][pass].is_object(),
                "missing {name} {pass} receipt"
            );
            for file in CAPTURE_FILES {
                let path = format!("{pass}/{name}/{file}");
                assert!(files[&path].is_object(), "manifest missing {path}");
            }
        }
        if !has_repeat(files, name) {
            assert!(case["runs"]["repeat"].is_null(), "{name} unexpected repeat");
        }
        assert_eq!(limits[name].as_object().unwrap().len(), stages.len());
        for stage in &stages {
            let row = &limits[name][stage];
            assert_eq!(row.as_object().unwrap().len(), METRICS.len());
            for metric in METRICS {
                let value = row[metric].as_f64().unwrap_or(f64::NAN);
                assert!(value.is_finite() && value >= 0., "{name}/{stage}/{metric}");
            }
        }
    }
}

pub(super) fn assert_tensor_bits(x: &Array, expected: &Array, label: &str) {
    assert_eq!(x.shape(), expected.shape(), "{label}");
    assert_eq!(x.dtype(), expected.dtype(), "{label}");
    let identical = match x.dtype() {
        Dtype::Bfloat16 => x
            .as_slice::<bf16>()
            .iter()
            .zip(expected.as_slice::<bf16>())
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        Dtype::Float32 => x
            .as_slice::<f32>()
            .iter()
            .zip(expected.as_slice::<f32>())
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        dtype => panic!("{label}: unexpected dtype {dtype:?}"),
    };
    assert!(identical, "{label} differs bitwise");
}

fn fixture_input(case: &Value) -> (Geometry, ConditioningInput, Array) {
    let r = &case["inputs"];
    let g = Geometry::new(
        r["width"].as_i64().unwrap() as i32,
        r["height"].as_i64().unwrap() as i32,
    )
    .unwrap();
    let ids: Vec<u32> = serde_json::from_value(case["token_ids"].clone()).unwrap();
    let input = ConditioningInput::from_token_ids(&ids).unwrap();
    assert_eq!(case["attention_mask"], json!(input.attention_mask()));
    assert_eq!(case["position_ids"], json!(input.position_ids()));
    assert_eq!(case["retained"], input.retained());
    let positions: Vec<_> = input
        .joint_positions(g)
        .into_iter()
        .flatten()
        .flat_map(i64::to_le_bytes)
        .collect();
    assert_eq!(case["joint_positions_sha256"], digest(positions));
    let sch = Schedule::turbo();
    let f32_list = |key| serde_json::from_value::<Vec<f32>>(case[key].clone()).unwrap();
    assert_eq!(f32_list("sigmas"), sch.sigmas);
    assert_eq!(f32_list("timesteps"), sch.timesteps);
    assert_eq!(
        f32_list("model_times_bf16"),
        sch.model_times
            .iter()
            .map(|t| t.to_f32())
            .collect::<Vec<_>>()
    );
    let noise = g.initial_sample(r["seed"].as_u64().unwrap());
    let bytes: Vec<_> = noise
        .as_slice::<bf16>()
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    assert_eq!(case["initial_noise_sha256"], digest(bytes));
    (g, input, noise)
}

fn verify_repeat(files: &Value, name: &str) {
    for file in ["image.png", "tensors.safetensors", "trajectory.safetensors"] {
        let primary = &files[format!("bf16/{name}/{file}")]["sha256"];
        let repeat = &files[format!("repeat/{name}/{file}")]["sha256"];
        assert!(
            primary.is_string(),
            "{name} missing primary digest for {file}"
        );
        assert_eq!(primary, repeat, "{name} repeat differs for {file}");
        println!("reference repeat {name} {file} identical=true");
    }
}

fn verify_receipt(dir: &Path, files: &Value, name: &str, pass: &str, inputs: &Value) {
    let prefix = format!("{pass}/{name}");
    let run: Value =
        serde_json::from_slice(&checked_bytes(dir, files, &format!("{prefix}/run.json"))).unwrap();
    assert_eq!(run["inputs"], *inputs);
    assert_eq!(run["steps"], Variant::Turbo.steps());
    assert_eq!(run["guidance_active"], false);
    for (field, file) in [
        ("image_sha256", "image.png"),
        ("tensor_file_sha256", "tensors.safetensors"),
    ] {
        assert_eq!(run[field], files[format!("{prefix}/{file}")]["sha256"]);
    }
}

pub(super) fn verify_evidence() {
    let variant = Variant::Turbo;
    let e = Evidence::open(variant, &CASES);
    let files = &e.manifest["files"];
    for path in files.as_object().unwrap().keys() {
        checked_bytes(&e.dir, files, path);
    }
    let inputs: Value = serde_json::from_str(INPUTS).unwrap();
    assert_eq!(inputs["model"], QWEN_IMAGE_TURBO.model);
    assert_eq!(inputs["revision"], QWEN_IMAGE_TURBO.revision);
    assert_eq!(inputs["drop"], resut_qwen_image::DROP);
    let teacher = &e.fixtures["teacher_forced"];
    with_device(Device::cpu(), || {
        for name in CASES {
            let case = &inputs["cases"][name];
            let (g, input, noise) = fixture_input(case);
            let promoted = noise.as_dtype(Dtype::Float32).unwrap();
            for &pass in passes(files, name) {
                verify_receipt(&e.dir, files, name, pass, &case["inputs"]);
                let data = e.load(name, pass);
                let noise = if pass == "fp32" { &promoted } else { &noise };
                verify_inputs(variant, &data, teacher, &input, g, noise);
                verify_updates(variant, name, pass, &data, teacher, g);
                let latent = recorded(&data, &teacher["vae_decode"], "latent");
                assert_eq!(
                    latent.shape(),
                    &[1, 64, 1, g.rows() as i32, g.columns() as i32]
                );
                assert_eq!(latent.dtype(), Dtype::Float32);
                let _ = values(latent);
            }
            if has_repeat(files, name) {
                verify_repeat(files, name);
            } else {
                println!("reference repeat {name} absent");
            }
        }
    });
}

#[test]
fn turbo_inputs_match_independent_fixture_at_all_sizes() {
    let inputs: Value = serde_json::from_str(INPUTS).unwrap();
    with_device(Device::cpu(), || {
        for name in CASES {
            fixture_input(&inputs["cases"][name]);
        }
    });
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
        let bytes = serde_json::to_vec(&json!({path: {"bytes":10}})).unwrap();
        assert!(std::panic::catch_unwind(|| parse_manifest(&bytes, &digest(&bytes))).is_err());
    }
}

fn synthetic_summary() -> (Value, Value, Value, Value) {
    let mut files = json!({});
    let mut measurements = json!({"cases": {}});
    let mut proposal = json!({"channel_norm_floor": 1e-12, "multiplier": 1.25, "trajectory": {}});
    let fixtures = json!({"environment": {"inputs_sha256": digest(INPUTS)}});
    for name in CASES {
        for &pass in passes(&files, name) {
            measurements["cases"][name]["runs"][pass] = json!({});
            for file in CAPTURE_FILES {
                files[format!("{pass}/{name}/{file}")] = json!({"sha256": digest(file)});
            }
        }
        for stage in Variant::Turbo.stages() {
            for metric in METRICS {
                proposal["trajectory"][name][&stage][metric] = json!(0.125);
            }
        }
    }
    (files, fixtures, measurements, proposal)
}

#[test]
fn turbo_summary_requires_every_stage_and_complete_repeats_when_present() {
    let (mut files, fixtures, mut measurements, mut proposal) = synthetic_summary();
    assert_eq!(passes(&files, "native"), ["bf16", "fp32"]);
    validate_summary(&files, &fixtures, &measurements, &proposal);
    verify_repeat(&files, "pear");

    files["repeat/native/image.png"] = json!({"sha256": digest("image.png")});
    measurements["cases"]["native"]["runs"]["repeat"] = json!({});
    assert!(
        std::panic::catch_unwind(|| validate_summary(&files, &fixtures, &measurements, &proposal))
            .is_err()
    );
    for file in CAPTURE_FILES {
        files[format!("repeat/native/{file}")] = json!({"sha256": digest(file)});
    }
    validate_summary(&files, &fixtures, &measurements, &proposal);
    verify_repeat(&files, "native");
    files["repeat/native/image.png"]["sha256"] = json!(digest("changed"));
    assert!(std::panic::catch_unwind(|| verify_repeat(&files, "native")).is_err());
    proposal["trajectory"]["native"]["scheduler_07"]["rmse"] = json!(-0.25);
    assert!(
        std::panic::catch_unwind(|| validate_summary(&files, &fixtures, &measurements, &proposal))
            .is_err()
    );
}

#[test]
fn turbo_report_counts_all_proposals_without_treating_exceedances_as_frozen_failures() {
    let (_, _, _, proposal) = synthetic_summary();
    let mut report = Report::new("pear", Limits::Proposed(&proposal));
    for stage in Variant::Turbo.stages() {
        for metric in METRICS {
            let at_limit = 0.125_f64;
            let value = if stage == "scheduler_07" && metric == "rmse" {
                at_limit.next_up()
            } else {
                at_limit
            };
            report.trajectory_metric(&stage, metric, value);
        }
    }
    assert_eq!(
        (report.trajectory, report.failures, report.exceptions),
        (95, 1, 0)
    );
    report.finish(2);
}

#[test]
fn turbo_replays_all_euler_updates_and_detects_a_last_step_bit_change() {
    let variant = Variant::Turbo;
    let g = Geometry::new(256, 256).unwrap();
    let schedule = Schedule::turbo();
    with_device(Device::cpu(), || {
        for pass in ["bf16", "fp32"] {
            let mut tensors = Tensors::new();
            tensors.insert(
                "sigmas".into(),
                Array::from_slice(&schedule.sigmas, &[schedule.sigmas.len() as i32]),
            );
            let mut teacher = json!({});
            let mut sample = 1.25f32;
            for &i in variant.selected() {
                let key = format!("scheduler_{i:02}");
                let x = format!("sample_{i:02}");
                let v = format!("velocity_{i:02}");
                let velocity = -0.75f32;
                let product = (schedule.sigmas[i + 1] - schedule.sigmas[i]) * velocity;
                let tensor = |x| {
                    if pass == "fp32" {
                        Array::from_slice(&[x], &[1])
                    } else {
                        Array::from_slice(&[bf16::from_f32(x)], &[1])
                    }
                };
                tensors.insert(x.clone(), tensor(sample));
                tensors.insert(v.clone(), tensor(velocity));
                sample = if pass == "fp32" {
                    sample + product
                } else {
                    bf16::from_f32(sample + bf16::from_f32(product).to_f32()).to_f32()
                };
                tensors.insert(key.clone(), tensor(sample));
                teacher[&key] = json!({"step_index": i, "expected": key, "inputs": {
                    "sample": x, "velocity": v, "sigmas": "sigmas"
                }});
            }
            verify_updates(variant, "pear", pass, &tensors, &teacher, g);
            let changed = if pass == "fp32" {
                Array::from_slice(&[sample.next_up()], &[1])
            } else {
                Array::from_slice(
                    &[bf16::from_bits(bf16::from_f32(sample).to_bits() + 1)],
                    &[1],
                )
            };
            tensors.insert("scheduler_07".into(), changed);
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    verify_updates(variant, "pear", pass, &tensors, &teacher, g);
                }))
                .is_err()
            );
        }
    });
}
