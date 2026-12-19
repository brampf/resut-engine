#[path = "../../../tests/support/allocator.rs"]
mod allocator;
mod common;
#[path = "../../../tests/support/r3.rs"]
mod r3;
#[path = "../../../tests/support/reference.rs"]
mod reference;

use std::fs;

use half::bf16;
use mlx_rs::{Array, Device, Dtype, with_device};
use resut_flux::{
    Boundary, ConditioningInput, DenoiserInput, PRECISION, Pipeline, PromptTokenizer, Schedule,
};
use serde_json::Value;

use common::{digest, fixture, geometry, root};
use reference::{METRICS, Tensors, checked_load, measure, values};

const MODEL: &str = "flux2-klein-4b";
const STORE: &str = "build/g5a-model-store";

fn gpu() {
    assert_eq!(std::env::var("RESUT_GPU_TESTS").as_deref(), Ok("1"));
}

fn dtype(name: &Value) -> Dtype {
    match name.as_str().unwrap() {
        "bfloat16" => Dtype::Bfloat16,
        "float32" => Dtype::Float32,
        "int64" => Dtype::Int64,
        other => panic!("unexpected fixture dtype {other}"),
    }
}

fn check(name: &str, x: &Array, shape_dtype: &Value, dtype_key: &str) {
    let shape: Vec<_> = shape_dtype["shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap() as i32)
        .collect();
    assert_eq!(x.shape(), shape, "{name} shape");
    assert_eq!(x.dtype(), dtype(&shape_dtype[dtype_key]), "{name} dtype");
}

fn verify_tokens() {
    let path = resut_model_store::pinned_entry_path(&root().join(STORE))
        .join("original/tokenizer/tokenizer.json");
    let tokenizer = PromptTokenizer::load(&path).unwrap();
    for (name, case) in fixture()["cases"].as_object().unwrap() {
        let input = tokenizer
            .encode(case["inputs"]["prompt"].as_str().unwrap())
            .unwrap();
        for (stage, actual) in [
            ("token_ids", input.token_ids),
            ("attention_mask", input.attention_mask),
        ] {
            let hash = digest(
                actual
                    .into_iter()
                    .flat_map(|x| i64::from(x).to_le_bytes())
                    .collect::<Vec<_>>(),
            );
            assert_eq!(hash, case["stages"][stage]["sha256"], "{name}/{stage}");
        }
        println!("{name}: token IDs and attention mask bit-exact");
    }
}

fn save_image(x: &Array, name: &str) {
    let x = x.contiguous().unwrap();
    let data = x.as_slice::<f32>();
    assert!(data.iter().all(|v| (0.0..=1.0).contains(v)));
    let (rgb, tail) = data.as_chunks::<3>();
    assert!(tail.is_empty());
    assert!(rgb.iter().any(|pixel| *pixel != rgb[0]));
    let mut ppm = format!("P6\n{} {}\n255\n", x.shape()[2], x.shape()[1]).into_bytes();
    ppm.extend(data.iter().map(|x| (255.0 * x).round() as u8));
    fs::write(root().join(format!("build/g5b-{name}.ppm")), ppm).unwrap();
}

fn step_key(boundary: Boundary) -> (String, Dtype) {
    match boundary {
        Boundary::TextEncoder => ("text_encoder".into(), PRECISION.text_encoder),
        Boundary::Denoiser(i) => (format!("denoiser_{i:02}"), PRECISION.denoiser),
        Boundary::Scheduler(i) => (format!("scheduler_{i:02}"), PRECISION.scheduler),
        Boundary::VaeDecode => ("vae_decode".into(), PRECISION.vae),
    }
}

#[test]
#[ignore = "set RESUT_GPU_TESTS=1 and select the model tier on the reference Mac"]
fn verified_store_smoke() {
    gpu();
    verify_tokens();
    with_device(Device::gpu(), || {
        let fixture = fixture();
        let pipeline = Pipeline::from_verified_store(&root().join(STORE)).unwrap();
        for name in ["pear", "boat"] {
            let case = &fixture["cases"][name];
            let geometry = geometry(case);
            let noise_file = case["stages"]["initial_noise"]["file"].as_str().unwrap();
            let bytes = fs::read(root().join("tests/fixtures/reference").join(noise_file)).unwrap();
            let noise = geometry.noise_from_bytes(&bytes).unwrap();
            let image = pipeline
                .run(
                    case["inputs"]["prompt"].as_str().unwrap(),
                    geometry,
                    case["steps"].as_u64().unwrap() as u16,
                    &noise,
                    |boundary, x| {
                        let (stage, dtype) = step_key(boundary);
                        assert_eq!(x.dtype(), dtype);
                        if let Some(meta) = case["stages"].get(&stage) {
                            check(&stage, x, meta, "dtype");
                        }
                        x.eval()?;
                        let _ = values(x);
                        println!("{name} smoke {stage} {:?} {:?}", x.dtype(), x.shape());
                        Ok(())
                    },
                )
                .unwrap();
            assert_eq!(image.dtype(), PRECISION.pixels);
            check(
                "final_image",
                &image,
                &case["stages"]["final_image"],
                "dtype",
            );
            save_image(&image, &format!("{name}-smoke"));
        }
        println!(
            "smoke peak MLX bytes: {}",
            mlx_rs::memory::peak_memory().unwrap()
        );
    });
}

fn integers(x: &Array) -> Vec<i64> {
    assert_eq!(x.dtype(), Dtype::Int64);
    x.contiguous().unwrap().as_slice::<i64>().to_vec()
}

fn positions(x: &Array) -> Vec<[i32; 4]> {
    let data = integers(x);
    let (positions, tail) = data.as_chunks::<4>();
    assert!(tail.is_empty());
    positions
        .iter()
        .map(|&p| p.map(|x| i32::try_from(x).unwrap()))
        .collect()
}

fn fixed_output(
    pipeline: &Pipeline,
    tensors: &Tensors,
    case: &Value,
    stage: &str,
    entry: &Value,
) -> Array {
    let input = |key: &str| {
        let name = entry["inputs"][key].as_str().unwrap();
        let x = &tensors[name];
        check(name, x, &case["stages"][name], "dtype");
        let _ = values(x);
        x
    };
    match stage {
        "text_encoder" => pipeline
            .encode(&ConditioningInput {
                token_ids: integers(input("input_ids"))
                    .into_iter()
                    .map(|i| u32::try_from(i).unwrap())
                    .collect(),
                attention_mask: integers(input("attention_mask"))
                    .into_iter()
                    .map(|i| u32::try_from(i).unwrap())
                    .collect(),
            })
            .unwrap(),
        "vae_decode" => pipeline.decode(input("latent")).unwrap(),
        stage if stage.starts_with("denoiser_") => pipeline
            .predict(DenoiserInput {
                latent: input("hidden_states"),
                conditioning: input("encoder_hidden_states"),
                time: input("model_time"),
                image_positions: &positions(input("img_ids")),
                text_positions: &positions(input("txt_ids")),
            })
            .unwrap(),
        stage if stage.starts_with("scheduler_") => {
            let schedule = Schedule {
                timesteps: values(input("timesteps")),
                sigmas: values(input("sigmas")),
            };
            schedule
                .update(
                    entry["step_index"].as_u64().unwrap() as usize,
                    values(input("time"))[0],
                    input("sample"),
                    input("velocity"),
                )
                .unwrap()
        }
        _ => panic!("unknown teacher-forced stage {stage}"),
    }
}

fn teacher_forced(
    pipeline: &Pipeline,
    tensors: &Tensors,
    case: &Value,
    spec: &Value,
    floor: f64,
    mut compare: impl FnMut(&str, [f64; METRICS.len()]),
) {
    for (stage, entry) in spec.as_object().unwrap() {
        let observed = fixed_output(pipeline, tensors, case, stage, entry);
        let expected = &tensors[entry["expected"].as_str().unwrap()];
        let meta = &case["stages"][stage];
        check(stage, expected, meta, "dtype");
        check(stage, &observed, meta, "dtype");
        let metrics = measure(
            &observed,
            expected,
            meta["channel_axis"].as_u64().unwrap() as usize,
            floor,
        );
        compare(stage, metrics);
    }
}

#[test]
#[ignore = "set RESUT_GPU_TESTS=1; requires the original G3a FLUX handoff"]
fn g3a_reference_acceptance() {
    gpu();
    verify_tokens();
    let artifacts = root().join("artifacts/g3a");
    let manifest = fs::read(artifacts.join("manifest.json"))
        .expect("missing approved artifacts/g3a/manifest.json");
    // Primary and byte-identical tensor replay receipts from G3a's session record.
    let approved_manifests = [
        "7996601d271a67878815cf21d20ccc17ab1d14c7ef2cba6c1d338c466c8b6aba",
        "2f35b67b566b322ca77f7de223eabfa32f5a5b91fe4adbae117e205bc2481264",
    ];
    assert!(
        approved_manifests.contains(&digest(&manifest).as_str()),
        "unrecognized G3a manifest digest"
    );
    let manifest: Value = serde_json::from_slice(&manifest).unwrap();
    let fixture = fixture();
    let frozen: toml::Value =
        toml::from_str(include_str!("../../../docs/validation/tolerances.toml")).unwrap();
    assert_eq!(frozen["status"].as_str(), Some("frozen"));
    assert_eq!(frozen["schema_version"].as_integer(), Some(8));
    let floor = frozen["channel_norm_floor"].as_float().unwrap();
    let teacher_bars = frozen["teacher_forced"][MODEL].as_table().unwrap();
    let teacher_spec = &fixture["teacher_forced"];
    assert_eq!(teacher_bars.len(), teacher_spec.as_object().unwrap().len());
    with_device(Device::gpu(), || {
        allocator::configure_default_budget();
        let pipeline = Pipeline::from_verified_store(&root().join(STORE)).unwrap();
        let mut failures = Vec::new();
        for name in ["pear", "boat", "pitcher"] {
            println!("G3a case {name}");
            let case = &fixture["cases"][name];
            let bf16_path = case["reference_tensor_file"].as_str().unwrap();
            assert_eq!(
                case["reference_tensor_file_sha256"].as_str(),
                manifest["files"][bf16_path]["sha256"].as_str()
            );
            let tensors = checked_load(&artifacts, bf16_path, &manifest);
            let fp32_path = bf16_path.replacen("/bf16/", "/fp32/", 1);
            assert_ne!(bf16_path, fp32_path);
            let witness = checked_load(&artifacts, &fp32_path, &manifest);
            teacher_forced(
                &pipeline,
                &tensors,
                case,
                teacher_spec,
                floor,
                |stage, measured| {
                    let bars = &teacher_bars[stage];
                    assert_eq!(bars["status"].as_str(), Some("frozen"));
                    for (metric, value) in METRICS.into_iter().zip(measured) {
                        let bar = bars[metric].as_float().unwrap();
                        let status = if value > bar {
                            failures.push(format!(
                                "teacher-forced {name}/{stage}/{metric}: {value} > {bar}"
                            ));
                            "FAIL"
                        } else if bar > 0.0 && value >= 0.95 * bar {
                            "borderline"
                        } else {
                            "pass"
                        };
                        println!(
                            "teacher-forced {name}/{stage}/{metric}: {value:.10e} / {bar:.10e} {status}"
                        );
                    }
                },
            );

            let mut observed_stages = 0;
            let mut compare = |stage: &str, x: &Array| {
                let meta = &case["stages"][stage];
                check(stage, x, meta, "dtype");
                check(stage, &witness[stage], meta, "witness_dtype");
                let axis = meta["channel_axis"].as_u64().unwrap() as usize;
                let measured = measure(x, &witness[stage], axis, floor);
                observed_stages += 1;
                for (metric, value) in METRICS.into_iter().zip(measured) {
                    let bar = frozen[MODEL][name][stage][metric].as_float().unwrap();
                    let status = if value > bar {
                        failures.push(format!("{name}/{stage}/{metric}: {value} > {bar}"));
                        "FAIL"
                    } else if value >= 0.95 * bar {
                        "borderline"
                    } else {
                        "pass"
                    };
                    println!("{name}/{stage}/{metric}: {value:.10e} / {bar:.10e} {status}");
                }
            };
            let noise = &tensors["initial_noise"];
            let meta = &case["stages"]["initial_noise"];
            check("initial_noise", noise, meta, "dtype");
            let noise_bytes = noise
                .contiguous()
                .unwrap()
                .as_slice::<bf16>()
                .iter()
                .flat_map(|x| x.to_bits().to_le_bytes())
                .collect::<Vec<_>>();
            assert_eq!(digest(&noise_bytes), meta["sha256"]);
            check(
                "witness initial_noise",
                &witness["initial_noise"],
                meta,
                "witness_dtype",
            );
            assert_eq!(
                values(noise),
                values(&witness["initial_noise"]),
                "{name} witness initial noise"
            );
            let geometry = geometry(case);
            let noise = geometry.noise_from_bytes(&noise_bytes).unwrap();
            assert!(
                noise
                    .as_slice::<bf16>()
                    .iter()
                    .zip(noise_bytes.as_chunks::<2>().0)
                    .all(|(value, bytes)| value.to_bits().to_le_bytes() == *bytes)
            );
            println!("{name}: initial noise bit-exact and shared with FP32 witness");
            let image = pipeline
                .run(
                    case["inputs"]["prompt"].as_str().unwrap(),
                    geometry,
                    case["steps"].as_u64().unwrap() as u16,
                    &noise,
                    |boundary, x| {
                        let (stage, _dtype) = step_key(boundary);
                        if frozen[MODEL][name].get(&stage).is_some() {
                            compare(&stage, x);
                        }
                        Ok(())
                    },
                )
                .unwrap();
            compare("final_image", &image);
            save_image(&image, name);
            assert_eq!(
                observed_stages,
                frozen[MODEL][name].as_table().unwrap().len()
            );
        }
        assert!(
            failures.is_empty(),
            "frozen bars failed:\n{}",
            failures.join("\n")
        );
    });
}

#[test]
fn metrics_use_each_channels_reference_norm_and_linear_quantile() {
    with_device(Device::cpu(), || {
        let target = Array::from_slice(&[1.0_f32, 2.0, 1.0, 2.0], &[1, 2, 2]);
        let observed = Array::from_slice(&[2.0_f32, 2.0, 2.0, 2.0], &[1, 2, 2]);
        let [max, rmse, cosine, max_relative, p99] = measure(&observed, &target, 2, 1e-12);
        assert_eq!(max, 1.0);
        assert!((rmse - 0.5_f64.sqrt()).abs() < 1e-12);
        assert!((cosine - (1.0 - 12.0 / 160.0_f64.sqrt())).abs() < 1e-12);
        assert_eq!(max_relative, 1.0);
        assert!((p99 - 0.99).abs() < 1e-12);
    });
}

#[test]
#[ignore = "set RESUT_GPU_TESTS=1; requires the approved G3a handoff and a BF16 store"]
fn r3_q8_paired_acceptance() {
    paired_acceptance(resut_contracts::QuantizedBits::Int8);
}

#[test]
#[ignore = "set RESUT_GPU_TESTS=1; requires the approved G3a handoff and a 4-bit store"]
fn r3_q4_paired_acceptance() {
    paired_acceptance(resut_contracts::QuantizedBits::Int4);
}

fn paired_acceptance(bits: resut_contracts::QuantizedBits) {
    assert_eq!(std::env::var("RESUT_GPU_TESTS").as_deref(), Ok("1"));
    let artifacts = root().join("artifacts/g3a");
    let raw_manifest = fs::read(artifacts.join("manifest.json")).unwrap();
    assert!(
        [
            "7996601d271a67878815cf21d20ccc17ab1d14c7ef2cba6c1d338c466c8b6aba",
            "2f35b67b566b322ca77f7de223eabfa32f5a5b91fe4adbae117e205bc2481264",
        ]
        .contains(&digest(&raw_manifest).as_str())
    );
    let manifest: Value = serde_json::from_slice(&raw_manifest).unwrap();
    let fixture = fixture();
    let frozen: toml::Value =
        toml::from_str(include_str!("../../../docs/validation/tolerances.toml")).unwrap();
    assert_eq!(frozen["schema_version"].as_integer(), Some(8));
    let floor = frozen["channel_norm_floor"].as_float().unwrap();
    let bars = &frozen["quantized"][bits.tag()][MODEL];
    let q4 = bits == resut_contracts::QuantizedBits::Int4;
    let milestone = r3::milestone(bits);
    let (store_path, images_path) = if q4 {
        ("build/g8c-model-store", "build/g8c-production-images")
    } else {
        ("build/g8b-model-store", "build/g8b-production-images")
    };
    let store = root().join(STORE);
    let packed_store = root()
        .join(store_path)
        .canonicalize()
        .expect("missing converted quantized store");
    let entry = resut_model_store::ReadLease::open(&packed_store).unwrap();
    let profile = &resut_flux::service::PROFILE;
    let (_, converted) = entry
        .inspect(profile.model, profile.revision, true)
        .unwrap();
    assert!(matches!(
        converted.conversion.unwrap().quantization,
        resut_contracts::Quantization::Grouped {
            bits: stored,
            ..
        } if stored == bits
    ));
    with_device(Device::gpu(), || {
        let bf16 = Pipeline::from_verified_store(&store).unwrap();
        let packed = Pipeline::from_verified_affine_store(&packed_store, bits).unwrap();
        let mut failures = Vec::new();
        let hash_tensors = std::env::var("RESUT_G8B_HASH_TENSORS").as_deref() == Ok("1");
        for name in ["pear", "boat", "pitcher"] {
            let case = &fixture["cases"][name];
            let path = case["reference_tensor_file"].as_str().unwrap();
            assert_eq!(
                manifest["files"][path]["sha256"],
                case["reference_tensor_file_sha256"]
            );
            let tensors = checked_load(&artifacts, path, &manifest);
            let geometry = geometry(case);
            let bytes = tensors["initial_noise"]
                .contiguous()
                .unwrap()
                .as_slice::<bf16>()
                .iter()
                .flat_map(|x| x.to_bits().to_le_bytes())
                .collect::<Vec<_>>();
            assert_eq!(digest(&bytes), case["stages"]["initial_noise"]["sha256"]);
            let noise = geometry.noise_from_bytes(&bytes).unwrap();
            let prompt = case["inputs"]["prompt"].as_str().unwrap();
            let steps = case["steps"].as_u64().unwrap() as u16;
            let free = bars["free_running"][name].as_table().unwrap();
            let run = |pipeline: &Pipeline| {
                let mut outputs = Tensors::new();
                let image = pipeline
                    .run(prompt, geometry, steps, &noise, |boundary, value| {
                        let (stage, expected_dtype) = step_key(boundary);
                        if free.contains_key(&stage)
                            || (stage.starts_with("denoiser_")
                                && !stage.starts_with("denoiser_input_"))
                            || stage.starts_with("scheduler_")
                        {
                            assert_eq!(value.dtype(), expected_dtype, "{stage}");
                            value.eval()?;
                            assert!(outputs.insert(stage, value.clone()).is_none());
                        }
                        Ok(())
                    })
                    .unwrap();
                assert!(outputs.insert("final_image".into(), image).is_none());
                outputs
            };
            let baseline = run(&bf16);
            let quantized = run(&packed);
            for (mode, outputs) in [("bf16", &baseline), (bits.tag(), &quantized)] {
                let validate_image = || {
                    r3::image(
                        bits,
                        &root().join(images_path),
                        MODEL,
                        name,
                        mode,
                        &case["inputs"],
                        &outputs["final_image"],
                    )
                };
                if q4 {
                    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(validate_image))
                        .is_err()
                    {
                        failures.push(format!("{MODEL}/{name}/{mode}: R3 image step 1 failed"));
                    }
                } else {
                    validate_image();
                }
            }
            let stages = baseline.keys().collect::<std::collections::BTreeSet<_>>();
            assert_eq!(stages.len(), usize::from(steps) * 2 + 3);
            for stage in stages {
                if hash_tensors {
                    println!(
                        "{milestone} tensor {MODEL}/{name}/free_running/{stage} {} {}",
                        r3::tensor_digest(&baseline[stage]),
                        r3::tensor_digest(&quantized[stage])
                    );
                }
                let ceiling = free
                    .get(stage)
                    .cloned()
                    .unwrap_or_else(|| toml::Value::String("diagnostic".into()));
                let axis = if MODEL == "z-image-turbo" && stage.starts_with("denoiser_") {
                    0
                } else if MODEL == "z-image-turbo" && stage.starts_with("scheduler_") {
                    1
                } else {
                    case["stages"]
                        .get(stage.as_str())
                        .and_then(|meta| meta["channel_axis"].as_u64())
                        .unwrap_or(2) as usize
                };
                r3::compare(
                    r3::Comparison {
                        bits,
                        label: &format!("{MODEL}/{name}/free_running/{stage}"),
                        ceiling: &ceiling,
                        gated: !q4,
                    },
                    &quantized[stage],
                    &baseline[stage],
                    axis,
                    floor,
                    &mut failures,
                );
            }
            for (stage, entry) in fixture["teacher_forced"].as_object().unwrap() {
                let target = entry["expected"].as_str().unwrap();
                let axis = case["stages"][target]["channel_axis"].as_u64().unwrap() as usize;
                let baseline = fixed_output(&bf16, &tensors, case, stage, entry);
                let quantized = fixed_output(&packed, &tensors, case, stage, entry);
                if hash_tensors {
                    println!(
                        "{milestone} tensor {MODEL}/{name}/fixed_inputs/{stage} {} {}",
                        r3::tensor_digest(&baseline),
                        r3::tensor_digest(&quantized)
                    );
                }
                r3::compare(
                    r3::Comparison {
                        bits,
                        label: &format!("{MODEL}/{name}/fixed_inputs/{stage}"),
                        ceiling: &bars["fixed_inputs"][stage],
                        gated: true,
                    },
                    &quantized,
                    &baseline,
                    axis,
                    floor,
                    &mut failures,
                );
            }
        }
        assert!(
            failures.is_empty(),
            "{milestone} acceptance failed:\n{}",
            failures.join("\n")
        );
    });
}
