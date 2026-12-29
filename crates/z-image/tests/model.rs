#[path = "../../../tests/support/allocator.rs"]
mod allocator;
mod common;
#[path = "../../../tests/support/model_cache.rs"]
mod model_cache;
#[path = "../../../tests/support/r3.rs"]
mod r3;
#[path = "../../../tests/support/reference.rs"]
mod reference;

use std::fs;

use mlx_rs::{Array, Device, Dtype, with_device};
use resut_model_store::Z_IMAGE;
use resut_z_image::{
    Boundary, ConditioningInput, DenoiserInput, PRECISION, Pipeline, PromptTokenizer, Schedule,
    decoder_input,
};
use serde_json::Value;

use common::{digest, exact_schedule, fixture, floats_bytes, geometry, root};
use reference::{METRICS, Tensors, checked_load, measure, values};

const MODEL: &str = "z-image-turbo";

fn load_cached_bf16() -> Pipeline {
    let temp = model_cache::private_root(&root());
    let store = temp.path();
    let weights = model_cache::weights(store, &Z_IMAGE);
    model_cache::require(
        &Z_IMAGE,
        resut_z_image::service::load(Some(weights), store, None, || Ok(())),
    )
}

fn check(name: &str, x: &Array, meta: &Value) {
    let shape: Vec<_> = meta["shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap() as i32)
        .collect();
    let dtype = match meta["dtype"].as_str().unwrap() {
        "bfloat16" => Dtype::Bfloat16,
        "float32" => Dtype::Float32,
        "bool" => Dtype::Bool,
        "int64" => Dtype::Int64,
        other => panic!("unexpected fixture dtype {other}"),
    };
    assert_eq!(x.shape(), shape, "{name} shape");
    assert_eq!(x.dtype(), dtype, "{name} dtype");
}

fn verify_tokens(tokenizer: &PromptTokenizer, case: &Value, tensors: &Tensors) {
    let encoded = tokenizer
        .encode(case["inputs"]["prompt"].as_str().unwrap())
        .unwrap();
    let ids: Vec<_> = encoded.token_ids.into_iter().map(i64::from).collect();
    let mask = encoded.attention_mask;
    for (name, bytes) in [
        (
            "token_ids",
            ids.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
        ),
        (
            "attention_mask",
            mask.iter().map(|&x| u8::from(x)).collect(),
        ),
    ] {
        check(name, &tensors[name], &case["stages"][name]);
        assert_eq!(digest(bytes), case["stages"][name]["sha256"], "{name}");
    }
    assert_eq!(ids, tensors["token_ids"].as_slice::<i64>());
    assert_eq!(mask, tensors["attention_mask"].as_slice::<bool>());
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
        check(name, x, &case["stages"][name]);
        x
    };
    match stage {
        "text_encoder" => pipeline.encode(&ConditioningInput {
            token_ids: input("input_ids")
                .as_slice::<i64>()
                .iter()
                .map(|&id| u32::try_from(id).unwrap())
                .collect(),
            attention_mask: input("attention_mask").as_slice::<bool>().to_vec(),
        }),
        "vae_decode" => pipeline.decode(input("latent")),
        stage if stage.starts_with("denoiser_") => pipeline.predict(DenoiserInput {
            latent: input("hidden_states"),
            conditioning: input("encoder_hidden_states"),
            time: input("model_time"),
        }),
        stage if stage.starts_with("scheduler_") => {
            let schedule = Schedule {
                timesteps: values(input("timesteps")),
                sigmas: values(input("sigmas")),
            };
            schedule.update(
                entry["step_index"].as_u64().unwrap() as usize,
                values(input("time"))[0],
                input("sample"),
                input("velocity"),
            )
        }
        _ => panic!("unknown teacher-forced stage {stage}"),
    }
    .unwrap_or_else(|e| panic!("teacher-forced {stage}: {e}"))
}

fn teacher_forced(
    pipeline: &Pipeline,
    tensors: &Tensors,
    case: &Value,
    spec: &Value,
    floor: f64,
    mut compare: impl FnMut(&str, [f64; METRICS.len()]),
) -> Array {
    let mut first_prediction = None;
    for (stage, entry) in spec.as_object().unwrap() {
        let observed = fixed_output(pipeline, tensors, case, stage, entry);
        let target = entry["expected"].as_str().unwrap();
        let meta = &case["stages"][target];
        check(stage, &observed, meta);
        check(stage, &tensors[target], meta);
        let axis = meta["channel_axis"].as_u64().unwrap() as usize;
        compare(stage, measure(&observed, &tensors[target], axis, floor));

        if stage == "denoiser_00" {
            first_prediction = Some(observed.clone());
            // Feed the teacher-forced prediction into the first solver update
            // to see how its deviation propagates with reference conditioning.
            let schedule = Schedule {
                timesteps: values(&tensors["timesteps"]),
                sigmas: values(&tensors["sigmas"]),
            };
            let velocity = observed
                .squeeze_axes(&[1])
                .unwrap()
                .expand_dims(0)
                .unwrap()
                .as_dtype(Dtype::Float32)
                .unwrap()
                .negative()
                .unwrap();
            let sample = &tensors["scheduler_input_00"];
            let result = schedule
                .update(0, schedule.timesteps[0], sample, &velocity)
                .unwrap();
            let measured = measure(&result, &tensors["scheduler_00"], 1, floor);
            for (metric, value) in METRICS.into_iter().zip(measured) {
                println!("reference-conditioned scheduler_00/{metric}: {value:.14e}");
            }
        }
    }
    first_prediction.expect("fixture includes the initial denoiser call")
}

fn assert_exact(actual: &Array, expected: &Array, label: &str) {
    assert_eq!(actual.dtype(), expected.dtype(), "{label} dtype");
    assert_eq!(actual.shape(), expected.shape(), "{label} shape");
    // All finite BF16 bit patterns, including signed zeros, survive widening.
    assert!(
        floats_bytes(&values(actual)) == floats_bytes(&values(expected)),
        "{label} words"
    );
}

fn audit_first_prediction(
    pipeline: &Pipeline,
    name: &str,
    reference: &Tensors,
    caption: &Array,
    trajectory: &Array,
    teacher: &Array,
    floor: f64,
) {
    let captured = &reference["denoiser_input_encoder_hidden_states_00"];
    let valid = reference["attention_mask"]
        .as_slice::<bool>()
        .iter()
        .filter(|&&v| v)
        .count();
    assert_eq!(caption.shape(), &[valid as i32, 2560]);
    assert_exact(
        captured,
        &reference["text_encoder"],
        "captured first caption",
    );
    assert_eq!(caption.shape(), captured.shape());
    assert_eq!(caption.dtype(), captured.dtype());
    let differing = values(caption)
        .into_iter()
        .zip(values(captured))
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();

    let replay = pipeline
        .predict(DenoiserInput {
            latent: &reference["denoiser_input_hidden_states_00"],
            conditioning: caption,
            time: &reference["model_time_00"],
        })
        .unwrap();
    assert_exact(
        &replay,
        trajectory,
        "first trajectory prediction with Engine caption replay",
    );

    let target = &reference["denoiser_00"];
    let mut teacher_error_sq = 0.0;
    let mut caption_delta_sq = 0.0;
    let mut cross = 0.0;
    for ((a, b), r) in values(trajectory)
        .into_iter()
        .zip(values(teacher))
        .zip(values(target))
    {
        let (a, b, r) = (f64::from(a), f64::from(b), f64::from(r));
        let teacher_error = b - r;
        let caption_delta = a - b;
        teacher_error_sq += teacher_error * teacher_error;
        caption_delta_sq += caption_delta * caption_delta;
        cross += 2.0 * teacher_error * caption_delta;
    }
    let effect = measure(trajectory, teacher, 0, floor);
    println!("step zero {name}: valid caption {valid}, differing caption words {differing}");
    println!(
        "step zero {name}: same-caption replay bit-exact; caption-only output RMSE={:.14e}",
        effect[1]
    );
    println!(
        "step zero {name}: teacher error squared={teacher_error_sq:.14e}, caption delta squared={caption_delta_sq:.14e}, cross term={cross:.14e}"
    );
}

fn stage_key(boundary: Boundary) -> (String, Dtype) {
    match boundary {
        Boundary::TextEncoder => ("text_encoder".into(), PRECISION.text_encoder),
        Boundary::DenoiserFrame(i) => (
            format!("denoiser_input_hidden_states_{i:02}"),
            PRECISION.denoiser,
        ),
        Boundary::DenoiserTime(i) => (format!("model_time_{i:02}"), Dtype::Float32),
        Boundary::Denoiser(i) => (format!("denoiser_{i:02}"), PRECISION.denoiser),
        Boundary::Scheduler(i) => (format!("scheduler_{i:02}"), PRECISION.scheduler),
        Boundary::VaeInput => ("vae_input".into(), PRECISION.vae),
        Boundary::VaeDecode => ("vae_decode".into(), PRECISION.vae),
    }
}

#[test]
#[ignore = "set RESUT_GPU_TESTS=1; requires the G3a Z-Image handoff and complete cached pin"]
fn g3a_reference_acceptance() {
    assert_eq!(std::env::var("RESUT_GPU_TESTS").as_deref(), Ok("1"));
    let artifacts = root().join("artifacts/g3a");
    let manifest =
        fs::read(artifacts.join("manifest.json")).expect("missing approved G3a manifest");
    assert!(
        [
            "7996601d271a67878815cf21d20ccc17ab1d14c7ef2cba6c1d338c466c8b6aba",
            "2f35b67b566b322ca77f7de223eabfa32f5a5b91fe4adbae117e205bc2481264",
        ]
        .contains(&digest(&manifest).as_str()),
        "unrecognized G3a manifest digest"
    );
    let manifest: Value = serde_json::from_slice(&manifest).unwrap();
    let frozen: toml::Value =
        toml::from_str(include_str!("../../../docs/validation/tolerances.toml")).unwrap();
    assert_eq!(frozen["status"].as_str(), Some("frozen"));
    assert_eq!(frozen["schema_version"].as_integer(), Some(8));
    let profile = &frozen["reference_profiles"][MODEL];
    for key in ["text_encoder", "transformer", "vae"] {
        assert_eq!(profile[key].as_str(), Some("bfloat16"));
    }
    let floor = frozen["channel_norm_floor"].as_float().unwrap();
    let teacher_bars = frozen["teacher_forced"][MODEL].as_table().unwrap();
    let fixture = fixture();
    let teacher_spec = &fixture["teacher_forced"];
    assert_eq!(teacher_bars.len(), teacher_spec.as_object().unwrap().len());

    with_device(Device::gpu(), || {
        allocator::configure_default_budget();
        let pipeline = load_cached_bf16();
        let tokenizer_path = model_cache::snapshot(&Z_IMAGE).join(Z_IMAGE.tokenizer);
        let tokenizer = model_cache::require(&Z_IMAGE, PromptTokenizer::load(&tokenizer_path));
        let mut failures = Vec::new();

        for name in ["pear", "boat", "pitcher"] {
            println!("G3a Z-Image case {name}");
            let case = &fixture["cases"][name];
            let bf16_path = case["reference_tensor_file"].as_str().unwrap();
            assert!(bf16_path.starts_with("z-image-turbo/bf16/"));
            assert_eq!(
                case["reference_tensor_file_sha256"].as_str(),
                manifest["files"][bf16_path]["sha256"].as_str()
            );
            let reference = checked_load(&artifacts, bf16_path, &manifest);
            let fp32_path = bf16_path.replacen("/bf16/", "/fp32/", 1);
            let witness = checked_load(&artifacts, &fp32_path, &manifest);
            let geometry = geometry(case);
            let steps = case["steps"].as_u64().unwrap() as u16;
            let schedule = Schedule::new(steps).unwrap();
            verify_tokens(&tokenizer, case, &reference);
            exact_schedule(case, &schedule);
            for (stage, actual) in [
                ("timesteps", &schedule.timesteps),
                ("sigmas", &schedule.sigmas),
            ] {
                check(stage, &reference[stage], &case["stages"][stage]);
                assert_eq!(
                    floats_bytes(actual),
                    floats_bytes(&values(&reference[stage]))
                );
            }
            let noise_stage = &case["stages"]["initial_noise"];
            check("initial_noise", &reference["initial_noise"], noise_stage);
            check("witness noise", &witness["initial_noise"], noise_stage);
            let bytes = floats_bytes(&values(&reference["initial_noise"]));
            assert_eq!(digest(&bytes), noise_stage["sha256"]);
            assert_eq!(bytes, floats_bytes(&values(&witness["initial_noise"])));
            if let Some(file) = noise_stage["file"].as_str() {
                assert_eq!(
                    bytes,
                    fs::read(root().join("tests/fixtures/reference").join(file)).unwrap()
                );
            }
            let noise = geometry.noise_from_bytes(&bytes).unwrap();
            assert_eq!(floats_bytes(noise.as_slice()), bytes);
            let vae_input = decoder_input(&reference["scheduler_08"]).unwrap();
            check("decoder input", &vae_input, &case["stages"]["vae_input"]);
            assert_exact(
                &vae_input,
                &reference["vae_input"],
                "decoder input from recorded final sample",
            );
            println!("{name}: decoder input from recorded final sample bit-exact");
            let velocity = reference["denoiser_00"]
                .squeeze_axes(&[1])
                .unwrap()
                .expand_dims(0)
                .unwrap()
                .as_dtype(Dtype::Float32)
                .unwrap()
                .negative()
                .unwrap();
            assert_eq!(
                floats_bytes(&values(&velocity)),
                floats_bytes(&values(&reference["velocity_00"]))
            );
            println!("{name}: tokens, boolean mask, initial noise and schedule bit-exact");

            let first_teacher_prediction = teacher_forced(
                &pipeline,
                &reference,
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
                            "teacher-forced {name}/{stage}/{metric}: {value:.14e} / {bar:.14e} {status}"
                        );
                    }
                },
            );

            let bars = frozen[MODEL][name].as_table().unwrap();
            let mut observed = 0;
            let mut diagnostics = 0;
            let mut compare = |stage: &str, x: &Array| {
                let meta = &case["stages"][stage];
                check(stage, x, meta);
                check(stage, &reference[stage], meta);
                let axis = meta["channel_axis"].as_u64().unwrap() as usize;
                let measured = measure(x, &reference[stage], axis, floor);
                let limit = &bars[stage];
                let gating = limit
                    .get("gating")
                    .and_then(toml::Value::as_bool)
                    .unwrap_or(true);
                assert_eq!(gating, stage != "denoiser_08");
                if gating {
                    observed += 1;
                } else {
                    diagnostics += 1;
                }
                for (metric, value) in METRICS.into_iter().zip(measured) {
                    let bar = limit[metric].as_float().unwrap();
                    let status = if !gating {
                        "non-gating"
                    } else if value > bar {
                        failures.push(format!("{name}/{stage}/{metric}: {value} > {bar}"));
                        "FAIL"
                    } else if value >= 0.95 * bar {
                        "borderline"
                    } else {
                        "pass"
                    };
                    println!("{name}/{stage}/{metric}: {value:.14e} / {bar:.14e} {status}");
                }
            };

            let mut trajectory_caption = None;
            let image = pipeline
                .run(
                    case["inputs"]["prompt"].as_str().unwrap(),
                    geometry,
                    steps,
                    &noise,
                    |boundary, x| {
                        let (stage, dtype) = stage_key(boundary);
                        assert_eq!(x.dtype(), dtype, "{stage}");
                        match boundary {
                            Boundary::TextEncoder => trajectory_caption = Some(x.clone()),
                            Boundary::DenoiserFrame(0) | Boundary::DenoiserTime(0) => {
                                check(&stage, x, &case["stages"][&stage]);
                                assert_exact(x, &reference[&stage], &stage);
                            }
                            Boundary::Denoiser(0) => audit_first_prediction(
                                &pipeline,
                                name,
                                &reference,
                                trajectory_caption.as_ref().unwrap(),
                                x,
                                &first_teacher_prediction,
                                floor,
                            ),
                            _ => {}
                        }
                        if bars.contains_key(&stage) {
                            compare(&stage, x);
                        }
                        if stage == "vae_input" {
                            let measured = measure(x, &reference["vae_input"], 1, floor);
                            println!("{name}/vae_input diagnostic: {measured:?}");
                        }
                        Ok(())
                    },
                )
                .unwrap_or_else(|e| panic!("{name} trajectory: {e}"));
            compare("final_image", &image);
            let pixels = values(&image);
            assert!(pixels.iter().all(|v| (0.0..=1.0).contains(v)));
            let (rgb, tail) = pixels.as_chunks::<3>();
            assert!(tail.is_empty() && rgb.iter().any(|pixel| *pixel != rgb[0]));
            let mut ppm =
                format!("P6\n{} {}\n255\n", image.shape()[2], image.shape()[1]).into_bytes();
            ppm.extend(pixels.iter().map(|x| (255.0 * x).round() as u8));
            fs::write(root().join(format!("build/g6b-zimage-{name}.ppm")), ppm).unwrap();
            assert_eq!(observed + diagnostics, bars.len());
            assert_eq!(diagnostics, 1);
        }

        println!(
            "Z-Image peak MLX bytes: {}",
            mlx_rs::memory::peak_memory().unwrap()
        );
        assert!(
            failures.is_empty(),
            "frozen bars failed:\n{}",
            failures.join("\n")
        );
    });
}

#[test]
#[ignore = "set RESUT_GPU_TESTS=1; requires the G3a handoff, cached BF16 pin and packed U8 store"]
fn r3_q8_paired_acceptance() {
    paired_acceptance(resut_contracts::QuantizedBits::Int8);
}

#[test]
#[ignore = "set RESUT_GPU_TESTS=1; requires the G3a handoff, cached BF16 pin and packed U4 store"]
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
    let packed_store = root()
        .join(store_path)
        .canonicalize()
        .expect("missing converted quantized store");
    let entry = resut_model_store::ReadLease::open(&packed_store).unwrap();
    let profile = &resut_z_image::service::PROFILE;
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
        let bf16 = load_cached_bf16();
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
            let bytes = floats_bytes(&values(&tensors["initial_noise"]));
            assert_eq!(digest(&bytes), case["stages"]["initial_noise"]["sha256"]);
            let noise = geometry.noise_from_bytes(&bytes).unwrap();
            let prompt = case["inputs"]["prompt"].as_str().unwrap();
            let steps = case["steps"].as_u64().unwrap() as u16;
            let free = bars["free_running"][name].as_table().unwrap();
            let run = |pipeline: &Pipeline| {
                let mut outputs = Tensors::new();
                let mut previous = None;
                let image = pipeline
                    .run(prompt, geometry, steps, &noise, |boundary, value| {
                        if let Boundary::Scheduler(step) = boundary {
                            match step {
                                7 => previous = Some(value.clone()),
                                8 => assert_exact(
                                    value,
                                    previous.as_ref().unwrap(),
                                    "last Euler update",
                                ),
                                _ => {}
                            }
                        }
                        let (stage, expected_dtype) = stage_key(boundary);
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
                let axis = if stage.starts_with("denoiser_") {
                    0
                } else if stage.starts_with("scheduler_") {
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
