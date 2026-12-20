#[path = "../../../tests/support/allocator.rs"]
mod allocator;
#[path = "../../../tests/support/reference.rs"]
mod reference;
mod common {
    use sha2::{Digest, Sha256};
    pub fn digest(bytes: impl AsRef<[u8]>) -> String {
        Sha256::digest(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }
}
use common::digest;
use half::bf16;
use mlx_rs::{Array, Device, Dtype, memory, with_device};
use reference::{METRICS, Tensors, checked_load, measure, values};
use resut_contracts::DType;
use resut_flux3::service::{PROFILE, text_allowance};
use resut_flux3::{Boundary, ConditioningInput, Geometry, Pipeline, STEPS, Schedule};
use resut_model_store::{FLUX3, ReadLease};
use serde_json::{Value, json};
use std::{fs, path::Path};

fn check(x: &Array, meta: &Value, key: &str) {
    assert_eq!(json!(x.shape()), meta["shape"]);
    assert_eq!(
        x.dtype(),
        match meta[key].as_str().unwrap() {
            "int64" => Dtype::Int64,
            "float32" => Dtype::Float32,
            "bfloat16" => Dtype::Bfloat16,
            _ => panic!("unknown fixture dtype"),
        }
    );
    let _ = values(x);
}

fn ids(x: &Array) -> Vec<u32> {
    x.as_slice::<i64>()
        .iter()
        .map(|&v| u32::try_from(v).unwrap())
        .collect()
}

fn coords(x: &Array) -> Vec<[f32; 4]> {
    let (rows, tail) = x.as_slice::<f32>().as_chunks::<4>();
    assert!(tail.is_empty());
    rows.to_vec()
}

fn isolated(p: &Pipeline, t: &Tensors, stage: &str, entry: &Value) -> Array {
    let get = |key: &str| &t[entry["inputs"][key].as_str().unwrap()];
    match stage {
        "text_encoder" => p
            .encode(
                &ConditioningInput {
                    token_ids: ids(get("input_ids")),
                    attention_mask: ids(get("attention_mask")),
                    position_ids: ids(get("position_ids")),
                },
                || Ok(()),
            )
            .unwrap(),
        "vae_decode" => p
            .decoder()
            .unwrap()
            .decode(get("latent"), || Ok(()))
            .unwrap(),
        s if s.starts_with("denoiser_") => {
            let d = p
                .denoiser(
                    get("encoder_hidden_states"),
                    &coords(get("txt_ids")),
                    &coords(get("img_ids")),
                )
                .unwrap();
            d.predict(
                get("hidden_states"),
                (
                    get("model_time").as_slice::<bf16>()[0],
                    get("target_time").as_slice::<bf16>()[0],
                ),
                || Ok(()),
            )
            .unwrap()
        }
        s if s.starts_with("scheduler_") => {
            let schedule = Schedule {
                timesteps: values(get("timesteps")).try_into().unwrap(),
                sigmas: values(get("sigmas")).try_into().unwrap(),
                ..Schedule::new(16).unwrap()
            };
            schedule
                .update(
                    entry["step_index"].as_u64().unwrap() as usize,
                    values(get("time"))[0],
                    get("sample"),
                    get("velocity"),
                )
                .unwrap()
        }
        _ => panic!("unknown isolated stage {stage}"),
    }
}

#[test]
#[ignore = "RESUT_GPU_TESTS=1, N3 store and N1 attempt 2 captures"]
fn n1_reference_acceptance() {
    assert_eq!(std::env::var("RESUT_GPU_TESTS").as_deref(), Ok("1"));
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let store = root.join("build/n3-flux3-store").canonicalize().unwrap();
    let artifacts = root.join("artifacts/n1-attempt2").join(FLUX3.pipeline);
    let frozen: toml::Value = toml::from_str(include_str!(
        "../../../docs/validation/tolerances-flux3.toml"
    ))
    .unwrap();
    assert_eq!(frozen["status"].as_str(), Some("frozen"));
    assert_eq!(frozen["schema_version"].as_integer(), Some(1));
    let floor = frozen["channel_norm_floor"].as_float().unwrap();
    let manifest = fs::read(artifacts.join("manifest.json")).unwrap();
    assert_eq!(
        digest(&manifest),
        "fc907a78d6a5598c79c85a32e7924bea24280ab891ecbadab0b719097055bc9b"
    );
    let manifest = json!({"files":serde_json::from_slice::<Value>(&manifest).unwrap()});
    let fixture = fs::read(artifacts.join("fixtures.json")).unwrap();
    assert_eq!(
        digest(&fixture),
        frozen["reference_manifest_sha256"].as_str().unwrap()
    );
    let fixture: Value = serde_json::from_slice(&fixture).unwrap();
    assert_eq!(fixture["environment"]["model_id"], FLUX3.model);
    assert_eq!(fixture["environment"]["revision"], FLUX3.revision);
    assert_eq!(fixture["environment"]["device"], "mps");
    let lease = ReadLease::open(&store).unwrap();
    lease
        .verify_precision(FLUX3.model, FLUX3.revision, None)
        .unwrap();
    let p = Pipeline::from_verified_store(&store).unwrap();
    let mut failures = Vec::new();
    with_device(Device::gpu(), || {
        allocator::configure_default_budget();
        for name in ["pear", "boat", "pitcher", "repairs"] {
            let case = &fixture["cases"][name];
            let request = &case["inputs"];
            let g = Geometry::new(
                request["width"].as_i64().unwrap() as i32,
                request["height"].as_i64().unwrap() as i32,
            )
            .unwrap();
            let input = p.tokenize(request["prompt"].as_str().unwrap()).unwrap();
            let plan = 17_192_561_420_u64
                + PROFILE.activation_bytes(
                    g.columns() as u64 * 16,
                    g.rows() as u64 * 16,
                    DType::Bf16,
                )
                + text_allowance(input.token_ids.len())
                + resut_model_mlx::service::CACHE_BYTES;
            assert!(plan <= 48 << 30);
            memory::reset_peak_memory().unwrap();
            let guard = || {
                assert!(memory::peak_memory().unwrap() as u64 <= plan);
            };
            let path = format!("bf16/{name}/tensors.safetensors");
            assert_eq!(
                case["reference_tensor_file"],
                format!("{}/{path}", FLUX3.pipeline)
            );
            assert_eq!(
                case["reference_tensor_file_sha256"],
                manifest["files"][&path]["sha256"]
            );
            let t = checked_load(&artifacts, &path, &manifest);
            let witness = checked_load(
                &artifacts,
                &format!("fp32/{name}/tensors.safetensors"),
                &manifest,
            );
            let stages = &case["stages"];
            for (key, meta) in stages.as_object().unwrap() {
                check(&t[key], meta, "dtype");
                check(&witness[key], meta, "witness_dtype");
            }
            assert_eq!(case["steps"], STEPS);
            assert_eq!(case["guidance_active"], false);
            assert_eq!(input.token_ids, ids(&t["token_ids"]));
            assert_eq!(input.attention_mask, ids(&t["attention_mask"]));
            assert_eq!(input.position_ids, ids(&t["position_ids"]));
            assert_eq!(input.text_positions(), coords(&t["text_positions"]));
            assert_eq!(g.image_positions(), coords(&t["image_positions"]));
            let sch = Schedule::new(16).unwrap();
            assert_eq!(sch.sigmas.as_slice(), values(&t["sigmas"]));
            assert_eq!(sch.timesteps.as_slice(), values(&t["timesteps"]));
            for i in [0, 4, 8, 12, 15] {
                assert_eq!(
                    values(&t[&format!("scheduler_time_{i:02}")]),
                    [sch.timesteps[i]]
                );
                let (source, target) = sch.model_times[i];
                assert_eq!(
                    t[&format!("model_time_{i:02}")].as_slice::<bf16>(),
                    &[source]
                );
                assert_eq!(
                    t[&format!("target_time_{i:02}")].as_slice::<bf16>(),
                    &[target]
                );
            }
            let unpacked = p.decoder().unwrap().unpack(&t["scheduler_15"], g).unwrap();
            assert_eq!(values(&unpacked), values(&t["vae_input"]));
            let noise = &t["initial_noise"];
            assert_eq!(
                noise.as_slice::<bf16>(),
                g.noise(request["seed"].as_u64().unwrap())
            );
            assert_eq!(values(noise), values(&witness["initial_noise"]));
            let axis = |stage: &str| stages[stage]["channel_axis"].as_u64().unwrap() as usize;
            let teacher = fixture["teacher_forced"].as_object().unwrap();
            assert_eq!(teacher.len(), 12);
            for (stage, entry) in teacher {
                let x = isolated(&p, &t, stage, entry);
                check(&x, &stages[stage], "dtype");
                let target = &t[entry["expected"].as_str().unwrap()];
                if stage.starts_with("scheduler_") {
                    assert_eq!(values(&x), values(target));
                }
                for (metric, v) in METRICS
                    .into_iter()
                    .zip(measure(&x, target, axis(stage), floor))
                {
                    println!("isolated {name} {stage} {metric} {v:e}");
                }
                guard();
            }
            let bars = frozen[FLUX3.pipeline][name].as_table().unwrap();
            let mut observed = std::collections::BTreeSet::new();
            let mut compare = |stage: &str, x: &Array| {
                guard();
                let Some(limits) = bars.get(stage) else {
                    let _ = values(x);
                    return;
                };
                check(x, &stages[stage], "dtype");
                assert!(observed.insert(stage.to_owned()));
                for (metric, v) in
                    METRICS
                        .into_iter()
                        .zip(measure(x, &witness[stage], axis(stage), floor))
                {
                    let bar = limits[metric].as_float().unwrap();
                    println!(
                        "trajectory {name} {stage} {metric} {v:e} {bar:e} {:.8}",
                        v / bar
                    );
                    if v > bar {
                        failures.push(format!("{name}/{stage}/{metric} {v} > {bar}"));
                    }
                }
            };
            let mut steps = 0;
            let image = p
                .run(&input, g, noise, |event| {
                    match event {
                        Boundary::Checkpoint => guard(),
                        Boundary::TextEncoder(x) => compare("text_encoder", x),
                        Boundary::Denoiser(i, x) => {
                            assert_eq!(i, steps);
                            compare(&format!("denoiser_{i:02}"), x)
                        }
                        Boundary::Scheduler(i, x) => {
                            assert_eq!(i, steps);
                            steps += 1;
                            compare(&format!("scheduler_{i:02}"), x)
                        }
                        Boundary::VaeDecode(x) => compare("vae_decode", x),
                    }
                    Ok(())
                })
                .unwrap();
            assert_eq!(steps, 16);
            compare("final_image", &image);
            assert_eq!(observed.len(), 13);
            assert_eq!(bars.len(), 13);
            let pixels = values(&image);
            assert!(pixels.iter().all(|v| (0.0..=1.0).contains(v)));
            assert!(pixels.iter().any(|v| *v != pixels[0]));
            fs::write(
                root.join(format!("build/n4-{name}.png")),
                resut_model_mlx::encode_with_rounding(
                    g.columns() as u32 * 16,
                    g.rows() as u32 * 16,
                    &pixels,
                    f32::round_ties_even,
                )
                .unwrap(),
            )
            .unwrap();
            println!("peak {name} {} plan {plan}", memory::peak_memory().unwrap());
        }
    });
    assert!(failures.is_empty(), "{failures:#?}");
}
