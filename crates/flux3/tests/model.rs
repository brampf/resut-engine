#[path = "../../../tests/support/allocator.rs"]
mod allocator;
#[path = "../../../tests/support/fp32_products.rs"]
mod fp32_products;
#[path = "../../../tests/support/model_cache.rs"]
mod model_cache;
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
use mlx_rs::{Array, Device, Dtype, memory};
use reference::{METRICS, Tensors, checked_load, measure, values};
use resut_contracts::DType;
use resut_flux3::service::{PROFILE, text_allowance};
use resut_flux3::{Boundary, ConditioningInput, Geometry, Pipeline, STEPS, Schedule};
use resut_model_mlx::precision::{Fp32Products, with_fp32_products};
use resut_model_store::FLUX3;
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

fn isolated(p: &Pipeline, witness: &Tensors, stage: &str, entry: &Value) -> Array {
    let get = |key: &str| &witness[entry["inputs"][key].as_str().unwrap()];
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
                    || Ok(()),
                )
                .unwrap();
            d.predict(
                get("hidden_states"),
                (
                    get("model_time").as_slice::<f32>()[0],
                    get("target_time").as_slice::<f32>()[0],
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
#[ignore = "RESUT_GPU_TESTS=1, complete cached FLUX 3 pin and N1 attempt 2 captures"]
fn n1_reference_acceptance() {
    replay(None);
}

#[test]
#[ignore = "RESUT_GPU_TESTS=1, complete cached FLUX 3 pin and N1 attempt 2 captures"]
fn n1_reference_acceptance_accelerated() {
    replay(Some(Fp32Products::Accelerated));
}

#[test]
#[ignore = "RESUT_GPU_TESTS=1, complete cached FLUX 3 pin and N1 attempt 2 captures"]
fn n1_reference_acceptance_exact() {
    replay(Some(Fp32Products::Exact));
}

fn replay(override_products: Option<Fp32Products>) {
    assert_eq!(std::env::var("RESUT_GPU_TESTS").as_deref(), Ok("1"));
    let cases = ["pear", "boat", "pitcher", "repairs"];
    let only = std::env::var("RESUT_FLUX3_CASE").ok();
    assert!(only.as_deref().is_none_or(|name| cases.contains(&name)));
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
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
    let temp = model_cache::private_root(&root);
    let store = temp.path();
    let weights = model_cache::weights(store, &FLUX3);
    let p = model_cache::require(
        &FLUX3,
        resut_flux3::service::load(Some(weights), store, None, || Ok(())),
    );
    let mut failures = Vec::new();
    for name in cases
        .into_iter()
        .filter(|name| only.as_deref().is_none_or(|only| only == *name))
    {
        let case = &fixture["cases"][name];
        let request = &case["inputs"];
        let width = request["width"].as_u64().unwrap();
        let height = request["height"].as_u64().unwrap();
        let g = Geometry::new(
            i32::try_from(width).unwrap(),
            i32::try_from(height).unwrap(),
        )
        .unwrap();
        let products = override_products.unwrap_or_else(|| PROFILE.fp32_products(width, height));
        let variant = match products {
            Fp32Products::Accelerated => "accelerated",
            Fp32Products::Exact => "exact",
        };
        println!("FP32 product path for {name}: {variant}");
        with_fp32_products(Device::gpu(), products, || {
            allocator::configure_default_budget();
            if matches!(products, Fp32Products::Exact) {
                let (input, output) = fp32_products::identity_product(Dtype::Float32);
                assert_eq!(input, output);
            }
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
            // Keep checking both frozen captures. Replay the FP32 witness
            // for both isolation and free-running comparisons.
            let primary = checked_load(&artifacts, &path, &manifest);
            let witness = checked_load(
                &artifacts,
                &format!("fp32/{name}/tensors.safetensors"),
                &manifest,
            );
            let stages = &case["stages"];
            for (key, meta) in stages.as_object().unwrap() {
                check(&primary[key], meta, "dtype");
                check(&witness[key], meta, "witness_dtype");
            }
            assert_eq!(case["steps"], STEPS);
            assert_eq!(case["guidance_active"], false);
            assert_eq!(input.token_ids, ids(&witness["token_ids"]));
            assert_eq!(input.attention_mask, ids(&witness["attention_mask"]));
            assert_eq!(input.position_ids, ids(&witness["position_ids"]));
            assert_eq!(input.text_positions(), coords(&witness["text_positions"]));
            assert_eq!(g.image_positions(), coords(&witness["image_positions"]));
            let sch = Schedule::new(16).unwrap();
            assert_eq!(sch.sigmas.as_slice(), values(&witness["sigmas"]));
            assert_eq!(sch.timesteps.as_slice(), values(&witness["timesteps"]));
            for i in [0, 4, 8, 12, 15] {
                assert_eq!(
                    values(&witness[&format!("scheduler_time_{i:02}")]),
                    [sch.timesteps[i]]
                );
                let (source, target) = sch.model_times[i];
                assert_eq!(
                    witness[&format!("model_time_{i:02}")].as_slice::<f32>(),
                    &[source]
                );
                assert_eq!(
                    witness[&format!("target_time_{i:02}")].as_slice::<f32>(),
                    &[target]
                );
            }
            let unpacked = p
                .decoder()
                .unwrap()
                .unpack(&witness["scheduler_15"], g)
                .unwrap();
            assert_eq!(values(&unpacked), values(&witness["vae_input"]));
            let noise = g.initial_sample(request["seed"].as_u64().unwrap()).unwrap();
            assert_eq!(values(&noise), values(&primary["initial_noise"]));
            assert_eq!(values(&noise), values(&witness["initial_noise"]));
            let axis = |stage: &str| stages[stage]["channel_axis"].as_u64().unwrap() as usize;
            let teacher = fixture["teacher_forced"].as_object().unwrap();
            assert_eq!(teacher.len(), 12);
            for (stage, entry) in teacher {
                let x = isolated(&p, &witness, stage, entry);
                check(&x, &stages[stage], "witness_dtype");
                let target = &witness[entry["expected"].as_str().unwrap()];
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
                check(x, &stages[stage], "witness_dtype");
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
                .run(&input, g, &noise, |event| {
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
                root.join(format!("build/p6-flux3-{variant}-{name}.png")),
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
        });
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
