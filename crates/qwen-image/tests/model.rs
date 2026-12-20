//! Q1 evidence replay. The proposal is diagnostic and has no acceptance authority.
#[path = "../../../tests/support/allocator.rs"]
mod allocator;
#[path = "../../../tests/support/reference.rs"]
pub mod reference;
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
use reference::{METRICS, Tensors, checked_load, distances, values};
use resut_contracts::DType;
use resut_model_store::{QWEN_IMAGE, ReadLease};
use resut_qwen_image::{Boundary, ConditioningInput, Geometry, Pipeline, STEPS, Schedule, service};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

const CASES: [&str; 5] = ["pear", "boat", "pitcher", "repairs", "native"];
const SELECTED: [usize; 5] = [0, 10, 20, 30, 39];

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

struct Evidence {
    dir: PathBuf,
    manifest: Value,
    fixtures: Value,
    proposal: Value,
}

impl Evidence {
    fn open() -> Self {
        let dir = repo()
            .join("artifacts/q1-reference")
            .join(QWEN_IMAGE.pipeline);
        let bytes = fs::read(dir.join("manifest.json"))
            .expect("copy the complete Q1 summary and three passes first");
        println!("Q1 manifest SHA-256 {}", digest(&bytes));
        let manifest: Value = serde_json::from_slice(&bytes).unwrap();
        let files = manifest.get("files").unwrap_or(&manifest);
        let read = |name: &str| {
            let bytes = fs::read(dir.join(name)).unwrap();
            assert_eq!(files[name]["bytes"], bytes.len(), "{name}");
            assert_eq!(files[name]["sha256"], digest(&bytes), "{name}");
            serde_json::from_slice::<Value>(&bytes).unwrap()
        };
        let fixtures = read("fixtures.json");
        let proposal = read("proposal.json");
        assert_eq!(fixtures["environment"]["model_id"], QWEN_IMAGE.model);
        assert_eq!(fixtures["environment"]["revision"], QWEN_IMAGE.revision);
        let inputs: Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/reference/qwen-image-2.1-inputs.json"
        ))
        .unwrap();
        for name in CASES {
            let case = &fixtures["cases"][name];
            for key in ["width", "height", "seed", "prompt"] {
                assert_eq!(
                    case["inputs"][key], inputs["cases"][name]["inputs"][key],
                    "{name} {key}"
                );
            }
            assert_eq!(case["steps"], STEPS);
            assert_eq!(case["guidance_active"], false);
            let path = format!("bf16/{name}/tensors.safetensors");
            assert_eq!(
                case["reference_tensor_file"],
                format!("{}/{path}", QWEN_IMAGE.pipeline)
            );
            assert_eq!(case["reference_tensor_file_sha256"], files[&path]["sha256"]);
            for stage in stages() {
                let _ = limits(&proposal, name, &stage);
                assert!(case["stages"][&stage].is_object(), "{name} {stage}");
            }
        }
        Self {
            dir,
            manifest: json!({"files":files}),
            fixtures,
            proposal,
        }
    }

    fn load(&self, name: &str, pass: &str) -> Tensors {
        let path = format!("{pass}/{name}/tensors.safetensors");
        let data = checked_load(&self.dir, &path, &self.manifest);
        for stage in stages() {
            let x = &data[&stage];
            assert_eq!(
                json!(x.shape()),
                self.fixtures["cases"][name]["stages"][&stage]["shape"]
            );
            assert_eq!(
                x.dtype(),
                if pass == "fp32" {
                    Dtype::Float32
                } else {
                    dtype(&stage)
                }
            );
            let _ = values(x);
        }
        data
    }
}

fn stages() -> Vec<String> {
    let mut keys = vec![
        "text_encoder".into(),
        "vae_decode".into(),
        "final_image".into(),
    ];
    for i in SELECTED {
        keys.push(format!("denoiser_{i:02}"));
        keys.push(format!("scheduler_{i:02}"));
    }
    keys
}
fn dtype(stage: &str) -> Dtype {
    if matches!(stage, "vae_decode" | "final_image") {
        Dtype::Float32
    } else {
        Dtype::Bfloat16
    }
}

// Locate a single case/stage metric table, independent of the summary's
// enclosing metadata. Never use another stage's numbers or pool cases.
fn limits(proposal: &Value, name: &str, stage: &str) -> [f64; 5] {
    fn visit<'a>(node: &'a Value, path: &[&str], hits: &mut Vec<&'a Value>) {
        if path.is_empty() && METRICS.iter().all(|m| node[*m].is_number()) {
            hits.push(node);
        } else if let Some(map) = node.as_object() {
            for (key, value) in map {
                let rest = if path.first() == Some(&key.as_str()) {
                    &path[1..]
                } else {
                    path
                };
                visit(value, rest, hits);
            }
        }
    }
    let mut hits = Vec::new();
    visit(proposal, &[name, stage], &mut hits);
    assert_eq!(hits.len(), 1, "expected one proposal for {name}/{stage}");
    METRICS.map(|m| {
        let v = hits[0][m].as_f64().unwrap();
        assert!(v.is_finite() && v >= 0.);
        v
    })
}

struct Report<'a> {
    name: &'a str,
    proposal: &'a Value,
    comparisons: usize,
    above: usize,
}
impl Report<'_> {
    fn compare(&mut self, mode: &str, stage: &str, x: &Array, target: &Array) {
        assert_eq!(x.dtype(), dtype(stage), "{stage}");
        let axis = if stage == "vae_decode" {
            1
        } else {
            x.shape().len() - 1
        };
        let distances = distances(x, target, axis, 1e-12, Some(1e-12));
        let bars = limits(self.proposal, self.name, stage);
        for ((metric, value), bar) in METRICS.into_iter().zip(distances).zip(bars) {
            assert!(value.is_finite());
            self.comparisons += 1;
            self.above += usize::from(value > bar);
            println!(
                "{mode} {} {stage} {metric} observed={value:e} proposal={bar:e} {}",
                self.name,
                if value <= bar { "PASS" } else { "FAIL" }
            );
        }
    }
}

fn recorded<'a>(data: &'a Tensors, entry: &Value, key: &str) -> &'a Array {
    &data[entry["inputs"][key]
        .as_str()
        .unwrap_or_else(|| panic!("missing {key} in {entry}"))]
}

fn verify_inputs(
    data: &Tensors,
    teacher: &Value,
    input: &ConditioningInput,
    g: Geometry,
    noise: &Array,
) {
    let sch = Schedule::new(g);
    let text = &teacher["text_encoder"];
    for (key, expected) in [
        ("input_ids", input.token_ids().to_vec()),
        ("attention_mask", input.attention_mask()),
        ("position_ids", input.position_ids()),
    ] {
        assert_eq!(recorded(data, text, key).as_slice::<i64>(), expected);
    }
    assert_eq!(
        data["initial_noise"].as_slice::<bf16>(),
        noise.as_slice::<bf16>()
    );
    let coords = input.joint_positions(g);
    for i in SELECTED {
        let d = &teacher[format!("denoiser_{i:02}")];
        let s = &teacher[format!("scheduler_{i:02}")];
        assert_eq!(s["step_index"], i);
        let get = |key| recorded(data, s, key);
        assert_eq!(get("timesteps").as_slice::<f32>(), sch.timesteps);
        assert_eq!(get("sigmas").as_slice::<f32>(), sch.sigmas);
        assert_eq!(get("time").as_slice::<f32>(), [sch.timesteps[i]]);
        assert_eq!(
            get("velocity").as_slice::<bf16>(),
            data[&format!("denoiser_{i:02}")].as_slice::<bf16>()
        );
        assert_eq!(
            recorded(data, d, "model_time").as_slice::<bf16>(),
            [sch.model_times[i]]
        );
        let args: Vec<_> = d["inputs"]
            .as_object()
            .unwrap()
            .values()
            .filter_map(|v| v.as_str().and_then(|k| data.get(k)))
            .collect();
        for expected in [get("sample"), &data["text_encoder"]] {
            assert!(
                args.iter().any(|a| a.shape() == expected.shape()
                    && a.as_slice::<bf16>() == expected.as_slice::<bf16>()),
                "denoiser {i} input"
            );
        }
        assert!(
            args.iter()
                .any(|a| a.dtype() == Dtype::Int64 && a.as_slice::<i64>() == coords.as_flattened()),
            "joint positions"
        );
        let slots = input.slot_mask(g);
        assert!(
            args.iter()
                .any(|a| a.dtype() == Dtype::Bool && a.as_slice::<bool>() == slots),
            "image slots"
        );
        if i == 0 {
            assert_eq!(get("sample").as_slice::<bf16>(), noise.as_slice::<bf16>());
        }
    }
}

fn isolated(
    p: &Pipeline,
    input: &ConditioningInput,
    g: Geometry,
    data: &Tensors,
    teacher: &Value,
    report: &mut Report<'_>,
) {
    let text = p.encode(input, || Ok(())).unwrap();
    report.compare("teacher", "text_encoder", &text, &data["text_encoder"]);
    let sch = Schedule::new(g);
    {
        let d = p
            .denoiser(&data["text_encoder"], input, g, || Ok(()))
            .unwrap();
        for i in SELECTED {
            let key = format!("denoiser_{i:02}");
            let time = recorded(data, &teacher[&key], "model_time").as_slice::<bf16>()[0];
            let update = format!("scheduler_{i:02}");
            let sample = recorded(data, &teacher[&update], "sample");
            let v = d.predict(sample, time, || Ok(())).unwrap();
            report.compare("teacher", &key, &v, &data[&key]);
            let velocity = recorded(data, &teacher[&update], "velocity");
            let next = sch.update(i, sample, velocity).unwrap();
            report.compare("teacher", &update, &next, &data[&update]);
        }
    }
    let decoder = p.decoder(|| Ok(())).unwrap();
    let latent = recorded(data, &teacher["vae_decode"], "latent");
    assert_eq!(
        values(&decoder.unpack(&data["scheduler_39"], g).unwrap()),
        values(latent)
    );
    let raw = decoder.decode(latent, || Ok(())).unwrap();
    report.compare("teacher", "vae_decode", &raw, &data["vae_decode"]);
}

fn fingerprint(x: &Array) -> String {
    // Widening BF16 is injective for finite values, including signed zeros.
    let bytes: Vec<_> = values(x).into_iter().flat_map(f32::to_le_bytes).collect();
    digest(bytes)
}

#[test]
#[ignore = "read-only Q1 captures, CPU only, no weights"]
fn q1_evidence() {
    let e = Evidence::open();
    let inputs: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/reference/qwen-image-2.1-inputs.json"
    ))
    .unwrap();
    with_device(Device::cpu(), || {
        for name in CASES {
            let case = &inputs["cases"][name];
            let r = &case["inputs"];
            let g = Geometry::new(
                r["width"].as_i64().unwrap() as i32,
                r["height"].as_i64().unwrap() as i32,
            )
            .unwrap();
            let ids: Vec<u32> = serde_json::from_value(case["token_ids"].clone()).unwrap();
            let input = ConditioningInput::from_token_ids(&ids).unwrap();
            let noise = g.initial_sample(r["seed"].as_u64().unwrap());
            let primary = e.load(name, "bf16");
            let teacher = &e.fixtures["teacher_forced"];
            verify_inputs(&primary, teacher, &input, g, &noise);
            let latent = recorded(&primary, &teacher["vae_decode"], "latent");
            assert_eq!(
                latent.shape(),
                &[1, 64, 1, g.rows() as i32, g.columns() as i32]
            );
            assert_eq!(latent.dtype(), Dtype::Float32);
            let repeat = e.load(name, "repeat");
            for stage in stages() {
                let same = fingerprint(&primary[&stage]) == fingerprint(&repeat[&stage]);
                println!("reference repeat {name} {stage} identical={same}");
            }
            let witness = e.load(name, "fp32");
            assert_eq!(values(&witness["initial_noise"]), values(&noise));
        }
    });
}

#[test]
#[ignore = "RESUT_GPU_TESTS=1, complete cached Qwen pin and Q1 summary"]
fn q1_reference() {
    assert_eq!(std::env::var("RESUT_GPU_TESTS").as_deref(), Ok("1"));
    assert_eq!(std::env::var("MLX_ENABLE_TF32").as_deref(), Ok("0"));
    let e = Evidence::open();
    let out = repo().join("build/q3");
    fs::create_dir_all(&out).unwrap();
    let store = out.join("store");
    let lease = ReadLease::configured(&store, &out.join("receipts")).unwrap();
    let cache = lease
        .verify_precision(QWEN_IMAGE.model, QWEN_IMAGE.revision, None)
        .unwrap();
    assert!(cache.is_some());
    let p = service::load(cache, &store, None, || Ok(())).unwrap();
    let teacher = &e.fixtures["teacher_forced"];
    let mut above = 0;
    with_device(Device::gpu(), || {
        allocator::configure_default_budget();
        for name in CASES {
            let r = &e.fixtures["cases"][name]["inputs"];
            let (w, h) = (r["width"].as_u64().unwrap(), r["height"].as_u64().unwrap());
            let g = Geometry::new(w as i32, h as i32).unwrap();
            let input = p.tokenize(r["prompt"].as_str().unwrap()).unwrap();
            let noise = g.initial_sample(r["seed"].as_u64().unwrap());
            let primary = e.load(name, "bf16");
            let witness = e.load(name, "fp32");
            verify_inputs(&primary, teacher, &input, g, &noise);
            assert_eq!(values(&witness["initial_noise"]), values(&noise));
            let plan = 30_379_334_224
                + service::PROFILE.activation_bytes(w, h, DType::Bf16)
                + service::text_allowance(input.retained())
                + resut_model_mlx::service::CACHE_BYTES;
            assert!(plan <= 48 << 30);
            memory::reset_peak_memory().unwrap();
            let mut report = Report {
                name,
                proposal: &e.proposal,
                comparisons: 0,
                above: 0,
            };
            isolated(&p, &input, g, &primary, teacher, &mut report);
            let mut first = BTreeMap::new();
            for run in 0..2 {
                let mut seen = BTreeMap::new();
                let mut record = |key: &str, x: &Array| {
                    assert_eq!(x.dtype(), dtype(key));
                    assert!(seen.insert(key.to_owned(), fingerprint(x)).is_none());
                    if run == 0 && stages().iter().any(|s| s == key) {
                        report.compare("trajectory", key, x, &witness[key]);
                        // The thirteenth primary boundary is the whole request
                        // from the same realized noise, not another VAE replay.
                        if key == "final_image" {
                            report.compare("teacher", key, x, &primary[key]);
                        }
                    }
                };
                let mut steps = 0;
                let image = p
                    .run(&input, g, &noise, |event| {
                        match event {
                            Boundary::Checkpoint => (),
                            Boundary::TextEncoder(x) => record("text_encoder", x),
                            Boundary::Denoiser(i, x) => {
                                assert_eq!(i, steps);
                                record(&format!("denoiser_{i:02}"), x)
                            }
                            Boundary::Scheduler(i, x) => {
                                assert_eq!(i, steps);
                                record(&format!("scheduler_{i:02}"), x);
                                steps += 1;
                            }
                            Boundary::VaeDecode(x) => record("vae_decode", x),
                        }
                        Ok(())
                    })
                    .unwrap();
                assert_eq!(steps, STEPS);
                record("final_image", &image);
                let pixels = values(&image);
                assert!(pixels.iter().all(|x| (0.0..=1.0).contains(x)));
                assert!(pixels.iter().any(|&v| v != pixels[0]));
                let png = resut_model_mlx::encode_with_rounding(
                    w as u32,
                    h as u32,
                    &pixels,
                    f32::round_ties_even,
                )
                .unwrap();
                seen.insert("png".into(), digest(&png));
                assert_eq!(seen.len(), 2 * STEPS + 4);
                if run == 0 {
                    fs::write(out.join(format!("{name}.png")), png).unwrap();
                    first = seen;
                } else {
                    assert_eq!(seen, first, "nondeterministic {name}");
                    println!("repeat {name} PASS png={}", seen["png"]);
                }
                let peak = memory::peak_memory().unwrap() as u64;
                println!("{name} run={run} peak={peak} plan={plan}");
                assert!(peak <= plan);
            }
            assert_eq!(report.comparisons, 2 * 13 * METRICS.len());
            above += report.above;
        }
    });
    println!("650 provisional comparisons, {above} above proposal. No frozen limits.");
}

#[test]
fn proposal_lookup_preserves_case_stage_and_zero_limits() {
    let row = json!({"max_absolute":0.0,"rmse":1.0,"cosine_distance":2.0,"max_channel_relative_l2":3.0,"p99_channel_relative_l2":4.0});
    let table = json!({"cases":{"pear":{"stages":{"scheduler_39":row,"scheduler_30":row}},"boat":{"scheduler_39":row}}});
    assert_eq!(limits(&table, "pear", "scheduler_39"), [0., 1., 2., 3., 4.]);
    assert_eq!(stages().len(), 13);
}

#[test]
fn proposal_metrics_keep_the_cosine_floor_and_rgba_channel_axis() {
    with_device(Device::cpu(), || {
        let zero = Array::from_slice(&[0f32; 8], &[1, 4, 1, 2]);
        let x = Array::from_slice(&[3f32, 4., 0., 0., 0., 0., 0., 0.], &[1, 4, 1, 2]);
        assert_eq!(distances(&zero, &zero, 1, 1e-12, Some(1e-12)), [0.; 5]);
        let d = distances(&x, &zero, 1, 1e-12, Some(1e-12));
        assert_eq!(&d[..4], &[4., (25f64 / 8.).sqrt(), 1., 5e12]);
        assert!((d[4] - 4.85e12).abs() < 0.01);
    });
}
