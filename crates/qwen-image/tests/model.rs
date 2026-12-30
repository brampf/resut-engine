//! Q1 replay enforces [frozen trajectory limits](../../../docs/validation/tolerances-qwen.toml).
//! T2 gates isolated BF16 stages and reports the BF16 free trajectory.
#[path = "../../../tests/support/fp32_products.rs"]
mod fp32_products;
pub mod support;
#[path = "support/turbo.rs"]
mod turbo;
use half::bf16;
use mlx_rs::{Array, Device, Dtype, memory, with_device};
use reference::{METRICS, Tensors, checked_load, distances, values};
use resut_model_store::{Bundle, QWEN_IMAGE, QWEN_IMAGE_TURBO, ReadLease};
use resut_qwen_image::turbo::service as turbo_service;
use resut_qwen_image::{Boundary, ConditioningInput, Geometry, Pipeline, STEPS, Schedule, service};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    io::{self, Write},
    path::PathBuf,
};
use support::{allocator, checked_bytes, common::digest, reference, repo};

const CASES: [&str; 5] = ["pear", "boat", "pitcher", "repairs", "native"];
const BASE_INPUTS: &str =
    include_str!("../../../tests/fixtures/reference/qwen-image-2.1-inputs.json");

#[derive(Clone, Copy, PartialEq, Eq)]
enum Variant {
    Base,
    Turbo,
}

impl Variant {
    fn bundle(self) -> &'static Bundle {
        match self {
            Self::Base => &QWEN_IMAGE,
            Self::Turbo => &QWEN_IMAGE_TURBO,
        }
    }

    fn selected(self) -> &'static [usize] {
        match self {
            Self::Base => &[0, 10, 20, 30, 39],
            Self::Turbo => &[0, 1, 2, 3, 4, 5, 6, 7],
        }
    }

    fn steps(self) -> usize {
        match self {
            Self::Base => STEPS,
            Self::Turbo => resut_qwen_image::TURBO_STEPS,
        }
    }

    fn schedule(self, g: Geometry) -> Schedule {
        match self {
            Self::Base => Schedule::new(g),
            Self::Turbo => Schedule::turbo(),
        }
    }

    fn stages(self) -> Vec<String> {
        let mut keys = vec![
            "text_encoder".into(),
            "vae_decode".into(),
            "final_image".into(),
        ];
        for i in self.selected() {
            keys.push(format!("denoiser_{i:02}"));
            keys.push(format!("scheduler_{i:02}"));
        }
        keys
    }
}

struct Evidence {
    variant: Variant,
    dir: PathBuf,
    manifest: Value,
    fixtures: Value,
    proposal: Value,
    measurements: Value,
    frozen: Option<toml::Value>,
}

impl Evidence {
    fn open(variant: Variant, cases: &[&str]) -> Self {
        let bundle = variant.bundle();
        let (dir, files) = match variant {
            Variant::Base => support::manifest(),
            Variant::Turbo => support::turbo_manifest(),
        };
        let read =
            |name| serde_json::from_slice::<Value>(&checked_bytes(&dir, &files, name)).unwrap();
        let fixtures = read("fixtures.json");
        let proposal = read("proposal.json");
        assert_eq!(proposal["teacher_forced"], "pending");
        assert_eq!(proposal["status"], "proposed");
        assert_eq!(proposal["model"], bundle.pipeline);
        let measurements = match variant {
            Variant::Base => Value::Null,
            Variant::Turbo => read("measurements.json"),
        };
        let (inputs, frozen) = match variant {
            Variant::Base => {
                let frozen = frozen_limits();
                assert_eq!(
                    files["proposal.json"]["sha256"],
                    frozen["proposal_sha256"].as_str().unwrap()
                );
                check_proposal(&frozen, &proposal);
                (BASE_INPUTS, Some(frozen))
            }
            Variant::Turbo => {
                turbo::validate_summary(&files, &fixtures, &measurements, &proposal);
                (turbo::INPUTS, None)
            }
        };
        assert_eq!(
            fixtures["environment"]["language_sdpa"],
            "bfloat16_explicit_causal_mask"
        );
        assert_eq!(fixtures["environment"]["model_id"], bundle.model);
        assert_eq!(fixtures["environment"]["revision"], bundle.revision);
        let inputs: Value = serde_json::from_str(inputs).unwrap();
        for &name in cases {
            let case = &fixtures["cases"][name];
            for key in ["width", "height", "seed", "prompt"] {
                assert_eq!(
                    case["inputs"][key], inputs["cases"][name]["inputs"][key],
                    "{name} {key}"
                );
            }
            assert_eq!(case["steps"], variant.steps());
            assert_eq!(case["guidance_active"], false);
            let path = format!("bf16/{name}/tensors.safetensors");
            assert_eq!(
                case["reference_tensor_file"],
                format!("{}/{path}", bundle.pipeline)
            );
            assert_eq!(case["reference_tensor_file_sha256"], files[&path]["sha256"]);
            for stage in variant.stages() {
                assert!(case["stages"][&stage].is_object(), "{name} {stage}");
            }
        }
        Self {
            variant,
            dir,
            manifest: json!({"files":files}),
            fixtures,
            proposal,
            measurements,
            frozen,
        }
    }

    fn load(&self, name: &str, pass: &str) -> Tensors {
        let path = format!("{pass}/{name}/tensors.safetensors");
        let data = checked_load(&self.dir, &path, &self.manifest);
        for stage in self.variant.stages() {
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

fn dtype(stage: &str) -> Dtype {
    if matches!(stage, "vae_decode" | "final_image") {
        Dtype::Float32
    } else {
        Dtype::Bfloat16
    }
}

fn frozen_limits() -> toml::Value {
    let frozen: toml::Value = toml::from_str(include_str!(
        "../../../docs/validation/tolerances-qwen.toml"
    ))
    .unwrap();
    assert_eq!(frozen["status"].as_str(), Some("frozen"));
    assert_eq!(frozen["schema_version"].as_integer(), Some(1));
    assert_eq!(frozen["model"].as_str(), Some(QWEN_IMAGE.model));
    assert_eq!(frozen["revision"].as_str(), Some(QWEN_IMAGE.revision));
    assert_eq!(
        frozen["reference_manifest_sha256"].as_str(),
        Some(support::MANIFEST_SHA256)
    );
    assert_eq!(frozen["channel_norm_floor"].as_float(), Some(1e-12));
    assert_eq!(frozen["teacher_forced"].as_str(), Some("pending"));

    let limits = &frozen[QWEN_IMAGE.pipeline];
    assert_eq!(limits.as_table().unwrap().len(), CASES.len());
    let stages = Variant::Base.stages();
    for name in CASES {
        assert_eq!(limits[name].as_table().unwrap().len(), stages.len());
        for stage in &stages {
            let row = &limits[name][stage];
            assert_eq!(row.as_table().unwrap().len(), METRICS.len());
            for metric in METRICS {
                let v = row[metric].as_float().unwrap();
                assert!(v.is_finite() && v >= 0., "{name}/{stage}/{metric}");
            }
        }
    }

    // Schema 1 authorizes exactly one exception, tied to an existing ceiling.
    let exceptions = frozen["exceptions"].as_array().unwrap();
    assert_eq!(exceptions.len(), 1);
    let e = &exceptions[0];
    let [name, stage, metric] = ["case", "stage", "metric"].map(|key| e[key].as_str().unwrap());
    let limit = limits[name][stage][metric].as_float().unwrap();
    let accepted = e["accepted_observed"].as_float().unwrap();
    assert!(accepted.is_finite() && accepted > limit);
    frozen
}

fn check_proposal(frozen: &toml::Value, proposal: &Value) {
    for name in CASES {
        for stage in Variant::Base.stages() {
            for metric in METRICS {
                let limit = frozen[QWEN_IMAGE.pipeline][name][&stage][metric]
                    .as_float()
                    .unwrap();
                let proposed = proposal["trajectory"][name][&stage][metric]
                    .as_f64()
                    .unwrap();
                // Only the two decimal parsers may differ by one ULP.
                assert!(
                    proposed.is_finite() && limit.to_bits().abs_diff(proposed.to_bits()) <= 1,
                    "{name}/{stage}/{metric} frozen={limit:e} proposed={proposed:e}"
                );
            }
        }
    }
}

enum Mode {
    Teacher,
    Trajectory,
}

enum Limits<'a> {
    Frozen(&'a toml::Value, &'static str),
    Turbo {
        proposal: &'a Value,
        measurements: &'a Value,
        gate: &'a support::turbo_gate::Limits,
    },
}

struct Report<'a> {
    name: &'a str,
    limits: Limits<'a>,
    teacher: usize,
    trajectory: usize,
    exceptions: usize,
    failures: usize,
    above_proposal: usize,
}
impl<'a> Report<'a> {
    fn new(name: &'a str, limits: Limits<'a>) -> Self {
        Self {
            name,
            limits,
            teacher: 0,
            trajectory: 0,
            exceptions: 0,
            failures: 0,
            above_proposal: 0,
        }
    }

    fn trajectory_metric(&mut self, stage: &str, metric: &str, value: f64) {
        let name = self.name;
        self.trajectory += 1;
        let (frozen, pipeline) = match self.limits {
            Limits::Frozen(frozen, pipeline) => (frozen, pipeline),
            Limits::Turbo { proposal, .. } => {
                let limit = proposal["trajectory"][name][stage][metric]
                    .as_f64()
                    .unwrap();
                let status = if value <= limit {
                    "WITHIN"
                } else {
                    self.above_proposal += 1;
                    "EXCEEDS"
                };
                println!(
                    "trajectory proposed {name} {stage} {metric} observed={value:e} limit={limit:e} {status}"
                );
                return;
            }
        };
        let limit = frozen[pipeline][name][stage][metric].as_float().unwrap();
        let accepted = frozen
            .get("exceptions")
            .and_then(toml::Value::as_array)
            .into_iter()
            .flatten()
            .find(|e| {
                e["case"].as_str() == Some(name)
                    && e["stage"].as_str() == Some(stage)
                    && e["metric"].as_str() == Some(metric)
            })
            .map(|e| e["accepted_observed"].as_float().unwrap());
        print!("trajectory {name} {stage} {metric} observed={value:e} limit={limit:e} ");
        if value <= limit {
            println!("PASS");
        } else if let Some(accepted) = accepted.filter(|&ceiling| value <= ceiling) {
            self.exceptions += 1;
            println!("accepted_observed={accepted:e} EXCEPTION");
        } else {
            self.failures += 1;
            println!("FAIL");
        }
    }

    fn finish(&self, runs: usize) {
        if matches!(self.limits, Limits::Turbo { .. }) {
            println!(
                "case={} isolated_bf16_gate={} comparisons={} exceptions={} failures={} bf16_free_comparisons={} above_historical_proposal={} free_runs={runs}",
                self.name,
                if self.failures == 0 { "PASS" } else { "FAIL" },
                self.teacher - METRICS.len(),
                self.exceptions,
                self.failures,
                self.trajectory,
                self.above_proposal
            );
            io::stdout().flush().unwrap();
            assert_eq!(
                self.failures, 0,
                "{} failed isolated BF16 comparisons",
                self.name
            );
            return;
        }
        println!(
            "case={} comparisons={} teacher_pending={} trajectory_frozen={} exceptions={} failures={} free_runs={runs}",
            self.name,
            self.teacher + self.trajectory,
            self.teacher,
            self.trajectory,
            self.exceptions,
            self.failures
        );
        io::stdout().flush().unwrap();
        assert_eq!(
            self.failures, 0,
            "{} failed trajectory comparisons",
            self.name
        );
    }

    fn compare(&mut self, mode: Mode, stage: &str, x: &Array, target: &Array) {
        assert_eq!(x.dtype(), dtype(stage), "{stage}");
        let axis = if stage == "vae_decode" {
            1
        } else {
            x.shape().len() - 1
        };
        let floor = match self.limits {
            Limits::Frozen(frozen, _) => frozen["channel_norm_floor"].as_float().unwrap(),
            Limits::Turbo { proposal, .. } => proposal["channel_norm_floor"].as_f64().unwrap(),
        };
        let distances = distances(x, target, axis, floor, Some(floor));
        assert!(distances.iter().all(|x| x.is_finite()));
        let name = self.name;
        match mode {
            Mode::Teacher => {
                for (metric, value) in METRICS.into_iter().zip(distances) {
                    self.teacher += 1;
                    if let Limits::Turbo {
                        measurements, gate, ..
                    } = self.limits
                    {
                        if stage == "final_image" {
                            println!(
                                "teacher {name} {stage} {metric} observed={value:e} report_only"
                            );
                        } else {
                            use support::turbo_gate::Verdict;
                            let baseline = measurements["cases"][name]["metrics"][stage]["witness"]
                                [metric]
                                .as_f64()
                                .unwrap();
                            let (limit, verdict) =
                                gate.isolated(name, stage, metric, value, baseline);
                            self.exceptions += usize::from(verdict == Verdict::Exception);
                            self.failures += usize::from(verdict == Verdict::Fail);
                            println!(
                                "teacher {name} {stage} {metric} observed={value:e} limit={limit:e} {verdict:?}"
                            );
                        }
                    } else {
                        println!(
                            "teacher {name} {stage} {metric} observed={value:e} limit=pending"
                        );
                    }
                }
            }
            Mode::Trajectory => {
                for (metric, value) in METRICS.into_iter().zip(distances) {
                    self.trajectory_metric(stage, metric, value);
                }
            }
        }
        io::stdout().flush().unwrap();
    }
}

fn recorded<'a>(data: &'a Tensors, entry: &Value, key: &str) -> &'a Array {
    &data[entry["inputs"][key]
        .as_str()
        .unwrap_or_else(|| panic!("missing {key} in {entry}"))]
}

fn verify_inputs(
    variant: Variant,
    data: &Tensors,
    teacher: &Value,
    input: &ConditioningInput,
    g: Geometry,
    noise: &Array,
) {
    let sch = variant.schedule(g);
    let text = &teacher["text_encoder"];
    for (key, expected) in [
        ("input_ids", input.token_ids().to_vec()),
        ("attention_mask", input.attention_mask()),
        ("position_ids", input.position_ids()),
    ] {
        assert_eq!(recorded(data, text, key).as_slice::<i64>(), expected);
    }
    let same = |actual: &Array, expected: &Array, label: &str| match variant {
        Variant::Base => assert_eq!(actual.as_slice::<bf16>(), expected.as_slice::<bf16>()),
        Variant::Turbo => turbo::assert_tensor_bits(actual, expected, label),
    };
    same(&data["initial_noise"], noise, "initial_noise");
    let coords = input.joint_positions(g);
    for &i in variant.selected() {
        let d = &teacher[format!("denoiser_{i:02}")];
        let s = &teacher[format!("scheduler_{i:02}")];
        assert_eq!(s["step_index"], i);
        let get = |key| recorded(data, s, key);
        assert_eq!(get("timesteps").as_slice::<f32>(), sch.timesteps);
        assert_eq!(get("sigmas").as_slice::<f32>(), sch.sigmas);
        assert_eq!(get("time").as_slice::<f32>(), [sch.timesteps[i]]);
        same(
            get("velocity"),
            &data[&format!("denoiser_{i:02}")],
            "velocity",
        );
        let time = recorded(data, d, "model_time");
        if variant == Variant::Turbo {
            assert_eq!(time.shape(), &[1]);
            assert_eq!(time.dtype(), noise.dtype());
        }
        if noise.dtype() == Dtype::Float32 {
            assert_eq!(time.as_slice::<f32>(), [sch.timesteps[i] / 1000.]);
        } else {
            assert_eq!(time.as_slice::<bf16>(), [sch.model_times[i]]);
        }
        let arg = |key| recorded(data, d, key);
        same(arg("hidden_states"), get("sample"), "denoiser input");
        same(
            arg("encoder_hidden_states"),
            &data["text_encoder"],
            "conditioning",
        );
        assert_eq!(arg("positions").as_slice::<i64>(), coords.as_flattened());
        assert_eq!(arg("img_mask").as_slice::<bool>(), input.slot_mask(g));
        assert_eq!(
            arg("img_shapes").as_slice::<i64>(),
            [1, g.rows() as i64, g.columns() as i64]
        );
        if i == 0 {
            same(get("sample"), noise, "step 0 sample");
        } else if variant == Variant::Turbo {
            same(
                get("sample"),
                &data[&format!("scheduler_{:02}", i - 1)],
                "previous update",
            );
        }
    }
}

fn isolated(
    variant: Variant,
    p: &Pipeline,
    input: &ConditioningInput,
    g: Geometry,
    data: &Tensors,
    teacher: &Value,
    report: &mut Report<'_>,
) {
    let text = p.encode(input, || Ok(())).unwrap();
    report.compare(Mode::Teacher, "text_encoder", &text, &data["text_encoder"]);
    let sch = variant.schedule(g);
    {
        let d = p
            .denoiser(&data["text_encoder"], input, g, || Ok(()))
            .unwrap();
        for &i in variant.selected() {
            let key = format!("denoiser_{i:02}");
            let time = recorded(data, &teacher[&key], "model_time").as_slice::<bf16>()[0];
            let update = format!("scheduler_{i:02}");
            let sample = recorded(data, &teacher[&update], "sample");
            let v = d.predict(sample, time, || Ok(())).unwrap();
            report.compare(Mode::Teacher, &key, &v, &data[&key]);
            let velocity = recorded(data, &teacher[&update], "velocity");
            let next = sch.update(i, sample, velocity).unwrap();
            report.compare(Mode::Teacher, &update, &next, &data[&update]);
        }
    }
    let decoder = p.decoder(|| Ok(())).unwrap();
    let latent = recorded(data, &teacher["vae_decode"], "latent");
    assert_eq!(
        values(
            &decoder
                .unpack(&data[&format!("scheduler_{:02}", variant.steps() - 1)], g)
                .unwrap()
        ),
        values(latent)
    );
    let raw = decoder.decode(latent, || Ok(())).unwrap();
    report.compare(Mode::Teacher, "vae_decode", &raw, &data["vae_decode"]);
}

fn fingerprint(x: &Array) -> String {
    // Widening BF16 is injective for finite values, including signed zeros.
    let bytes: Vec<_> = values(x).into_iter().flat_map(f32::to_le_bytes).collect();
    digest(bytes)
}

// The served scheduler is BF16. Check the FP32 witness separately with
// ordinary scalar arithmetic, using each pass's own sample and velocity.
fn verify_updates(
    variant: Variant,
    name: &str,
    pass: &str,
    data: &Tensors,
    teacher: &Value,
    g: Geometry,
) {
    let sch = variant.schedule(g);
    for &i in variant.selected() {
        let stage = format!("scheduler_{i:02}");
        let entry = &teacher[&stage];
        let get = |key| recorded(data, entry, key);
        assert_eq!(entry["step_index"], i);
        assert_eq!(get("sigmas").as_slice::<f32>(), sch.sigmas);
        let (x, v) = (get("sample"), get("velocity"));
        let expected = entry["expected"].as_str().unwrap();
        if variant == Variant::Turbo {
            assert_eq!(expected, stage);
        }
        let target = &data[expected];
        assert_eq!(x.shape(), target.shape());
        assert_eq!(v.shape(), target.shape());
        let mismatches = if pass == "fp32" {
            let delta = sch.sigmas[i + 1] - sch.sigmas[i];
            x.as_slice::<f32>()
                .iter()
                .zip(v.as_slice::<f32>())
                .zip(target.as_slice::<f32>())
                .filter(|&((&sample, &velocity), &expected)| {
                    (sample + delta * velocity).to_bits() != expected.to_bits()
                })
                .count()
        } else {
            let next = sch.update(i, x, v).unwrap();
            next.as_slice::<bf16>()
                .iter()
                .zip(target.as_slice::<bf16>())
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count()
        };
        println!("CPU {name} {pass} {stage} bit_mismatches={mismatches}");
        assert_eq!(mismatches, 0, "{name} {pass} {stage}");
    }
}

#[test]
#[ignore = "read-only Q1 captures, CPU only, no weights"]
fn q1_evidence() {
    let variant = Variant::Base;
    let e = Evidence::open(variant, &CASES);
    let inputs: Value = serde_json::from_str(BASE_INPUTS).unwrap();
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
            verify_inputs(variant, &primary, teacher, &input, g, &noise);
            verify_updates(variant, name, "bf16", &primary, teacher, g);
            let latent = recorded(&primary, &teacher["vae_decode"], "latent");
            assert_eq!(
                latent.shape(),
                &[1, 64, 1, g.rows() as i32, g.columns() as i32]
            );
            assert_eq!(latent.dtype(), Dtype::Float32);
            let repeat = e.load(name, "repeat");
            verify_updates(variant, name, "repeat", &repeat, teacher, g);
            for stage in Variant::Base.stages() {
                let same = fingerprint(&primary[&stage]) == fingerprint(&repeat[&stage]);
                println!("reference repeat {name} {stage} identical={same}");
                assert!(same, "{name} {stage} reference repeat differs");
            }
            let witness = e.load(name, "fp32");
            verify_updates(variant, name, "fp32", &witness, teacher, g);
            assert_eq!(values(&witness["initial_noise"]), values(&noise));
        }
    });
}

#[test]
#[ignore = "read-only T2 captures, CPU only, no weights"]
fn t2_evidence() {
    turbo::verify_evidence();
}

fn run_count(name: &str, repeat_native: Option<&str>) -> Result<usize, &'static str> {
    if !CASES.contains(&name) {
        return Err("RESUT_QWEN_CASE must be one of pear, boat, pitcher, repairs, native");
    }
    match repeat_native {
        None | Some("0") if name == "native" => Ok(1),
        None | Some("0" | "1") => Ok(2),
        _ => Err("RESUT_QWEN_REPEAT_NATIVE must be unset, 0 or 1"),
    }
}

#[test]
#[ignore = "RESUT_GPU_TESTS=1, one RESUT_QWEN_CASE, complete cached Qwen pin and Q1 summary"]
fn q1_reference() {
    gpu_reference(Variant::Base);
}

#[test]
#[ignore = "RESUT_GPU_TESTS=1, one RESUT_QWEN_CASE, complete cached Turbo pin and T2 summary"]
fn t2_reference() {
    gpu_reference(Variant::Turbo);
}

fn gpu_reference(variant: Variant) {
    let name = std::env::var("RESUT_QWEN_CASE").expect("set RESUT_QWEN_CASE to exactly one case");
    let name = name.as_str();
    let repeat = match variant {
        Variant::Base => std::env::var("RESUT_QWEN_REPEAT_NATIVE").ok(),
        Variant::Turbo => None,
    };
    let runs = run_count(name, repeat.as_deref()).unwrap();
    assert_eq!(std::env::var("RESUT_GPU_TESTS").as_deref(), Ok("1"));
    println!("case={name} free_runs={runs}");
    let e = Evidence::open(variant, &[name]);
    let bundle = variant.bundle();
    let (output, profile) = match variant {
        Variant::Base => ("build/q3", service::PROFILE),
        Variant::Turbo => ("build/t2", turbo_service::PROFILE),
    };
    let out = repo().join(output);
    fs::create_dir_all(&out).unwrap();
    let store = out.join("store");
    let lease = ReadLease::configured(&store, &out.join("receipts")).unwrap();
    let cache = lease.verify_weights(bundle.model, bundle.revision).unwrap();
    assert!(cache.is_some());
    let p = match variant {
        Variant::Base => service::load(cache, &store, || Ok(())),
        Variant::Turbo => turbo_service::load(cache, &store, || Ok(())),
    }
    .unwrap();
    let teacher = &e.fixtures["teacher_forced"];
    with_device(Device::gpu(), || {
        let (input, output) = fp32_products::identity_product(Dtype::Float32);
        assert_eq!(input, output);
        allocator::configure_default_budget();
        let r = &e.fixtures["cases"][name]["inputs"];
        let (w, h) = (r["width"].as_u64().unwrap(), r["height"].as_u64().unwrap());
        let g = Geometry::new(w as i32, h as i32).unwrap();
        let input = p.tokenize(r["prompt"].as_str().unwrap()).unwrap();
        let noise = g.initial_sample(r["seed"].as_u64().unwrap());
        let primary = e.load(name, "bf16");
        let witness = e.load(name, "fp32");
        verify_inputs(variant, &primary, teacher, &input, g, &noise);
        assert_eq!(values(&witness["initial_noise"]), values(&noise));
        let plan = 30_379_334_224
            + profile.activation_bytes(w, h)
            + service::text_allowance(input.retained())
            + resut_model_mlx::service::CACHE_BYTES;
        assert!(plan <= 48 << 30);
        memory::reset_peak_memory().unwrap();
        let turbo_gate = (variant == Variant::Turbo).then(support::turbo_gate::Limits::load);
        let limits = match &e.frozen {
            Some(frozen) => Limits::Frozen(frozen, bundle.pipeline),
            None => Limits::Turbo {
                proposal: &e.proposal,
                measurements: &e.measurements,
                gate: turbo_gate.as_ref().unwrap(),
            },
        };
        let mut report = Report::new(name, limits);
        isolated(variant, &p, &input, g, &primary, teacher, &mut report);
        let selected = variant.stages();
        let noise = match variant {
            Variant::Base => &noise,
            Variant::Turbo => &primary["initial_noise"],
        };
        let mut first = BTreeMap::new();
        for run in 0..runs {
            let mut seen = BTreeMap::new();
            let mut record = |key: &str, x: &Array| {
                assert_eq!(x.dtype(), dtype(key));
                assert!(seen.insert(key.to_owned(), fingerprint(x)).is_none());
                if run == 1 {
                    assert_eq!(first[key], seen[key], "nondeterministic {name} {key}");
                    println!("repeat {name} {key} PASS");
                } else if selected.iter().any(|s| s == key) {
                    report.compare(Mode::Trajectory, key, x, &witness[key]);
                    // The final primary comparison uses the whole request
                    // from the same realized noise.
                    if key == "final_image" {
                        report.compare(Mode::Teacher, key, x, &primary[key]);
                    }
                } else {
                    println!("trajectory {name} {key} completed");
                }
            };
            let mut steps = 0;
            let image = p
                .run(&input, g, noise, |event| {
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
            assert_eq!(steps, variant.steps());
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
            assert_eq!(seen.len(), 2 * variant.steps() + 4);
            if run == 0 {
                fs::write(out.join(format!("{name}.png")), png).unwrap();
                println!("image {name} png={}", seen["png"]);
                first = seen;
            } else {
                assert_eq!(seen, first, "nondeterministic {name}");
                println!("repeat {name} PASS png={}", seen["png"]);
            }
            let peak = memory::peak_memory().unwrap() as u64;
            println!("{name} run={run} peak={peak} plan={plan}");
            assert!(peak <= plan);
        }
        assert_eq!(report.teacher, selected.len() * METRICS.len());
        assert_eq!(report.trajectory, selected.len() * METRICS.len());
        report.finish(runs);
    });
}

#[test]
fn exactly_one_case_and_only_native_can_skip_repeat() {
    for invalid in ["", "all", "pear,boat", "native ", "Pear"] {
        assert!(run_count(invalid, None).is_err());
    }
    for name in ["pear", "boat", "pitcher", "repairs"] {
        assert_eq!(run_count(name, None), Ok(2));
        assert_eq!(run_count(name, Some("0")), Ok(2));
    }
    assert_eq!(run_count("native", None), Ok(1));
    assert_eq!(run_count("native", Some("0")), Ok(1));
    assert_eq!(run_count("native", Some("1")), Ok(2));
    assert!(run_count("native", Some("yes")).is_err());
}

#[test]
fn frozen_grid_and_recorded_exception() {
    let frozen = frozen_limits();
    assert_eq!(
        (CASES.len(), Variant::Base.stages().len(), METRICS.len()),
        (5, 13, 5)
    );
    assert_eq!(frozen["exceptions"].as_array().unwrap().len(), 1);
    let e = &frozen["exceptions"][0];
    assert_eq!(e["case"].as_str(), Some("pitcher"));
    assert_eq!(e["stage"].as_str(), Some("denoiser_00"));
    assert_eq!(e["metric"].as_str(), Some("cosine_distance"));
    assert_eq!(e["accepted_observed"].as_float(), Some(7.50093744664726e-5));
}

#[test]
fn proposal_cross_check_allows_only_one_parsing_ulp() {
    let frozen = frozen_limits();
    let mut proposal = json!({"trajectory": frozen[QWEN_IMAGE.pipeline]});
    let limit = proposal["trajectory"]["pear"]["text_encoder"]["rmse"]
        .as_f64()
        .unwrap();
    proposal["trajectory"]["pear"]["text_encoder"]["rmse"] = json!(limit.next_up());
    check_proposal(&frozen, &proposal);
    proposal["trajectory"]["pear"]["text_encoder"]["rmse"] = json!(limit.next_up().next_up());
    assert!(std::panic::catch_unwind(|| check_proposal(&frozen, &proposal)).is_err());
}

#[test]
#[should_panic(expected = "pear failed trajectory comparisons")]
fn ordinary_exceedance_fails_after_reporting() {
    let frozen = frozen_limits();
    let limit = frozen[QWEN_IMAGE.pipeline]["pear"]["text_encoder"]["rmse"]
        .as_float()
        .unwrap();
    let mut report = Report::new("pear", Limits::Frozen(&frozen, QWEN_IMAGE.pipeline));
    report.trajectory_metric("text_encoder", "rmse", limit.next_up());
    report.trajectory_metric("text_encoder", "cosine_distance", 0.);
    assert_eq!(
        (report.trajectory, report.exceptions, report.failures),
        (2, 0, 1)
    );
    report.finish(1);
}

#[test]
fn exception_is_exact_and_scoped_to_one_comparison() {
    let mut frozen = frozen_limits();
    let stage = "denoiser_00";
    let metric = "cosine_distance";
    let limit = frozen[QWEN_IMAGE.pipeline]["pitcher"][stage][metric]
        .as_float()
        .unwrap();
    let accepted = 7.50093744664726e-5_f64;
    let mut report = Report::new("pitcher", Limits::Frozen(&frozen, QWEN_IMAGE.pipeline));
    report.trajectory_metric(stage, metric, limit);
    assert_eq!((report.exceptions, report.failures), (0, 0));
    report.trajectory_metric(stage, metric, accepted);
    assert_eq!((report.exceptions, report.failures), (1, 0));
    report.finish(1);
    report.trajectory_metric(stage, metric, accepted.next_up());
    assert_eq!((report.exceptions, report.failures), (1, 1));

    // The real RMSE ceiling is higher than this observation. Use a zero
    // ceiling in this test copy so a metric-only mismatch is an exceedance.
    frozen[QWEN_IMAGE.pipeline]["pitcher"][stage]["rmse"] = toml::Value::Float(0.);
    for (name, stage, metric) in [
        ("boat", stage, metric),
        ("pitcher", "scheduler_00", metric),
        ("pitcher", stage, "rmse"),
    ] {
        let mut report = Report::new(name, Limits::Frozen(&frozen, QWEN_IMAGE.pipeline));
        report.trajectory_metric(stage, metric, accepted);
        assert_eq!((report.exceptions, report.failures), (0, 1));
    }
}

#[test]
fn teacher_distances_do_not_count_as_trajectory_exceedances() {
    with_device(Device::cpu(), || {
        let frozen = frozen_limits();
        let mut report = Report::new("pear", Limits::Frozen(&frozen, QWEN_IMAGE.pipeline));
        let a = Array::from_slice(&[0f32, 1., 0.], &[1, 1, 1, 3]);
        let b = Array::from_slice(&[1f32, 0., 0.], &[1, 1, 1, 3]);
        report.compare(Mode::Teacher, "final_image", &a, &b);
        assert_eq!(
            (report.teacher, report.trajectory, report.failures),
            (5, 0, 0)
        );
        report.compare(Mode::Trajectory, "final_image", &a, &b);
        assert_eq!(
            (report.teacher, report.trajectory, report.failures),
            (5, 5, 5)
        );
    });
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
