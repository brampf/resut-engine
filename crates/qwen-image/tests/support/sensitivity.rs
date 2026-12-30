//! Test-only Turbo controls using the served denoiser and decoder kernels.
use super::{Denoiser, diagnostic};
#[path = "step.rs"]
mod step;
#[path = "step_fp32.rs"]
mod step_fp32;
use crate::{
    Boundary, ConditioningInput, Geometry, Pipeline, Result, Schedule, TURBO_STEPS, decoder,
    service,
    support::{
        allocator, checked_bytes,
        common::digest,
        reference::{METRICS, Tensors, checked_load, distances, values},
        repo, turbo_manifest,
    },
    turbo,
};
use half::bf16;
use mlx_rs::{Array, Device, Dtype, memory, with_device};
use resut_contracts::ComponentRole;
use resut_model_store::{QWEN_IMAGE_TURBO, ReadLease};
use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    fs,
    io::{self, Write},
};

#[derive(Debug, PartialEq, Eq)]
enum Control {
    Text,
    Noise(u64),
    Fp32,
    BlockwiseFp32,
    Step,
    StepFp32,
}

impl Control {
    fn parse(name: &str) -> Result<Self> {
        Ok(match name {
            "text" => Self::Text,
            "noise1" => Self::Noise(1),
            "noise2" => Self::Noise(2),
            "noise3" => Self::Noise(3),
            "noise4" => Self::Noise(4),
            "fp32" => Self::Fp32,
            "fp32-blockwise" => Self::BlockwiseFp32,
            "step" => Self::Step,
            "step-fp32" => Self::StepFp32,
            _ => {
                return Err(
                    "RESUT_T2_VARIANT must be text, noise1, noise2, noise3, noise4, fp32, fp32-blockwise, step or step-fp32"
                        .into(),
                );
            }
        })
    }
}

/// Move in numerical order, including across zero. Keep finite endpoints finite.
fn adjacent(value: bf16, direction: i8) -> bf16 {
    assert!(value.is_finite());
    let bits = value.to_bits();
    let next = match (bits, direction) {
        (_, 0) | (0x7f7f, 1) | (0xff7f, -1) => bits,
        (0 | 0x8000, 1) => 1,
        (0 | 0x8000, -1) => 0x8001,
        (0..=0x7fff, 1) | (0x8001..=0xffff, -1) => bits + 1,
        (_, -1 | 1) => bits - 1,
        _ => unreachable!("invalid ULP direction"),
    };
    bf16::from_bits(next)
}

fn perturb(noise: &[bf16], seed: u64) -> Vec<bf16> {
    let mut state = seed;
    noise
        .iter()
        .map(|&x| {
            // SplitMix64, advanced once per packed element.
            state = state.wrapping_add(0x9e3779b97f4a7c15);
            let mut bits = (state ^ (state >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            bits = (bits ^ (bits >> 27)).wrapping_mul(0x94d049bb133111eb);
            adjacent(x, ((bits ^ (bits >> 31)) % 3) as i8 - 1)
        })
        .collect()
}

fn fp32_trajectory(
    mut sample: Array,
    mut predict: impl FnMut(&Array, f32) -> Result<Array>,
    mut observe: impl FnMut(Boundary<'_>),
) -> Result<Array> {
    let schedule = Schedule::turbo();
    for (i, &timestep) in schedule.timesteps.iter().enumerate() {
        let velocity = predict(&sample, timestep / 1000.)?;
        observe(Boundary::Denoiser(i, &velocity));
        let delta = schedule.sigmas[i + 1] - schedule.sigmas[i];
        let product = velocity.multiply(Array::from_f32(delta))?;
        product.eval()?;
        sample = sample.add(&product)?;
        sample.eval()?;
        observe(Boundary::Scheduler(i, &sample));
    }
    Ok(sample)
}

fn run_with_recorded_text(
    pipeline: &Pipeline,
    input: &ConditioningInput,
    geometry: Geometry,
    reference: &Tensors,
    control: &Control,
    mut observe: impl FnMut(Boundary<'_>),
) -> Result<Array> {
    let caption = &reference["text_encoder"];
    observe(Boundary::TextEncoder(caption));
    let initial = reference["initial_noise"].clone();
    let fp32 = matches!(control, Control::Fp32 | Control::BlockwiseFp32);
    let sample = match control {
        Control::Fp32 => {
            let weights = pipeline
                .component(ComponentRole::Transformer, || Ok(()))?
                .widen_bf16(|| Ok(()))?;
            let denoiser = Denoiser::prepare(
                weights,
                caption,
                &input.joint_positions(geometry),
                32,
                || Ok(()),
            )?;
            fp32_trajectory(
                initial,
                |x, t| denoiser.predict_chunked(x, t, 512, || Ok(())),
                &mut observe,
            )?
        }
        Control::BlockwiseFp32 => {
            let weights = pipeline.component(ComponentRole::Transformer, || Ok(()))?;
            let denoiser = step_fp32::BlockwiseDenoiser::prepare(
                &weights,
                caption,
                &input.joint_positions(geometry),
                32,
            )?;
            fp32_trajectory(initial, |x, t| denoiser.predict(x, t), &mut observe)?
        }
        Control::Text => {
            let schedule = Schedule::turbo();
            let denoiser = pipeline.denoiser(caption, input, geometry, || Ok(()))?;
            let mut sample = initial;
            for (i, &time) in schedule.model_times.iter().enumerate() {
                let velocity = denoiser.predict(&sample, time, || Ok(()))?;
                observe(Boundary::Denoiser(i, &velocity));
                sample = schedule.update(i, &sample, &velocity)?;
                sample.eval()?;
                observe(Boundary::Scheduler(i, &sample));
            }
            sample
        }
        _ => unreachable!("expected a recorded-text control"),
    };
    let decoder = pipeline.decoder(|| Ok(()))?;
    let latent = if fp32 {
        decoder.unpack_fp32_control(&sample, geometry)?
    } else {
        decoder.unpack(&sample, geometry)?
    };
    let raw = decoder.decode(&latent, || Ok(()))?;
    observe(Boundary::VaeDecode(&raw));
    decoder::rgb(&raw)
}

struct Comparison<'a> {
    case: &'a str,
    variant: &'a str,
    primary: &'a Tensors,
    witness: &'a Tensors,
    proposal: &'a Value,
    trajectory_dtype: Dtype,
    seen: BTreeSet<String>,
    exceeds: usize,
}

impl Comparison<'_> {
    fn stage(&mut self, stage: &str, observed: &Array) {
        assert!(self.seen.insert(stage.into()), "duplicate stage {stage}");
        let dtype = if matches!(stage, "vae_decode" | "final_image") {
            Dtype::Float32
        } else {
            self.trajectory_dtype
        };
        assert_eq!(observed.dtype(), dtype, "{stage}");
        let primary = &self.primary[stage];
        let witness = &self.witness[stage];
        let axis = if stage == "vae_decode" {
            1
        } else {
            observed.shape().len() - 1
        };
        let floor = self.proposal["channel_norm_floor"].as_f64().unwrap();
        assert_eq!(floor, 1e-12);
        let measure = |x, y| distances(x, y, axis, floor, Some(floor));
        let to_primary = measure(observed, primary);
        let to_witness = measure(observed, witness);
        let baseline = measure(primary, witness);
        let case = self.case;
        let variant = self.variant;
        for (i, metric) in METRICS.into_iter().enumerate() {
            let (bf16, fp32, reference) = (to_primary[i], to_witness[i], baseline[i]);
            assert!([bf16, fp32, reference].into_iter().all(f64::is_finite));
            let ratio = |value| {
                if reference == 0. && value == 0. {
                    "undefined".into()
                } else {
                    format!("{:e}", value / reference)
                }
            };
            let limit = self.proposal["trajectory"][case][stage][metric]
                .as_f64()
                .unwrap();
            assert!(limit.is_finite() && limit >= 0.);
            let exceeds = fp32 > limit;
            self.exceeds += usize::from(exceeds);
            println!(
                "sensitivity {case} {variant} {stage} {metric} to_bf16={bf16:e} to_fp32={fp32:e} bf16_to_fp32={reference:e} ratio_bf16={} ratio_fp32={} proposed_limit={limit:e} above_proposal={exceeds}",
                ratio(bf16),
                ratio(fp32)
            );
        }
        io::stdout().flush().unwrap();
    }
}

#[test]
#[ignore = "RESUT_GPU_TESTS=1, one RESUT_QWEN_CASE and RESUT_T2_VARIANT, Turbo summary and authorized cache"]
fn t2_sensitivity() -> Result<()> {
    assert_eq!(std::env::var("RESUT_GPU_TESTS").as_deref(), Ok("1"));
    let case = std::env::var("RESUT_QWEN_CASE")?;
    assert!(matches!(
        case.as_str(),
        "pear" | "boat" | "pitcher" | "repairs" | "native"
    ));
    let variant = std::env::var("RESUT_T2_VARIANT")?;
    let control = Control::parse(&variant)?;
    let step_index = if matches!(control, Control::Step | Control::StepFp32) {
        Some(step::index(&std::env::var("RESUT_T2_STEP")?)?)
    } else {
        None
    };
    let (dir, files) = turbo_manifest();
    let read = |name| serde_json::from_slice::<Value>(&checked_bytes(&dir, &files, name));
    let fixtures = read("fixtures.json")?;
    let request = &fixtures["cases"][&case]["inputs"];
    let (w, h) = (
        request["width"].as_u64().unwrap(),
        request["height"].as_u64().unwrap(),
    );
    let geometry = Geometry::new(w as i32, h as i32)?;
    let out = repo().join("build/t2");
    let store = out.join("store");
    let lease = ReadLease::configured(&store, &out.join("receipts"))?;
    let cache = lease.verify_weights(QWEN_IMAGE_TURBO.model, QWEN_IMAGE_TURBO.revision)?;
    assert!(cache.is_some());
    let pipeline = turbo::service::load(cache, &store, || Ok(()))?;
    let input = pipeline.tokenize(request["prompt"].as_str().unwrap())?;
    let served_plan = 30_379_334_224
        + turbo::service::PROFILE.activation_bytes(w, h)
        + service::text_allowance(input.retained())
        + resut_model_mlx::service::CACHE_BYTES;
    let fp32 = matches!(control, Control::Fp32 | Control::BlockwiseFp32);
    let plan = if control == Control::StepFp32 {
        step_fp32::plan(geometry, input.retained())
    } else if control == Control::BlockwiseFp32 {
        // Only one phase is resident. Reserve space for both loaded captures
        // and host comparisons in addition to the phase budgets.
        (served_plan + (2 << 30)).max(step_fp32::plan(geometry, input.retained()) + (1 << 30))
    } else if fp32 {
        // The decoder loads after the widened denoiser and its prefix are dropped.
        served_plan.max(diagnostic::plan(geometry, input.retained()))
    } else {
        served_plan
    };
    println!("sensitivity {case} {variant} plan_bytes={plan}");
    assert!(plan <= 48 << 30, "{case} {variant} exceeds the 48 GiB plan");
    let manifest = json!({"files": files});
    let capture = |pass| {
        checked_load(
            &dir,
            &format!("{pass}/{case}/tensors.safetensors"),
            &manifest,
        )
    };
    let primary = capture("bf16");
    assert_eq!(input.token_ids(), primary["token_ids"].as_slice::<i64>());

    with_device(Device::gpu(), || {
        diagnostic::check_fp32_products();
        allocator::configure_default_budget();
        memory::reset_peak_memory()?;
        if let Some(i) = step_index {
            let entry = &fixtures["teacher_forced"][format!("denoiser_{i:02}")];
            let step = step::RecordedStep::open(&primary, entry, &input, geometry, i);
            if control == Control::StepFp32 {
                let first = &fixtures["teacher_forced"]["denoiser_00"];
                let prefill = step::RecordedStep::open(&primary, first, &input, geometry, 0);
                step.run_fp32(&pipeline, &input, geometry, prefill.caption, &case, i)?;
            } else {
                step.run(&pipeline, &input, geometry, &case, i)?;
            }
            let peak = memory::peak_memory()? as u64;
            println!("step {case} {i:02} peak_bytes={peak} plan_bytes={plan}");
            assert!(peak <= plan);
            return Ok(());
        }
        let proposal = read("proposal.json")?;
        assert_eq!(proposal["model"], QWEN_IMAGE_TURBO.pipeline);
        assert_eq!(proposal["status"], "proposed");
        let witness = capture("fp32");
        let images = out.join("sensitivity");
        fs::create_dir_all(&images)?;
        let mut comparison = Comparison {
            case: &case,
            variant: &variant,
            primary: &primary,
            witness: &witness,
            proposal: &proposal,
            trajectory_dtype: if fp32 {
                Dtype::Float32
            } else {
                Dtype::Bfloat16
            },
            seen: BTreeSet::new(),
            exceeds: 0,
        };
        let mut observe = |event: Boundary<'_>| match event {
            Boundary::Checkpoint => (),
            Boundary::TextEncoder(x) => comparison.stage("text_encoder", x),
            Boundary::Denoiser(i, x) => comparison.stage(&format!("denoiser_{i:02}"), x),
            Boundary::Scheduler(i, x) => comparison.stage(&format!("scheduler_{i:02}"), x),
            Boundary::VaeDecode(x) => comparison.stage("vae_decode", x),
        };
        let noise = &primary["initial_noise"];
        let image = match control {
            Control::Step | Control::StepFp32 => unreachable!("step control already returned"),
            Control::Text => {
                run_with_recorded_text(&pipeline, &input, geometry, &primary, &control, observe)?
            }
            Control::Fp32 | Control::BlockwiseFp32 => {
                run_with_recorded_text(&pipeline, &input, geometry, &witness, &control, observe)?
            }
            Control::Noise(seed) => {
                let perturbed = perturb(noise.as_slice::<bf16>(), seed);
                pipeline.run(
                    &input,
                    geometry,
                    &Array::from_slice(&perturbed, noise.shape()),
                    |event| {
                        observe(event);
                        Ok(())
                    },
                )?
            }
        };
        comparison.stage("final_image", &image);
        assert!(comparison.seen.contains("text_encoder") && comparison.seen.contains("vae_decode"));
        for i in 0..TURBO_STEPS {
            assert!(comparison.seen.contains(&format!("denoiser_{i:02}")));
            assert!(comparison.seen.contains(&format!("scheduler_{i:02}")));
        }
        assert_eq!(comparison.seen.len(), 19);
        let pixels = values(&image);
        assert!(pixels.iter().all(|x| (0.0..=1.0).contains(x)));
        assert!(pixels.iter().any(|&v| v != pixels[0]));
        let png = resut_model_mlx::encode_with_rounding(
            w as u32,
            h as u32,
            &pixels,
            f32::round_ties_even,
        )?;
        fs::write(images.join(format!("{case}-{variant}.png")), &png)?;
        let peak = memory::peak_memory()? as u64;
        println!(
            "sensitivity {case} {variant} stages={} comparisons={} above_proposal={} peak_bytes={peak} plan_bytes={plan} png_sha256={}",
            comparison.seen.len(),
            comparison.seen.len() * METRICS.len(),
            comparison.exceeds,
            digest(png)
        );
        assert!(peak <= plan);
        Ok(())
    })
}

#[test]
fn selects_exactly_one_control() {
    for (name, control) in [
        ("text", Control::Text),
        ("noise1", Control::Noise(1)),
        ("noise2", Control::Noise(2)),
        ("noise3", Control::Noise(3)),
        ("noise4", Control::Noise(4)),
        ("fp32", Control::Fp32),
        ("fp32-blockwise", Control::BlockwiseFp32),
        ("step", Control::Step),
        ("step-fp32", Control::StepFp32),
    ] {
        assert_eq!(Control::parse(name).unwrap(), control);
    }
    for name in ["", "all", "noise0", "noise5", "text,fp32", "FP32", " text"] {
        assert!(Control::parse(name).is_err());
    }
}

#[test]
fn perturbation_is_deterministic_and_moves_at_most_one_ulp() {
    let patterns = [
        0x0000, 0x8000, 0x0001, 0x8001, 0x0080, 0x8080, 0x3f80, 0xbf80, 0x7f7f, 0xff7f,
    ];
    let input: Vec<_> = (0..640)
        .map(|i| bf16::from_bits(patterns[i % patterns.len()]))
        .collect();
    let bits = |samples: Vec<bf16>| samples.into_iter().map(bf16::to_bits).collect::<Vec<_>>();
    let runs: Vec<_> = (1..=4).map(|seed| bits(perturb(&input, seed))).collect();
    let ordered = |bits: u16| {
        let magnitude = i32::from(bits & 0x7fff);
        if bits & 0x8000 == 0 {
            magnitude
        } else {
            -magnitude
        }
    };
    for (i, run) in runs.iter().enumerate() {
        assert_eq!(*run, bits(perturb(&input, i as u64 + 1)));
        assert!(!runs[..i].contains(run));
        let mut deltas = BTreeSet::new();
        for (&new, old) in run.iter().zip(&input) {
            assert!(bf16::from_bits(new).is_finite());
            let delta = ordered(new) - ordered(old.to_bits());
            assert!((-1..=1).contains(&delta));
            deltas.insert(delta);
        }
        assert_eq!(deltas, BTreeSet::from([-1, 0, 1]));
    }
    for zero in [0x0000, 0x8000] {
        assert_eq!(adjacent(bf16::from_bits(zero), -1).to_bits(), 0x8001);
        assert_eq!(adjacent(bf16::from_bits(zero), 1).to_bits(), 0x0001);
    }
}

#[test]
fn blockwise_fp32_trajectory_matches_full_weights_on_cpu() -> Result<()> {
    use crate::tests::{miniature, random};

    with_device(Device::cpu(), || {
        let caption = random(&[1, 2, 128], &mut 81, 2.);
        let initial = random(&[1, 4, 64], &mut 33, 2.);
        let positions = [
            [0; 3],
            [1; 3],
            [2, -1, -1],
            [2, -1, 0],
            [2, 0, -1],
            [2, 0, 0],
        ];
        let weights = miniature("transformer");
        let blockwise = step_fp32::BlockwiseDenoiser::prepare(&weights, &caption, &positions, 2)?;
        let full = Denoiser::prepare(
            miniature("transformer").widen_bf16(|| Ok(()))?,
            &caption,
            &positions,
            2,
            || Ok(()),
        )?;
        let bits = |x: &Array| {
            assert_eq!(x.dtype(), Dtype::Float32);
            values(x).into_iter().map(f32::to_bits).collect::<Vec<_>>()
        };
        let mut expected = Vec::new();
        let result = fp32_trajectory(
            initial.clone(),
            |x, t| full.predict_chunked(x, t, 512, || Ok(())),
            |event| match event {
                Boundary::Denoiser(_, x) | Boundary::Scheduler(_, x) => expected.push(bits(x)),
                _ => unreachable!(),
            },
        )?;
        let mut expected = expected.into_iter();
        let blockwise_result = fp32_trajectory(
            initial,
            |x, t| blockwise.predict(x, t),
            |event| match event {
                Boundary::Denoiser(_, x) | Boundary::Scheduler(_, x) => {
                    assert_eq!(Some(bits(x)), expected.next())
                }
                _ => unreachable!(),
            },
        )?;
        assert!(expected.next().is_none());
        assert_eq!(bits(&result), bits(&blockwise_result));
        Ok(())
    })
}
