//! Test-only step-zero controls. The served entry points remain BF16.
#[path = "../../../../tests/support/fp32_products.rs"]
mod fp32_products;
use super::*;
use crate::{
    Pipeline, service,
    support::{
        allocator, manifest,
        reference::{METRICS, Tensors, checked_load, distances, values},
        repo,
    },
};
use mlx_rs::{Device, memory, with_device};
use resut_model_store::{QWEN_IMAGE, ReadLease};

const CASES: [&str; 4] = ["pear", "boat", "pitcher", "repairs"];

// Uncached control from the miniature equivalence test. Joint QKV and masked
// attention, then split at T for the two sets of time-dependent gates.
pub(super) fn joint(
    w: &Weights,
    text: &Array,
    positions: &[[i64; 3]],
    sample: &Array,
    time: bf16,
    layers: usize,
    chunk: i32,
) -> Result<Array> {
    let n = positions.len() as i32;
    let split = text.shape()[1];
    let rotary = Rotary::new(positions)?;
    let allowed: Vec<_> = (0..n)
        .flat_map(|i| (0..n).map(move |j| i >= split || j <= i))
        .collect();
    let mask = Array::from_slice(&allowed, &[1, 1, n, n]);
    let mt = Modulation::new(w, 0., text.dtype())?;
    let mi = Modulation::new(w, time.to_f32(), sample.dtype())?;
    let mut t = caption(w, text)?;
    let mut x = w.linear(sample, "img_in")?;
    for layer in 0..layers {
        let name = format!("transformer_blocks.{layer}");
        let both = concatenate(&[scaled(&t, &mt.scale_a)?, scaled(&x, &mi.scale_a)?], 1)?;
        let (q, kv) = rotary.qkv(w, &both, &name)?;
        let a = attention_chunks(&q, &kv.k, &kv.v, Some(&mask), chunk)?
            .split_at_indices(&[split], 2)?;
        t = finish_block(w, &name, &t, &mt, &a[0])?;
        x = finish_block(w, &name, &x, &mi, &a[1])?;
    }
    let scale = gain(&w.linear(&mi.embedding, "norm_out.linear")?)?;
    w.linear(&scaled(&x, &scale)?, "proj_out")
}

pub(super) fn plan(g: Geometry, retained: usize) -> u64 {
    // Conservatively charge both full weight copies even though widen_bf16
    // releases each source after conversion. Double the BF16 working space.
    let profile = service::PROFILE;
    3 * 14_230_249_472
        + profile.fixed_activation_bytes
        + 2 * (profile.reference_bytes_per_pixel * g.tokens() as u64 * 256
            + service::text_allowance(retained))
        + resut_model_mlx::service::CACHE_BYTES
}

struct Inputs {
    primary: Tensors,
    witness: Tensors,
    input: ConditioningInput,
    g: Geometry,
}

impl Inputs {
    fn open(name: &str) -> Result<Self> {
        assert!(
            CASES.contains(&name),
            "RESUT_QWEN_CASE must be pear, boat, pitcher or repairs"
        );
        let (root, files) = manifest();
        let manifest = serde_json::json!({"files":files});
        let read = |pass| {
            checked_load(
                &root,
                &format!("{pass}/{name}/tensors.safetensors"),
                &manifest,
            )
        };
        let primary = read("bf16");
        let witness = read("fp32");
        let ids = primary["token_ids"]
            .as_slice::<i64>()
            .iter()
            .copied()
            .map(u32::try_from)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let input = ConditioningInput::from_token_ids(&ids)?;
        let &[1, h, w] = primary["image_shape"].as_slice::<i64>() else {
            panic!("expected a single frame")
        };
        let g = Geometry::new(i32::try_from(w * 16)?, i32::try_from(h * 16)?)?;
        for (data, dtype) in [(&primary, Dtype::Bfloat16), (&witness, Dtype::Float32)] {
            assert_eq!(
                data["joint_positions"].as_slice::<i64>(),
                input.joint_positions(g).as_flattened()
            );
            assert_eq!(data["slot_mask"].as_slice::<bool>(), input.slot_mask(g));
            assert_eq!(data["image_shape"].as_slice::<i64>(), [1, h, w]);
            check(
                &data["conditioning_00"],
                &[1, input.retained() as i32, 4096],
                dtype,
                "text",
            )?;
            check(&data["model_time_00"], &[1], dtype, "time")?;
            for key in ["denoiser_input_00", "denoiser_00"] {
                check(&data[key], &[1, g.tokens() as i32, 64], dtype, key)?;
            }
        }
        for key in ["denoiser_input_00", "model_time_00"] {
            assert_eq!(values(&primary[key]), values(&witness[key]), "{key}");
        }
        Ok(Self {
            primary,
            witness,
            input,
            g,
        })
    }

    fn compare(&self, variant: &str, x: &Array, served: Option<&Array>) {
        let report = |target, y: &Array| {
            let metrics = distances(x, y, 2, 1e-12, Some(1e-12));
            for (key, value) in METRICS.into_iter().zip(metrics) {
                assert!(value.is_finite());
                println!("denoiser_00 variant={variant} target={target} {key}={value:e}");
            }
        };
        report("bf16", &self.primary["denoiser_00"]);
        report("fp32", &self.witness["denoiser_00"]);
        if let Some(y) = served {
            report("served", y);
        }
    }

    fn run(&self, p: &Pipeline) -> Result<()> {
        let Self {
            primary,
            witness,
            input,
            g,
        } = self;
        let sample = &primary["denoiser_input_00"];
        let time = primary["model_time_00"].as_slice::<bf16>()[0];
        let positions = input.joint_positions(*g);
        self.compare("reference", &primary["denoiser_00"], None);
        let text = p.encode(input, || Ok(()))?;
        let d = p.denoiser(&text, input, *g, || Ok(()))?;
        let served = d.predict(sample, time, || Ok(()))?;
        self.compare("served", &served, None);
        let compare = |name, x: Array| {
            assert_eq!(x.dtype(), Dtype::Bfloat16);
            self.compare(name, &x, Some(&served));
        };
        compare(
            "chunk128",
            d.predict_chunked(sample, time.to_f32(), 128, || Ok(()))?,
        );
        compare(
            "joint",
            joint(&d.w, &text, &positions, sample, time, 32, 512)?,
        );
        // Consume each denoiser before making another prefix or widening.
        let mut w = d.into_weights();
        for (name, caption) in [
            ("primary_text", primary["conditioning_00"].clone()),
            (
                "rounded_witness_text",
                witness["conditioning_00"].as_dtype(Dtype::Bfloat16)?,
            ),
        ] {
            let d = Denoiser::new(w, &caption, input, *g, || Ok(()))?;
            compare(name, d.predict(sample, time, || Ok(()))?);
            w = d.into_weights();
        }
        let w = w.widen_bf16(|| Ok(()))?;
        let d = Denoiser::prepare(w, &witness["conditioning_00"], &positions, 32, || Ok(()))?;
        let v = d.predict_chunked(
            &witness["denoiser_input_00"],
            witness["model_time_00"].as_slice::<f32>()[0],
            512,
            || Ok(()),
        )?;
        assert_eq!(v.dtype(), Dtype::Float32);
        self.compare("fp32", &v, None);
        Ok(())
    }
}

impl Denoiser {
    fn into_weights(self) -> Weights {
        self.w
    }
}

#[test]
fn widened_miniature_preserves_fp32_through_the_prefix_and_head() -> Result<()> {
    use crate::tests::{miniature, random};

    with_device(Device::cpu(), || {
        let w = miniature("transformer").widen_bf16(|| Ok(()))?;
        let text = random(&[1, 2, 128], &mut 81, 2.);
        let sample = random(&[1, 4, 64], &mut 33, 2.);
        let pos = [
            [0; 3],
            [1; 3],
            [2, -1, -1],
            [2, -1, 0],
            [2, 0, -1],
            [2, 0, 0],
        ];
        let d = Denoiser::prepare(w, &text, &pos, 2, || Ok(()))?;
        let wide = |x: &Array| {
            assert_eq!(x.dtype(), Dtype::Float32);
            assert!(values(x).iter().any(|&v| bf16::from_f32(v).to_f32() != v));
        };
        wide(&time_features(1., Dtype::Float32)?);
        for kv in &d.prefix {
            wide(&kv.k);
            wide(&kv.v);
        }
        let v = d.predict_chunked(&sample, 1., 2, || Ok(()))?;
        wide(&v);
        assert_eq!(
            values(&v),
            values(&d.predict_chunked(&sample, 1., 512, || Ok(()))?)
        );
        assert!(d.predict(&sample, bf16::ONE, || Ok(())).is_err());
        Ok(())
    })
}

#[test]
#[ignore = "read-only step-zero evidence, CPU only, no weights"]
fn step_zero_inputs() -> Result<()> {
    with_device(Device::cpu(), || {
        for name in CASES {
            let inputs = Inputs::open(name)?;
            let bytes = plan(inputs.g, inputs.input.retained());
            println!("case={name} plan={bytes}");
            assert!(bytes < 48 << 30);
            inputs.compare("reference", &inputs.primary["denoiser_00"], None);
        }
        Ok(())
    })
}

#[test]
#[ignore = "RESUT_GPU_TESTS=1, one non-native RESUT_QWEN_CASE, Q1 evidence and authorized cache"]
fn step_zero_gpu() -> Result<()> {
    assert_eq!(std::env::var("RESUT_GPU_TESTS").as_deref(), Ok("1"));
    let name = std::env::var("RESUT_QWEN_CASE")?;
    let inputs = with_device(Device::cpu(), || Inputs::open(&name))?;
    let bytes = plan(inputs.g, inputs.input.retained());
    println!("case={name} plan={bytes}");
    assert!(bytes < 48 << 30);
    let out = repo().join("build/q3");
    let store = out.join("store");
    let lease = ReadLease::configured(&store, &out.join("receipts")).unwrap();
    let cache = lease
        .verify_weights(QWEN_IMAGE.model, QWEN_IMAGE.revision)
        .unwrap();
    assert!(cache.is_some());
    let p = Pipeline::load(crate::Variant::Base, cache, &store)?;
    with_device(Device::gpu(), || {
        check_fp32_products();
        allocator::configure_default_budget();
        memory::reset_peak_memory()?;
        inputs.run(&p)?;
        let peak = memory::peak_memory()? as u64;
        println!("case={name} peak={peak} plan={bytes}");
        assert!(peak <= bytes);
        Ok(())
    })
}

pub(super) fn check_fp32_products() {
    let (input, output) = fp32_products::identity_product(Dtype::Float32);
    assert_eq!(input, output);
}
