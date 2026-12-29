//! Pinned 256² GPU smoke test. These are exact invariants, independent of Q1.
use super::*;
use crate::{Boundary, Source, TURBO_STEPS, tests::check_turbo_tokenizers, turbo::service};
use half::bf16;
use mlx_rs::{Device, with_device};
use resut_contracts::ComponentRole;
use resut_model_store::{QWEN_IMAGE, QWEN_IMAGE_TURBO, ReadLease};

#[test]
#[ignore = "RESUT_GPU_TESTS=1 and both complete pinned Qwen snapshots"]
fn turbo_checkpoint_and_trajectory_smoke() -> Result<()> {
    assert_eq!(std::env::var("RESUT_GPU_TESTS").as_deref(), Ok("1"));
    let root = crate::support::repo().join("build/t1/gpu");
    std::fs::create_dir_all(&root)?;
    let lease = ReadLease::configured(&root.join("store"), &root.join("receipts"))?;
    let base = lease.tokenizer_bytes(&QWEN_IMAGE)?;
    let bundle = &QWEN_IMAGE_TURBO;
    let cache = lease
        .verify_weights(bundle.model, bundle.revision)?
        .unwrap();
    check_turbo_tokenizers(&base, &cache.tokenizer)?;
    let pipeline = service::load(Some(cache), &root.join("store"), || Ok(()))?;
    let Source::Cache(cache) = &pipeline.source else {
        unreachable!()
    };
    let g = Geometry::new(256, 256)?;
    let input = pipeline.tokenize("A photograph of a green pear on a white plate.")?;

    with_device(Device::gpu(), || {
        crate::support::allocator::configure_default_budget();
        // Compare a real stored coefficient tensor against exact bit widening.
        let mut vae = cache.shards(ComponentRole::Vae);
        let shard = vae.next().unwrap();
        assert!(vae.next().is_none());
        let name = "post_quant_conv.weight";
        let index = shard.tensors().iter().position(|t| t.name == name).unwrap();
        assert_eq!(shard.tensors()[index].dtype, resut_contracts::DType::Bf16);
        let mut expected = Vec::new();
        shard.read_tensor(index, |bytes| {
            expected.extend(
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&b| u32::from(u16::from_le_bytes(b)) << 16),
            );
        })?;
        let decoder = pipeline.decoder(|| Ok(()))?;
        let coeff = decoder.w.get(name)?;
        assert_eq!(coeff.dtype(), Dtype::Float32);
        assert_eq!(
            coeff
                .try_as_slice::<f32>()?
                .iter()
                .map(|n| n.to_bits())
                .collect::<Vec<_>>(),
            expected
        );
        drop(decoder);

        let noise = g.initial_sample(42);
        let mut previous = noise.try_as_slice::<bf16>()?.to_vec();
        let mut velocity = Vec::new();
        let mut next = 0;
        let mut decoded = false;
        let sigmas = crate::tests::TURBO_SIGMA_BITS.map(f32::from_bits);
        let rgb = pipeline.run(&input, g, &noise, |event| {
            match event {
                Boundary::Denoiser(step, x) => {
                    assert_eq!(step, next);
                    assert!(step < TURBO_STEPS);
                    velocity = x.contiguous()?.try_as_slice::<bf16>()?.to_vec();
                }
                Boundary::Scheduler(step, x) => {
                    assert_eq!(step, next);
                    let x = x.contiguous()?;
                    let actual = x.try_as_slice::<bf16>()?;
                    assert_eq!(actual.len(), previous.len());
                    assert_eq!(actual.len(), velocity.len());
                    let delta = sigmas[step + 1] - sigmas[step];
                    for ((x, v), observed) in previous.iter().zip(&velocity).zip(actual) {
                        let product = bf16::from_f32(delta * v.to_f32());
                        let expected = bf16::from_f32(x.to_f32() + product.to_f32());
                        assert!(observed.is_finite());
                        assert_eq!(observed.to_bits(), expected.to_bits(), "step {step}");
                    }
                    previous.copy_from_slice(actual);
                    next += 1;
                }
                Boundary::VaeDecode(x) => {
                    assert_eq!(x.dtype(), Dtype::Float32);
                    decoded = true;
                }
                _ => {}
            }
            Ok(())
        })?;
        assert_eq!(next, TURBO_STEPS);
        assert!(decoded);
        assert_eq!(rgb.dtype(), Dtype::Float32);
        let rgb = rgb.contiguous()?;
        let rgb = rgb.try_as_slice::<f32>()?;
        assert_eq!(rgb.len(), 256 * 256 * 3);
        assert!(rgb.iter().all(|n| n.is_finite()));
        assert!(rgb.iter().any(|&n| n != rgb[0]));
        Ok(())
    })
}
