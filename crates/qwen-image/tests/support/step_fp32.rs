//! Test-only FP32 denoiser with one widened weight group at a time.
use crate::denoiser::{
    Array, Dtype, Kv, Modulation, Rotary, Weights, attention_chunks, caption, causal, concatenate,
    finish_block, gain, scaled,
};
use crate::{Geometry, Result, service};

const ROLES: &str = include_str!("../../../../docs/specs/qwen-image-2.1-turbo-tensor-roles.tsv");

fn tensors() -> impl Iterator<Item = (&'static str, &'static str)> {
    ROLES.lines().skip(1).filter_map(|line| {
        let mut fields = line.split('\t');
        let asset = fields.next().unwrap();
        let name = fields.next().unwrap();
        let dtype = fields.next().unwrap();
        let shape = fields.next().unwrap();
        let usage = fields.next().unwrap();
        if asset.starts_with("transformer/") && usage == "active" {
            assert_eq!(dtype, "BF16");
            Some((name, shape))
        } else {
            None
        }
    })
}

fn block(name: &str) -> Option<usize> {
    name.strip_prefix("transformer_blocks.")
        .map(|tail| tail.split_once('.').unwrap().0.parse().unwrap())
}

pub(super) fn plan(g: Geometry, retained: usize) -> u64 {
    let mut groups = [0; 33];
    for (name, shape) in tensors() {
        let elements = shape
            .split('×')
            .map(|dim| dim.parse::<u64>().unwrap())
            .product::<u64>();
        groups[block(name).unwrap_or(32)] += 2 * elements;
    }
    let profile = service::PROFILE;
    groups.iter().sum::<u64>()
        + 2 * groups.into_iter().max().unwrap()
        + profile.fixed_activation_bytes
        + 2 * (profile.reference_bytes_per_pixel * g.tokens() as u64 * 256
            + service::text_allowance(retained))
        + resut_model_mlx::service::CACHE_BYTES
        + (1 << 30) // Primary capture and host-side reporting buffers.
}

fn widened(weights: &Weights, group: Option<usize>) -> Result<Weights> {
    let mut named = std::collections::HashMap::new();
    for (name, _) in tensors().filter(|(name, _)| block(name) == group) {
        named.insert(name.to_owned(), weights.get(name)?.clone());
    }
    Weights::from_named_arrays(named).widen_bf16(|| Ok(()))
}

pub(super) fn predict(
    weights: &Weights,
    text: &Array,
    positions: &[[i64; 3]],
    sample: &Array,
    time: f32,
    layers: usize,
) -> Result<Array> {
    BlockwiseDenoiser::prepare(weights, text, positions, layers)?.predict(sample, time)
}

pub(super) struct BlockwiseDenoiser<'a> {
    weights: &'a Weights,
    prefix: Vec<Kv>,
    image_rotary: Rotary,
}

impl<'a> BlockwiseDenoiser<'a> {
    pub(super) fn prepare(
        weights: &'a Weights,
        text: &Array,
        positions: &[[i64; 3]],
        layers: usize,
    ) -> Result<Self> {
        let n = text.shape()[1];
        let (text_pos, image_pos) = positions.split_at(n as usize);
        let text_rotary = Rotary::new(text_pos)?;
        let mask = causal(n);
        let shared = widened(weights, None)?;
        let mut text_state = caption(&shared, text)?;
        text_state.eval()?;
        let text_mod = Modulation::new(&shared, 0., Dtype::Float32)?;
        evaluate_modulation(&text_mod)?;
        drop(shared);

        let mut prefix = Vec::with_capacity(layers);
        for i in 0..layers {
            let name = format!("transformer_blocks.{i}");
            let w = widened(weights, Some(i))?;
            let (q, kv) = text_rotary.qkv(&w, &scaled(&text_state, &text_mod.scale_a)?, &name)?;
            let a = attention_chunks(&q, &kv.k, &kv.v, Some(&mask), 512)?;
            text_state = finish_block(&w, &name, &text_state, &text_mod, &a)?;
            kv.k.eval()?;
            kv.v.eval()?;
            prefix.push(kv);
        }

        Ok(Self {
            weights,
            prefix,
            image_rotary: Rotary::new(image_pos)?,
        })
    }

    pub(super) fn predict(&self, sample: &Array, time: f32) -> Result<Array> {
        let shared = widened(self.weights, None)?;
        let image_mod = Modulation::new(&shared, time, Dtype::Float32)?;
        let mut image_state = shared.linear(sample, "img_in")?;
        image_state.eval()?;
        evaluate_modulation(&image_mod)?;
        drop(shared);

        for (i, prefix) in self.prefix.iter().enumerate() {
            let name = format!("transformer_blocks.{i}");
            let w = widened(self.weights, Some(i))?;
            let (q, image) =
                self.image_rotary
                    .qkv(&w, &scaled(&image_state, &image_mod.scale_a)?, &name)?;
            let joint = Kv {
                k: concatenate(&[&prefix.k, &image.k], 2)?,
                v: concatenate(&[&prefix.v, &image.v], 2)?,
            };
            let a = attention_chunks(&q, &joint.k, &joint.v, None, 512)?;
            image_state = finish_block(&w, &name, &image_state, &image_mod, &a)?;
        }
        let shared = widened(self.weights, None)?;
        let scale = gain(&shared.linear(&image_mod.embedding, "norm_out.linear")?)?;
        let velocity = shared.linear(&scaled(&image_state, &scale)?, "proj_out")?;
        velocity.eval()?;
        Ok(velocity)
    }
}

fn evaluate_modulation(m: &Modulation) -> Result<()> {
    // Materialize the outputs before releasing the widened shared weights.
    for a in [&m.scale_a, &m.gate_a, &m.scale_f, &m.gate_f, &m.embedding] {
        a.eval()?;
    }
    Ok(())
}

#[test]
fn blockwise_widening_matches_full_fp32_denoiser_on_cpu() -> Result<()> {
    use crate::{
        denoiser::Denoiser,
        support::reference::values,
        tests::{miniature, random},
    };
    use half::bf16;
    use mlx_rs::{Device, with_device};

    with_device(Device::cpu(), || {
        let text = random(&[1, 2, 128], &mut 81, 2.)
            .as_dtype(Dtype::Bfloat16)?
            .as_dtype(Dtype::Float32)?;
        let sample = random(&[1, 4, 64], &mut 33, 2.)
            .as_dtype(Dtype::Bfloat16)?
            .as_dtype(Dtype::Float32)?;
        let pos = [
            [0; 3],
            [1; 3],
            [2, -1, -1],
            [2, -1, 0],
            [2, 0, -1],
            [2, 0, 0],
        ];
        let weights = miniature("transformer");
        let full = Denoiser::prepare(
            miniature("transformer").widen_bf16(|| Ok(()))?,
            &text,
            &pos,
            2,
            || Ok(()),
        )?;
        for time in [1., bf16::from_f32(0.94).to_f32()] {
            let actual = predict(&weights, &text, &pos, &sample, time, 2)?;
            let expected = full.predict_chunked(&sample, time, 512, || Ok(()))?;
            assert_eq!(actual.dtype(), Dtype::Float32);
            assert!(
                values(&actual)
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(values(&expected).iter().map(|x| x.to_bits()))
            );
        }
        Ok(())
    })
}
