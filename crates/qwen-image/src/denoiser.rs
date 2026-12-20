use crate::{ConditioningInput, Geometry, Result};
use half::bf16;
use mlx_rs::{Array, Dtype, fast, ops::concatenate};
use resut_model_mlx::ops::{
    Weights, attention_chunks, check, heads, rotate_pairs, silu, swiglu, unheads,
};

struct Rotary {
    cos: Array,
    sin: Array,
}
impl Rotary {
    fn new(rows: &[[i64; 3]]) -> Result<Self> {
        let mut angles = Vec::with_capacity(rows.len() * 64);
        for row in rows {
            for (&p, half) in row.iter().zip([8, 28, 28]) {
                for j in 0..half {
                    angles.push(p as f32 * 10000_f32.powf(-(j as f32) / half as f32));
                }
            }
        }
        let a = Array::from_slice(&angles, &[rows.len() as i32, 64]);
        Ok(Self {
            cos: a.cos()?,
            sin: a.sin()?,
        })
    }

    fn qkv(&self, w: &Weights, x: &Array, name: &str) -> Result<(Array, Kv)> {
        let project = |axis: &str| {
            heads(
                &w.linear(x, &format!("{name}.attn.to_{axis}"))?,
                x.shape()[2] / 128,
            )
        };
        let rotated = |axis: &str| {
            let norm = w.rms(&project(axis)?, &format!("{name}.attn.norm_{axis}"), 1e-6)?;
            rotate_pairs(&norm, &self.cos, &self.sin)
        };
        Ok((
            rotated("q")?,
            Kv {
                k: rotated("k")?,
                v: project("v")?,
            },
        ))
    }
}

struct Kv {
    k: Array,
    v: Array,
}
struct Modulation {
    scale_a: Array,
    gate_a: Array,
    scale_f: Array,
    gate_f: Array,
    embedding: Array,
}

fn time_features(time: bf16) -> Result<Array> {
    let z = 1000. * time.to_f32();
    let angles: [f32; 128] = std::array::from_fn(|j| z * (-10000_f32.ln() * j as f32 / 128.).exp());
    let a = Array::from_slice(&angles, &[1, 128]);
    Ok(concatenate(&[a.cos()?, a.sin()?], -1)?.as_dtype(Dtype::Bfloat16)?)
}

fn gain(scale: &Array) -> Result<Array> {
    Ok(scale.add(Array::from_f32(1.).as_dtype(Dtype::Bfloat16)?)?)
}

impl Modulation {
    fn new(w: &Weights, time: bf16) -> Result<Self> {
        let x = w.linear(
            &time_features(time)?,
            "time_text_embed.timestep_embedder.linear_1",
        )?;
        let embedding = silu(&w.linear(&silu(&x)?, "time_text_embed.timestep_embedder.linear_2")?)?;
        let parts = w.linear(&embedding, "modulation.1")?.split_equal(4, -1)?;
        let gate = |x: &Array| -> Result<Array> {
            Ok(mlx_rs::ops::tanh(x.as_dtype(Dtype::Float32)?)?.as_dtype(Dtype::Bfloat16)?)
        };
        Ok(Self {
            scale_a: gain(&parts[0])?,
            gate_a: gate(&parts[1])?,
            scale_f: gain(&parts[2])?,
            gate_f: gate(&parts[3])?,
            embedding,
        })
    }
}

fn caption(w: &Weights, x: &Array) -> Result<Array> {
    let gain = w
        .get("txt_in.text_norm.weight")?
        .as_dtype(Dtype::Float32)?
        .add(Array::from_f32(1.))?;
    let x = fast::rms_norm(x.as_dtype(Dtype::Float32)?, None, 1e-6)?
        .multiply(gain)?
        .as_dtype(Dtype::Bfloat16)?;
    let x = w.linear(&x, "txt_in.in_layer")?.as_dtype(Dtype::Float32)?;
    let cubic = x
        .square()?
        .multiply(&x)?
        .multiply(Array::from_f32(0.044715))?;
    let t = mlx_rs::ops::tanh(
        x.add(cubic)?
            .multiply(Array::from_f32((2. / std::f32::consts::PI).sqrt()))?,
    )?;
    let gelu = x
        .multiply(Array::from_f32(0.5))?
        .multiply(t.add(Array::from_f32(1.))?)?;
    w.linear(&gelu.as_dtype(Dtype::Bfloat16)?, "txt_in.out_layer")
}

fn scaled(x: &Array, scale: &Array) -> Result<Array> {
    Ok(fast::layer_norm(x, None, None, 1e-6)?.multiply(scale)?)
}

fn finish_block(
    w: &Weights,
    name: &str,
    x: &Array,
    m: &Modulation,
    attended: &Array,
) -> Result<Array> {
    let a = w.linear(&unheads(attended)?, &format!("{name}.attn.to_out.0"))?;
    let y = x.add(m.gate_a.multiply(a)?)?;
    y.eval()?;
    let f = scaled(&y, &m.scale_f)?;
    let gate = w.linear(&f, &format!("{name}.img_mlp.gate_layer"))?;
    let value = w.linear(&f, &format!("{name}.img_mlp.proj"))?;
    let f = w.linear(&swiglu(&gate, &value)?, &format!("{name}.img_mlp.out"))?;
    let out = y.add(m.gate_f.multiply(f)?)?;
    out.eval()?;
    Ok(out)
}

fn causal(n: i32) -> Array {
    let valid: Vec<_> = (0..n).flat_map(|i| (0..n).map(move |j| j <= i)).collect();
    Array::from_slice(&valid, &[1, 1, n, n])
}

/// Text cannot see image keys and always uses E(0). Its block outputs and
/// rotated key/value prefixes therefore depend only on this request's caption.
pub struct Denoiser {
    w: Weights,
    image: Rotary,
    prefix: Vec<Kv>,
}

impl Denoiser {
    pub(crate) fn new(
        w: Weights,
        text: &Array,
        input: &ConditioningInput,
        g: Geometry,
        checkpoint: impl FnMut() -> Result<()>,
    ) -> Result<Self> {
        check(
            text,
            &[1, input.retained() as i32, 4096],
            Dtype::Bfloat16,
            "text states",
        )?;
        Self::prepare(w, text, &input.joint_positions(g), 32, checkpoint)
    }

    fn prepare(
        w: Weights,
        text: &Array,
        positions: &[[i64; 3]],
        layers: usize,
        mut checkpoint: impl FnMut() -> Result<()>,
    ) -> Result<Self> {
        let n = text.shape()[1];
        let (text_pos, image_pos) = positions.split_at(n as usize);
        let rotary = Rotary::new(text_pos)?;
        let mask = causal(n);
        let mut x = caption(&w, text)?;
        let m = Modulation::new(&w, bf16::ZERO)?;
        let mut prefix = Vec::with_capacity(layers);
        for layer in 0..layers {
            let name = format!("transformer_blocks.{layer}");
            let (q, kv) = rotary.qkv(&w, &scaled(&x, &m.scale_a)?, &name)?;
            let a = attention_chunks(&q, &kv.k, &kv.v, Some(&mask), 512)?;
            x = finish_block(&w, &name, &x, &m, &a)?;
            prefix.push(kv);
            checkpoint()?;
        }
        Ok(Self {
            w,
            image: Rotary::new(image_pos)?,
            prefix,
        })
    }

    pub fn predict(
        &self,
        sample: &Array,
        time: bf16,
        mut checkpoint: impl FnMut() -> Result<()>,
    ) -> Result<Array> {
        check(
            sample,
            &[1, self.image.cos.shape()[0], 64],
            Dtype::Bfloat16,
            "image sample",
        )?;
        let w = &self.w;
        let m = Modulation::new(w, time)?;
        let mut x = w.linear(sample, "img_in")?;
        for (layer, prefix) in self.prefix.iter().enumerate() {
            let name = format!("transformer_blocks.{layer}");
            let (q, image) = self.image.qkv(w, &scaled(&x, &m.scale_a)?, &name)?;
            let joint = Kv {
                k: concatenate(&[&prefix.k, &image.k], 2)?,
                v: concatenate(&[&prefix.v, &image.v], 2)?,
            };
            let a = attention_chunks(&q, &joint.k, &joint.v, None, 512)?;
            x = finish_block(w, &name, &x, &m, &a)?;
            checkpoint()?;
        }
        let scale = gain(&w.linear(&m.embedding, "norm_out.linear")?)?;
        let velocity = w.linear(&scaled(&x, &scale)?, "proj_out")?;
        velocity.eval()?;
        Ok(velocity)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{miniature, random};

    #[test]
    fn caption_gain_and_time_modulation_match_scalar_rounding() -> Result<()> {
        mlx_rs::with_device(mlx_rs::Device::cpu(), || {
            let b = |v| bf16::from_f32(v).to_f32();
            let mut arrays = std::collections::HashMap::new();
            let mut put = |name: &str, shape: &[i32], data: &[f32]| {
                arrays.insert(
                    format!("{name}.weight"),
                    Array::from_slice(data, shape)
                        .as_dtype(Dtype::Bfloat16)
                        .unwrap(),
                );
            };
            put("txt_in.text_norm", &[2], &[0.25, -0.5]);
            for name in ["txt_in.in_layer", "txt_in.out_layer"] {
                put(name, &[2, 2], &[1., 0., 0., 1.]);
            }
            let mut first = [0.; 256];
            first[0] = 1.;
            put(
                "time_text_embed.timestep_embedder.linear_1",
                &[1, 256],
                &first,
            );
            put("time_text_embed.timestep_embedder.linear_2", &[1, 1], &[2.]);
            put("modulation.1", &[4, 1], &[1., -0.5, 0.25, 2.]);
            let w = Weights::from_named_arrays(arrays);
            let x = Array::from_slice(&[3f32, -4.], &[1, 1, 2]).as_dtype(Dtype::Bfloat16)?;
            let want = [3. * 1.25, -4. * 0.5].map(|v| {
                let z = b(v / (12.5_f32 + 1e-6).sqrt());
                bf16::from_f32(
                    z * 0.5
                        * (1.
                            + ((2. / std::f32::consts::PI).sqrt() * (z + 0.044715 * z * z * z))
                                .tanh()),
                )
            });
            assert_eq!(caption(&w, &x)?.as_slice::<bf16>(), want);
            let m = Modulation::new(&w, bf16::ZERO)?;
            let act = |v: f32| b(v / (1. + (-v).exp()));
            let e = act(2. * act(1.));
            for (a, value) in [
                (&m.scale_a, 1. + e),
                (&m.gate_a, (-0.5 * e).tanh()),
                (&m.scale_f, 1. + 0.25 * e),
                (&m.gate_f, (2. * e).tanh()),
            ] {
                assert_eq!(a.as_slice::<bf16>(), [bf16::from_f32(value)]);
            }
            Ok(())
        })
    }

    #[test]
    fn prefix_reuse_matches_joint_masked_blocks_across_steps() -> Result<()> {
        mlx_rs::with_device(mlx_rs::Device::cpu(), || {
            let text = random(&[1, 3, 128], &mut 88, 2.).as_dtype(Dtype::Bfloat16)?;
            let pos = [
                [0; 3],
                [1; 3],
                [2; 3],
                [3, -1, -1],
                [3, -1, 0],
                [3, 0, -1],
                [3, 0, 0],
            ];
            let d = Denoiser::prepare(miniature("transformer"), &text, &pos, 2, || Ok(()))?;
            let rotary = Rotary::new(&pos)?;
            let w = &d.w;
            let mt = Modulation::new(w, bf16::ZERO)?;
            let mask: Vec<_> = (0..7)
                .flat_map(|i| (0..7).map(move |j| i >= 3 || j <= i))
                .collect();
            let mask = Array::from_slice(&mask, &[1, 1, 7, 7]);
            for (time, mut seed) in [(bf16::ONE, 44), (bf16::from_f32(0.23), 93)] {
                let sample = random(&[1, 4, 64], &mut seed, 2.).as_dtype(Dtype::Bfloat16)?;
                let got = d.predict(&sample, time, || Ok(()))?;
                let mi = Modulation::new(w, time)?;
                let mut t = caption(w, &text)?;
                let mut x = w.linear(&sample, "img_in")?;
                for layer in 0..2 {
                    let name = format!("transformer_blocks.{layer}");
                    let both =
                        concatenate(&[scaled(&t, &mt.scale_a)?, scaled(&x, &mi.scale_a)?], 1)?;
                    let (q, kv) = rotary.qkv(w, &both, &name)?;
                    let full = resut_model_mlx::ops::attention(&q, &kv.k, &kv.v, Some(&mask))?;
                    let chunked = attention_chunks(&q, &kv.k, &kv.v, Some(&mask), 2)?;
                    assert_eq!(full.as_slice::<bf16>(), chunked.as_slice::<bf16>());
                    let a = full.split_at_indices(&[3], 2)?;
                    t = finish_block(w, &name, &t, &mt, &a[0])?;
                    x = finish_block(w, &name, &x, &mi, &a[1])?;
                }
                let scale = gain(&w.linear(&mi.embedding, "norm_out.linear")?)?;
                let want = w.linear(&scaled(&x, &scale)?, "proj_out")?;
                assert!(got.as_slice::<bf16>().iter().all(|n| n.is_finite()));
                assert_eq!(got.as_slice::<bf16>(), want.as_slice::<bf16>());
            }
            Ok(())
        })
    }

    #[test]
    fn time_and_three_axis_pairs_follow_scalar_phases() -> Result<()> {
        mlx_rs::with_device(mlx_rs::Device::cpu(), || {
            let time = bf16::from_f32(0.725);
            let f = time_features(time)?;
            for j in 0..128 {
                let a = 1000. * time.to_f32() * (-10000_f32.ln() * j as f32 / 128.).exp();
                for (i, v) in [(j, a.cos()), (128 + j, a.sin())] {
                    assert_eq!(f.as_slice::<bf16>()[i], bf16::from_f32(v));
                }
            }
            let r = Rotary::new(&[[7, -5, 2]])?;
            let v = random(&[1, 1, 1, 128], &mut 81, 1.).as_dtype(Dtype::Bfloat16)?;
            let out = rotate_pairs(&v, &r.cos, &r.sin)?;
            for (start, p, n) in [(0, 7., 8), (8, -5., 28), (36, 2., 28)] {
                for j in 0..n {
                    let i = 2 * (start + j);
                    let (s, c) = (p * 10000_f32.powf(-(j as f32) / n as f32)).sin_cos();
                    let a = v.as_slice::<bf16>()[i].to_f32();
                    let b = v.as_slice::<bf16>()[i + 1].to_f32();
                    assert_eq!(
                        &out.as_slice::<bf16>()[i..i + 2],
                        &[bf16::from_f32(a * c - b * s), bf16::from_f32(b * c + a * s)]
                    );
                }
            }
            Ok(())
        })
    }
}
