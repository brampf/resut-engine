use crate::{Geometry, Result};
use mlx_rs::{
    Array, Dtype,
    ops::{clip, concatenate, conv2d, repeat_axis},
};
use resut_model_mlx::ops::{Weights, attention, check, silu};

#[derive(Clone)]
pub(crate) struct Stats {
    mean: [f32; 64],
    std: [f32; 64],
}
impl Stats {
    pub(crate) fn parse(bytes: &[u8]) -> Result<Self> {
        let config: serde_json::Value = serde_json::from_slice(bytes)?;
        let vector = |key: &str| -> Result<[f32; 64]> {
            let v: Vec<f32> = serde_json::from_value(config[key].clone())?;
            if !v.iter().all(|n| n.is_finite()) {
                return Err("nonfinite latent statistics".into());
            }
            v.try_into()
                .map_err(|_| "expected 64 latent statistics".into())
        };
        Ok(Self {
            mean: vector("latents_mean")?,
            std: vector("latents_std")?,
        })
    }
}

pub struct Decoder {
    w: Weights,
    stats: Stats,
}
impl Decoder {
    pub(crate) fn new(w: Weights, stats: Stats) -> Self {
        Self { w, stats }
    }

    pub fn unpack(&self, x: &Array, g: Geometry) -> Result<Array> {
        check(
            x,
            &[1, g.tokens() as i32, 64],
            Dtype::Bfloat16,
            "packed decoder sample",
        )?;
        let scaled = x
            .as_dtype(Dtype::Float32)?
            .multiply(Array::from_slice(&self.stats.std, &[64]))?;
        scaled.eval()?;
        Ok(scaled
            .add(Array::from_slice(&self.stats.mean, &[64]))?
            .reshape(&[1, 1, g.rows() as i32, g.columns() as i32, 64])?
            .transpose_axes(&[0, 4, 1, 2, 3])?)
    }

    pub fn decode(
        &self,
        latent: &Array,
        mut checkpoint: impl FnMut() -> Result<()>,
    ) -> Result<Array> {
        if latent.dtype() != Dtype::Float32
            || !matches!(latent.shape(),[1,64,1,h,w] if *h>0 && *w>0)
        {
            return Err("expected FP32 single-frame decoder input".into());
        }
        let w = &self.w;
        let x = latent.squeeze_axes(&[2])?.transpose_axes(&[0, 2, 3, 1])?;
        let x = conv(w, &x, "post_quant_conv")?;
        let x = conv(w, &x, "decoder.conv_in")?;
        let x = residual(w, &x, "decoder.mid_block.resnets.0")?;
        let x = middle(w, &x, &mut checkpoint)?;
        let mut x = residual(w, &x, "decoder.mid_block.resnets.1")?;
        checkpoint()?;
        for stage in 0..2 {
            let blocks = stage_blocks(w, &x, stage, &mut checkpoint)?;
            x = upsample(w, &x, &blocks, stage)?;
            checkpoint()?;
        }
        let blocks = stage_blocks(w, &x, 2, &mut checkpoint)?;
        finish_bands(w, &x, &blocks, 16, checkpoint)
    }
}

// Internally use NHWC, with the singleton frame removed.
fn conv(w: &Weights, x: &Array, name: &str) -> Result<Array> {
    let filter = w
        .get(&format!("{name}.weight"))?
        .transpose_axes(&[0, 2, 3, 1])?;
    let pad = filter.shape()[1] / 2;
    Ok(conv2d(x, filter, None, (pad, pad), None, None)?.add(w.get(&format!("{name}.bias"))?)?)
}

fn normalize(w: &Weights, x: &Array, name: &str) -> Result<Array> {
    let channels = x.shape()[3];
    let norm = mlx_rs::ops::maximum(
        x.square()?.sum_axis(-1, true)?.sqrt()?,
        Array::from_f32(1e-12),
    )?;
    let gamma = w.get(&format!("{name}.gamma"))?.reshape(&[channels])?;
    Ok(x.divide(norm)?
        .multiply(Array::from_f32((channels as f32).sqrt()))?
        .multiply(gamma)?)
}

fn residual(w: &Weights, x: &Array, name: &str) -> Result<Array> {
    let mut h = x.clone();
    for i in [1, 2] {
        let a = silu(&normalize(w, &h, &format!("{name}.norm{i}"))?)?;
        h = conv(w, &a, &format!("{name}.conv{i}"))?;
        h.eval()?;
    }
    let skip = if x.shape()[3] == h.shape()[3] {
        x.clone()
    } else {
        conv(w, x, &format!("{name}.conv_shortcut"))?
    };
    let out = skip.add(h)?;
    out.eval()?;
    Ok(out)
}

fn middle(w: &Weights, x: &Array, mut checkpoint: impl FnMut() -> Result<()>) -> Result<Array> {
    let name = "decoder.mid_block.attentions.0";
    let x_norm = normalize(w, x, &format!("{name}.norm"))?;
    let qkv = conv(w, &x_norm, &format!("{name}.to_qkv"))?
        .reshape(&[1, 1, -1, 3 * x.shape()[3]])?
        .split_equal(3, -1)?;
    let cuts: Vec<_> = (256..qkv[0].shape()[2]).step_by(256).collect();
    let mut rows = Vec::new();
    for q in qkv[0].split_at_indices(&cuts, 2)? {
        let a = attention(&q, &qkv[1], &qkv[2], None)?;
        a.eval()?;
        rows.push(a);
        checkpoint()?;
    }
    let a = concatenate(&rows, 2)?.reshape(x.shape())?;
    Ok(x.add(conv(w, &a, &format!("{name}.proj"))?)?)
}

fn stage_blocks(
    w: &Weights,
    x: &Array,
    stage: usize,
    mut checkpoint: impl FnMut() -> Result<()>,
) -> Result<Array> {
    let mut h = x.clone();
    for i in 0..3 {
        h = residual(w, &h, &format!("decoder.up_blocks.{stage}.resnets.{i}"))?;
        checkpoint()?;
    }
    Ok(h)
}

fn double(x: &Array) -> Result<Array> {
    Ok(repeat_axis::<f32>(repeat_axis::<f32>(x, 2, 1)?, 2, 2)?)
}

fn shortcut(x: &Array, stage: usize) -> Result<Array> {
    let (h, w, c) = (x.shape()[1], x.shape()[2], x.shape()[3]);
    match stage {
        0 | 1 => double(x),
        2 | 3 => {
            let pairs = x.reshape(&[1, h, w, c / 2, 2])?;
            if stage == 2 {
                // Single frame selects the last temporal subslot, channel 2k+1.
                double(&pairs.split_equal(2, -1)?[1].squeeze_axes(&[-1])?)
            } else {
                // Channel 2k+i depends on the output row parity only.
                let y = pairs
                    .transpose_axes(&[0, 1, 4, 2, 3])?
                    .reshape(&[1, 2 * h, w, c / 2])?;
                Ok(repeat_axis::<f32>(y, 2, 2)?)
            }
        }
        _ => Err("no shortcut at the final resolution".into()),
    }
}

fn upsample(w: &Weights, input: &Array, blocks: &Array, stage: usize) -> Result<Array> {
    let h = conv(
        w,
        &double(blocks)?,
        &format!("decoder.up_blocks.{stage}.upsampler.resample.1"),
    )?;
    h.eval()?;
    let x = h.add(shortcut(input, stage)?)?;
    x.eval()?;
    Ok(x)
}

fn rows(x: &Array, start: i32, end: i32) -> Result<Array> {
    let tail = x.split_at_indices(&[start], 1)?.remove(1);
    Ok(tail.split_at_indices(&[end - start], 1)?.remove(0))
}

// Start at the quarter-resolution grid after all global attention. The
// final seven 3x3 convolutions plus the last resampler need eight rows
// of halo. At half resolution add six residual convolutions and the
// preceding resampler: ceil((8/2 + 6 + 1)/2) = 6 source rows per side.
fn finish_bands(
    w: &Weights,
    input: &Array,
    blocks: &Array,
    band: i32,
    mut checkpoint: impl FnMut() -> Result<()>,
) -> Result<Array> {
    let h = input.shape()[1];
    let mut output = Vec::new();
    for start in (0..h).step_by(band as usize) {
        let end = (start + band).min(h);
        let lo = (start - 6).max(0);
        let hi = (end + 6).min(h);
        let x = upsample(w, &rows(input, lo, hi)?, &rows(blocks, lo, hi)?, 2)?;
        let z = stage_blocks(w, &x, 3, &mut checkpoint)?;
        let y = upsample(w, &x, &z, 3)?;
        let y = stage_blocks(w, &y, 4, &mut checkpoint)?;
        let rgba = conv(
            w,
            &silu(&normalize(w, &y, "decoder.norm_out")?)?,
            "decoder.conv_out",
        )?;
        let kept = rows(&rgba, 4 * (start - lo), 4 * (end - lo))?.contiguous()?;
        kept.eval()?;
        output.push(kept);
        checkpoint()?;
    }
    let rgba = concatenate(&output, 1)?.transpose_axes(&[0, 3, 1, 2])?;
    let raw = clip(rgba, (&Array::from_f32(-1.), &Array::from_f32(1.)))?;
    raw.eval()?;
    Ok(raw)
}

pub(crate) fn rgb(raw: &Array) -> Result<Array> {
    let rgb = raw
        .split_at_indices(&[3], 1)?
        .remove(0)
        .transpose_axes(&[0, 2, 3, 1])?;
    let pixels = rgb
        .multiply(Array::from_f32(0.5))?
        .add(Array::from_f32(0.5))?;
    Ok(clip(pixels, (&Array::from_f32(0.), &Array::from_f32(1.)))?)
}

#[cfg(test)]
impl Decoder {
    /// Diagnostic counterpart to unpack, retaining the FP32 trajectory.
    pub(crate) fn unpack_fp32_control(&self, x: &Array, g: Geometry) -> Result<Array> {
        check(
            x,
            &[1, g.tokens() as i32, 64],
            Dtype::Float32,
            "FP32 packed decoder sample",
        )?;
        let scaled = x.multiply(Array::from_slice(&self.stats.std, &[64]))?;
        scaled.eval()?;
        Ok(scaled
            .add(Array::from_slice(&self.stats.mean, &[64]))?
            .reshape(&[1, 1, g.rows() as i32, g.columns() as i32, 64])?
            .transpose_axes(&[0, 4, 1, 2, 3])?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{miniature, random};
    use mlx_rs::{Device, with_device};

    #[test]
    fn shortcut_channels_and_rgb_are_exact() -> Result<()> {
        with_device(Device::cpu(), || {
            let input: Vec<_> = (0..24).map(|i| i as f32).collect();
            let x = Array::from_slice(&input, &[1, 2, 3, 4]);
            for (stage, channels, f) in [(0, 4, 2), (1, 4, 2), (2, 2, 2), (3, 2, 1)] {
                let out = shortcut(&x, stage)?.contiguous()?;
                for r in 0..4 {
                    for c in 0..6 {
                        for k in 0..channels {
                            let z =
                                (4 * f * k + 4 * (f - 1) + 2 * (r % 2) + c % 2) / (f * channels);
                            assert_eq!(
                                out.as_slice::<f32>()[(6 * r + c) * channels + k],
                                input[(r / 2 * 3 + c / 2) * 4 + z]
                            );
                        }
                    }
                }
            }
            let raw = Array::from_slice(&[-1f32, -1., 0., 0., 1., 1., -1., 1.], &[1, 4, 1, 2]);
            assert_eq!(
                rgb(&raw)?.contiguous()?.as_slice::<f32>(),
                &[0., 0.5, 1., 0., 0.5, 1.]
            );
            Ok(())
        })
    }

    #[test]
    fn pixel_norm_and_spatial_attention_match_scalar_arithmetic() -> Result<()> {
        with_device(Device::cpu(), || {
            let w = miniature("vae");
            let name = "decoder.mid_block.attentions.0";
            let x = random(&[1, 1, 3, 16], &mut 2, 1.);
            let mut qkv = [[0f32; 48]; 3];
            let a = |suffix: &str| {
                w.get(&format!("{name}.{suffix}"))
                    .unwrap()
                    .as_slice::<f32>()
            };
            for (row, v) in x.as_slice::<f32>().as_chunks::<16>().0.iter().enumerate() {
                let norm = v.iter().map(|t| t * t).sum::<f32>().sqrt().max(1e-12);
                for (j, p) in qkv[row].iter_mut().enumerate() {
                    *p = a("to_qkv.bias")[j]
                        + (0..16)
                            .map(|k| {
                                v[k] / norm
                                    * 4.
                                    * a("norm.gamma")[k]
                                    * a("to_qkv.weight")[j * 16 + k]
                            })
                            .sum::<f32>();
                }
            }
            let y = middle(&w, &x, || Ok(()))?;
            for i in 0..3 {
                let scores =
                    qkv.map(|v| ((0..16).map(|k| qkv[i][k] * v[16 + k]).sum::<f32>() / 4.).exp());
                for j in 0..16 {
                    let projection = (0..16)
                        .map(|k| {
                            let value = (0..3).map(|p| scores[p] * qkv[p][32 + k]).sum::<f32>()
                                / scores.iter().sum::<f32>();
                            value * a("proj.weight")[j * 16 + k]
                        })
                        .sum::<f32>();
                    let want = x.as_slice::<f32>()[16 * i + j] + a("proj.bias")[j] + projection;
                    assert!((y.as_slice::<f32>()[16 * i + j] - want).abs() < 2e-6);
                }
            }
            Ok(())
        })
    }

    #[test]
    fn miniature_decoder_preserves_latent_order_and_has_no_band_seams() -> Result<()> {
        with_device(Device::cpu(), || {
            let w = miniature("vae");
            let x = random(&[1, 31, 9, 16], &mut 1, 1.);
            let z = stage_blocks(&w, &x, 2, || Ok(()))?;
            let bands = finish_bands(&w, &x, &z, 3, || Ok(()))?;
            let whole = finish_bands(&w, &x, &z, 31, || Ok(()))?;
            let diff = bands.subtract(&whole)?.abs()?.max(None)?.as_slice::<f32>()[0];
            assert!(diff < 1e-5, "{diff}");
            let d = Decoder::new(
                w,
                Stats {
                    mean: std::array::from_fn(|i| i as f32),
                    std: [0.25; 64],
                },
            );
            let g = Geometry::new(256, 256)?;
            let sample = g.initial_sample(42);
            let latent = d.unpack(&sample, g)?.contiguous()?;
            for (i, &v) in latent.as_slice::<f32>().iter().enumerate() {
                let c = i / 256;
                assert_eq!(
                    v,
                    sample.as_slice::<half::bf16>()[i % 256 * 64 + c].to_f32() * 0.25 + c as f32
                );
            }
            let raw = d.decode(&latent, || Ok(()))?;
            assert_eq!(raw.shape(), &[1, 4, 256, 256]);
            assert!(
                raw.contiguous()?
                    .as_slice::<f32>()
                    .iter()
                    .all(|n| (-1.0..=1.0).contains(n))
            );
            Ok(())
        })
    }
}

#[cfg(test)]
#[path = "turbo_gpu.rs"]
mod turbo_gpu;
