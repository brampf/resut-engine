use mlx_rs::{
    Array, Dtype,
    ops::{conv2d, repeat_axis},
};

use crate::{
    Result,
    ops::{Weights, attention, silu},
};

fn conv(w: &Weights, x: &Array, name: &str, padding: i32) -> Result<Array> {
    let weights = w
        .get(&format!("{name}.weight"))?
        .transpose_axes(&[0, 2, 3, 1])?;
    Ok(conv2d(x, weights, None, (padding, padding), None, None)?
        .add(w.get(&format!("{name}.bias"))?)?)
}

fn group_norm(w: &Weights, x: &Array, name: &str, split: bool) -> Result<Array> {
    let gain = w.get(&format!("{name}.weight"))?.as_dtype(Dtype::Float32)?;
    if split {
        gain.eval()?;
    }
    let shape = x.shape();
    let groups = x
        .as_dtype(Dtype::Float32)?
        .reshape(&[shape[0], shape[1], shape[2], 32, -1])?;
    let mean = groups.mean_axes(&[1, 2, 4], true)?;
    let centered = groups.subtract(mean)?;
    let var = centered.square()?.mean_axes(&[1, 2, 4], true)?;
    if split {
        var.eval()?;
    }
    let norm = centered
        .multiply(var.add(Array::from_f32(1e-6))?.rsqrt()?)?
        .reshape(shape)?;
    let bias = w.get(&format!("{name}.bias"))?.as_dtype(Dtype::Float32)?;
    Ok(norm.multiply(gain)?.add(bias)?.as_dtype(x.dtype())?)
}

fn residual(
    w: &Weights,
    x: &Array,
    name: &str,
    full_resolution_block: Option<usize>,
) -> Result<Array> {
    // Bound live norm and convolution buffers at full resolution. The first
    // block also needs separate waits for its wider 256-channel input.
    let first = full_resolution_block == Some(0);
    let activate = |x: &Array| -> Result<Array> {
        let h = silu(x)?;
        if full_resolution_block.is_some() {
            h.eval()?;
        }
        Ok(h)
    };
    let h = group_norm(w, x, &format!("{name}.norm1"), first)?;
    let h = conv(w, &activate(&h)?, &format!("{name}.conv1"), 1)?;
    if first {
        h.eval()?;
    }
    let h = group_norm(w, &h, &format!("{name}.norm2"), false)?;
    let h = conv(w, &activate(&h)?, &format!("{name}.conv2"), 1)?;
    let shortcut = if x.shape()[3] == h.shape()[3] {
        x.clone()
    } else {
        conv(w, x, &format!("{name}.conv_shortcut"), 0)?
    };
    Ok(shortcut.add(h)?)
}

fn spatial_attention(w: &Weights, x: &Array) -> Result<Array> {
    let name = "decoder.mid_block.attentions.0";
    let shape = x.shape();
    let features = group_norm(w, x, &format!("{name}.group_norm"), false)?
        .reshape(&[shape[0], -1, shape[3]])?;
    let q = w
        .affine(&features, &format!("{name}.to_q"))?
        .expand_dims(1)?;
    let k = w
        .affine(&features, &format!("{name}.to_k"))?
        .expand_dims(1)?;
    let v = w
        .affine(&features, &format!("{name}.to_v"))?
        .expand_dims(1)?;
    let a = attention(&q, &k, &v, None)?.squeeze_axes(&[1])?;
    Ok(x.add(w.affine(&a, &format!("{name}.to_out.0"))?.reshape(shape)?)?)
}

/// Decode BF16 or FP32 NCHW latents with the shared spatial decoder.
pub fn decode(w: &Weights, latent: &Array, input_projection: Option<&str>) -> Result<Array> {
    decode_with_checkpoints(w, latent, input_projection, || Ok(()))
}

pub fn decode_with_checkpoints(
    w: &Weights,
    latent: &Array,
    input_projection: Option<&str>,
    mut checkpoint: impl FnMut() -> Result<()>,
) -> Result<Array> {
    let x = latent.transpose_axes(&[0, 2, 3, 1])?;
    let x = match input_projection {
        Some(name) => conv(w, &x, name, 0)?,
        None => x,
    };
    let x = conv(w, &x, "decoder.conv_in", 1)?;
    let x = residual(w, &x, "decoder.mid_block.resnets.0", None)?;
    let x = spatial_attention(w, &x)?;
    let mut x = residual(w, &x, "decoder.mid_block.resnets.1", None)?;
    x.eval()?;
    checkpoint()?;

    for stage in 0..4 {
        for block in 0..3 {
            x = residual(
                w,
                &x,
                &format!("decoder.up_blocks.{stage}.resnets.{block}"),
                (stage == 3).then_some(block),
            )?;
            x.eval()?;
            checkpoint()?;
        }
        if stage < 3 {
            x = if x.dtype() == Dtype::Float32 {
                repeat_axis::<f32>(repeat_axis::<f32>(x, 2, 1)?, 2, 2)?
            } else {
                repeat_axis::<half::bf16>(repeat_axis::<half::bf16>(x, 2, 1)?, 2, 2)?
            };
            x = conv(
                w,
                &x,
                &format!("decoder.up_blocks.{stage}.upsamplers.0.conv"),
                1,
            )?;
            x.eval()?;
            checkpoint()?;
        }
    }

    let x = group_norm(w, &x, "decoder.conv_norm_out", false)?;
    Ok(conv(w, &silu(&x)?, "decoder.conv_out", 1)?.transpose_axes(&[0, 3, 1, 2])?)
}
