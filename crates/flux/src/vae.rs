use mlx_rs::{
    Array, Dtype,
    ops::{clip, conv2d, repeat_axis},
};

use crate::{
    Geometry, Result, invalid,
    ops::{Weights, attention, check, silu},
};

pub(crate) fn unpack(w: &Weights, x: &Array, geometry: Geometry) -> Result<Array> {
    check(
        x,
        &[1, geometry.tokens(), 128],
        Dtype::Bfloat16,
        "packed decoder input",
    )?;
    let eps = Array::from_f32(0.0001).as_dtype(x.dtype())?;
    let std = w.get("bn.running_var")?.add(eps)?.sqrt()?;
    let x = x.multiply(std)?.add(w.get("bn.running_mean")?)?;
    let (h, width) = (geometry.rows(), geometry.columns());
    Ok(x.reshape(&[1, h, width, 32, 2, 2])?
        .transpose_axes(&[0, 3, 1, 4, 2, 5])?
        .reshape(&[1, 32, 2 * h, 2 * width])?)
}

fn conv(w: &Weights, x: &Array, name: &str, padding: i32) -> Result<Array> {
    let weights = w
        .get(&format!("{name}.weight"))?
        .transpose_axes(&[0, 2, 3, 1])?;
    Ok(conv2d(x, weights, None, (padding, padding), None, None)?
        .add(w.get(&format!("{name}.bias"))?)?)
}

fn group_norm(w: &Weights, x: &Array, name: &str) -> Result<Array> {
    let shape = x.shape();
    let groups = x
        .as_dtype(Dtype::Float32)?
        .reshape(&[shape[0], shape[1], shape[2], 32, -1])?;
    let mean = groups.mean_axes(&[1, 2, 4], true)?;
    let centered = groups.subtract(mean)?;
    let var = centered.square()?.mean_axes(&[1, 2, 4], true)?;
    let norm = centered
        .multiply(var.add(Array::from_f32(1e-6))?.rsqrt()?)?
        .reshape(shape)?;
    let gain = w.get(&format!("{name}.weight"))?.as_dtype(Dtype::Float32)?;
    let bias = w.get(&format!("{name}.bias"))?.as_dtype(Dtype::Float32)?;
    Ok(norm.multiply(gain)?.add(bias)?.as_dtype(x.dtype())?)
}

fn residual(w: &Weights, x: &Array, name: &str) -> Result<Array> {
    let h = group_norm(w, x, &format!("{name}.norm1"))?;
    let h = conv(w, &silu(&h)?, &format!("{name}.conv1"), 1)?;
    let h = group_norm(w, &h, &format!("{name}.norm2"))?;
    let h = conv(w, &silu(&h)?, &format!("{name}.conv2"), 1)?;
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
    let features =
        group_norm(w, x, &format!("{name}.group_norm"))?.reshape(&[shape[0], -1, shape[3]])?;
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

pub(crate) fn decode(w: &Weights, latent: &Array) -> Result<Array> {
    if !matches!(latent.shape(), [1, 32, h, w] if *h > 0 && *w > 0)
        || latent.dtype() != Dtype::Bfloat16
    {
        return Err(invalid(
            "decoder expects a positive 32-channel NCHW BF16 latent",
        ));
    }
    let x = latent.transpose_axes(&[0, 2, 3, 1])?;
    let x = conv(w, &x, "post_quant_conv", 0)?;
    let x = conv(w, &x, "decoder.conv_in", 1)?;
    let x = residual(w, &x, "decoder.mid_block.resnets.0")?;
    let x = spatial_attention(w, &x)?;
    let mut x = residual(w, &x, "decoder.mid_block.resnets.1")?;
    x.eval()?;

    for stage in 0..4 {
        for block in 0..3 {
            x = residual(w, &x, &format!("decoder.up_blocks.{stage}.resnets.{block}"))?;
            x.eval()?;
        }
        if stage < 3 {
            x = repeat_axis::<half::bf16>(repeat_axis::<half::bf16>(x, 2, 1)?, 2, 2)?;
            x = conv(
                w,
                &x,
                &format!("decoder.up_blocks.{stage}.upsamplers.0.conv"),
                1,
            )?;
            x.eval()?;
        }
    }

    let x = group_norm(w, &x, "decoder.conv_norm_out")?;
    Ok(conv(w, &silu(&x)?, "decoder.conv_out", 1)?.transpose_axes(&[0, 3, 1, 2])?)
}

pub(crate) fn pixels(raw: &Array) -> Result<Array> {
    let rgb = raw
        .as_dtype(Dtype::Float32)?
        .add(Array::from_f32(1.0))?
        .multiply(Array::from_f32(0.5))?
        .transpose_axes(&[0, 2, 3, 1])?;
    Ok(clip(rgb, (&Array::from_f32(0.0), &Array::from_f32(1.0)))?)
}
