use mlx_rs::{Array, Dtype, ops::clip};

use crate::{
    Geometry, Result, invalid,
    ops::{Weights, check},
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

pub(crate) fn decode(w: &Weights, latent: &Array) -> Result<Array> {
    if !matches!(latent.shape(), [1, 32, h, w] if *h > 0 && *w > 0)
        || latent.dtype() != Dtype::Bfloat16
    {
        return Err(invalid(
            "decoder expects a positive 32-channel NCHW BF16 latent",
        ));
    }
    resut_model_mlx::vae::decode(w, latent, Some("post_quant_conv"))
}

pub(crate) fn pixels(raw: &Array) -> Result<Array> {
    let rgb = raw
        .as_dtype(Dtype::Float32)?
        .add(Array::from_f32(1.0))?
        .multiply(Array::from_f32(0.5))?
        .transpose_axes(&[0, 2, 3, 1])?;
    Ok(clip(rgb, (&Array::from_f32(0.0), &Array::from_f32(1.0)))?)
}
