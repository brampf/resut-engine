#[cfg(test)]
#[path = "precision_review.rs"]
mod precision_review;

use mlx_rs::{
    Array, Dtype, fast,
    ops::{addmm, broadcast_to, concatenate, tanh},
};

use crate::{
    Result, invalid,
    ops::{Weights, attention, check, heads, rotate_pairs, silu, swiglu, unheads},
};

const WIDTH: i32 = 3840;
const ALIGNMENT: i32 = 32;

pub struct DenoiserInput<'a> {
    pub latent: &'a Array,
    pub conditioning: &'a Array,
    pub time: &'a Array,
}

fn aligned(len: i32) -> i32 {
    (len + ALIGNMENT - 1) & !(ALIGNMENT - 1)
}

fn pad(tokens: Array, placeholder: &Array) -> Result<Array> {
    let len = tokens.shape()[0];
    let padding = aligned(len) - len;
    let tokens = if padding == 0 {
        tokens
    } else {
        concatenate(&[tokens, broadcast_to(placeholder, &[padding, WIDTH])?], 0)?
    };
    Ok(tokens.expand_dims(0)?)
}

fn phases(positions: impl IntoIterator<Item = [i32; 3]>) -> (Array, Array) {
    let frequencies = [32, 48, 48].map(|width| {
        (0..width / 2)
            .map(|j| 256_f64.powf(-2.0 * f64::from(j) / f64::from(width)))
            .collect::<Vec<_>>()
    });
    let (cos, sin): (Vec<_>, Vec<_>) = positions
        .into_iter()
        .flat_map(|position| {
            position
                .into_iter()
                .zip(&frequencies)
                .flat_map(|(p, axis)| {
                    axis.iter().map(move |f| {
                        let (s, c) = (f64::from(p) * f).sin_cos();
                        (c as f32, s as f32)
                    })
                })
        })
        .unzip();
    let shape = [cos.len() as i32 / 64, 64];
    (
        Array::from_slice(&cos, &shape),
        Array::from_slice(&sin, &shape),
    )
}

fn affine(w: &Weights, x: &Array, name: &str) -> Result<Array> {
    if w.is_packed_q8(name) {
        return w.affine(x, name);
    }
    let bias = w.get(&format!("{name}.bias"))?;
    let weight = w.get(&format!("{name}.weight"))?.transpose()?;
    if x.dtype() == Dtype::Bfloat16 && x.size() == weight.shape()[0] as usize {
        // The single-row BF16 path rounds the product before adding the bias.
        // Widen the operands so the conditioning maps round only once.
        Ok(addmm(
            bias.as_dtype(Dtype::Float32)?,
            x.as_dtype(Dtype::Float32)?,
            weight.as_dtype(Dtype::Float32)?,
            None,
            None,
        )?
        .as_dtype(x.dtype())?)
    } else {
        Ok(addmm(bias, x, &weight, None, None)?)
    }
}

fn time_embedding(w: &Weights, time: &Array, dtype: Dtype) -> Result<Array> {
    let frequencies: Vec<_> = (0..128)
        .map(|j| (-10000_f32.ln() * j as f32 / 128.0).exp())
        .collect();
    let angles = time
        .multiply(Array::from_f32(1000.0))?
        .multiply(Array::from_slice(&frequencies, &[128]))?;
    let features = concatenate(&[angles.cos()?, angles.sin()?], 0)?
        .reshape(&[1, 256])?
        .as_dtype(dtype)?;
    let hidden = silu(&affine(w, &features, "t_embedder.mlp.0")?)?;
    affine(w, &hidden, "t_embedder.mlp.2")
}

fn attend(w: &Weights, x: &Array, name: &str, (cos, sin): &(Array, Array)) -> Result<Array> {
    let q = heads(&w.linear(x, &format!("{name}.to_q"))?, 30)?;
    let k = heads(&w.linear(x, &format!("{name}.to_k"))?, 30)?;
    let v = heads(&w.linear(x, &format!("{name}.to_v"))?, 30)?;
    let q = rotate_pairs(&w.rms(&q, &format!("{name}.norm_q"), 1e-5)?, cos, sin)?;
    let k = rotate_pairs(&w.rms(&k, &format!("{name}.norm_k"), 1e-5)?, cos, sin)?;
    let x = unheads(&attention(&q, &k, &v, None)?)?;
    w.linear(&x, &format!("{name}.to_out.0"))
}

fn block(
    w: &Weights,
    x: &Array,
    name: &str,
    phases: &(Array, Array),
    time: Option<&Array>,
) -> Result<Array> {
    let modulation = time
        .map(|time| -> Result<_> {
            affine(w, time, &format!("{name}.adaLN_modulation.0"))?
                .split_equal(4, -1)
                .map_err(Into::into)
        })
        .transpose()?;
    let scale = |x: Array, index: usize| -> Result<Array> {
        match &modulation {
            Some(parts) => {
                let one = Array::from_f32(1.0).as_dtype(x.dtype())?;
                Ok(x.multiply(parts[index].add(one)?)?)
            }
            None => Ok(x),
        }
    };
    let gate = |x: Array, index: usize| -> Result<Array> {
        match &modulation {
            Some(parts) => {
                Ok(x.multiply(tanh(parts[index].as_dtype(Dtype::Float32)?)?.as_dtype(x.dtype())?)?)
            }
            None => Ok(x),
        }
    };

    let h = scale(w.rms(x, &format!("{name}.attention_norm1"), 1e-5)?, 0)?;
    let a = attend(w, &h, &format!("{name}.attention"), phases)?;
    let a = gate(w.rms(&a, &format!("{name}.attention_norm2"), 1e-5)?, 1)?;
    let x = x.add(a)?;
    let h = scale(w.rms(&x, &format!("{name}.ffn_norm1"), 1e-5)?, 2)?;
    let f = swiglu(
        &w.linear(&h, &format!("{name}.feed_forward.w1"))?,
        &w.linear(&h, &format!("{name}.feed_forward.w3"))?,
    )?;
    let f = w.linear(&f, &format!("{name}.feed_forward.w2"))?;
    let f = gate(w.rms(&f, &format!("{name}.ffn_norm2"), 1e-5)?, 3)?;
    let x = x.add(f)?;
    x.eval()?;
    Ok(x)
}

fn image_embedding(w: &Weights, latent: &Array, rows: i32, columns: i32) -> Result<Array> {
    let count = rows * columns;
    let patches = latent
        .reshape(&[16, rows, 2, columns, 2])?
        .transpose_axes(&[1, 3, 2, 4, 0])?
        .reshape(&[count, 64])?;
    pad(
        affine(w, &patches, "all_x_embedder.2-1")?,
        w.get("x_pad_token")?,
    )
}

fn caption_embedding(w: &Weights, conditioning: &Array) -> Result<Array> {
    let caption = w.rms(conditioning, "cap_embedder.0", 1e-5)?;
    pad(
        affine(w, &caption, "cap_embedder.1")?,
        w.get("cap_pad_token")?,
    )
}

fn image_positions(
    rows: i32,
    columns: i32,
    caption_length: i32,
) -> impl Iterator<Item = [i32; 3]> + Clone {
    let count = rows * columns;
    let first_axis = aligned(caption_length) + 1;
    (0..aligned(count)).map(move |i| {
        if i < count {
            [first_axis, i / columns, i % columns]
        } else {
            [0, 0, 0]
        }
    })
}

fn caption_positions(length: i32) -> impl Iterator<Item = [i32; 3]> + Clone {
    (1..=aligned(length)).map(|i| [i, 0, 0])
}

pub(crate) fn predict(w: &Weights, input: DenoiserInput<'_>) -> Result<Array> {
    let dtype = w.get("all_x_embedder.2-1.weight")?.dtype();
    let [16, 1, h, width] = *input.latent.shape() else {
        return Err(invalid("expected one 16-channel denoiser frame"));
    };
    let (rows, columns) = (h / 2, width / 2);
    if h % 2 != 0 || width % 2 != 0 || !(1..=512).contains(&rows) || !(1..=512).contains(&columns) {
        return Err(invalid("denoiser frame does not fit the rotary grid"));
    }
    let [length, 2560] = *input.conditioning.shape() else {
        return Err(invalid("expected a sequence of 2560-wide caption features"));
    };
    if !(1..=512).contains(&length) {
        return Err(invalid("caption length is outside the tokenizer limit"));
    }
    for (x, name) in [(input.latent, "frame"), (input.conditioning, "caption")] {
        check(x, x.shape(), dtype, name)?;
    }
    check(input.time, &[1], Dtype::Float32, "model time")?;

    let count = rows * columns;
    let mut image = image_embedding(w, input.latent, rows, columns)?;
    let mut caption = caption_embedding(w, input.conditioning)?;

    let image_positions = image_positions(rows, columns, length);
    let caption_positions = caption_positions(length);
    let image_phases = phases(image_positions.clone());
    let caption_phases = phases(caption_positions.clone());
    let time = time_embedding(w, input.time, dtype)?;
    for layer in 0..2 {
        image = block(
            w,
            &image,
            &format!("noise_refiner.{layer}"),
            &image_phases,
            Some(&time),
        )?;
        caption = block(
            w,
            &caption,
            &format!("context_refiner.{layer}"),
            &caption_phases,
            None,
        )?;
    }
    let phases = phases(image_positions.chain(caption_positions));
    let mut joint = concatenate(&[image, caption], 1)?;
    for layer in 0..30 {
        joint = block(w, &joint, &format!("layers.{layer}"), &phases, Some(&time))?;
    }

    let scale = affine(w, &silu(&time)?, "all_final_layer.2-1.adaLN_modulation.1")?
        .add(Array::from_f32(1.0).as_dtype(dtype)?)?;
    let image = joint.take_axis(
        Array::from_slice(&(0..count).collect::<Vec<_>>(), &[count]),
        1,
    )?;
    let image = fast::layer_norm(&image, None, None, 1e-6)?.multiply(scale)?;
    let patches = affine(w, &image, "all_final_layer.2-1.linear")?;
    Ok(patches
        .reshape(&[rows, columns, 2, 2, 16])?
        .transpose_axes(&[4, 0, 2, 1, 3])?
        .reshape(&[16, 1, h, width])?)
}
