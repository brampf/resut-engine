use mlx_rs::{Array, Dtype, fast, ops::concatenate};

use crate::{
    Result,
    ops::{Weights, attention, check, heads, phases, rotate_pairs, silu, swiglu, unheads},
};

const HEADS: i32 = 24;
const WIDTH: i32 = 3072;

pub struct DenoiserInput<'a> {
    pub latent: &'a Array,
    pub conditioning: &'a Array,
    pub time: &'a Array,
    pub image_positions: &'a [[i32; 4]],
    pub text_positions: &'a [[i32; 4]],
}

struct Modulation<'a> {
    shift: &'a Array,
    scale: &'a Array,
    gate: &'a Array,
}

impl<'a> Modulation<'a> {
    fn new(parts: &'a [Array]) -> Self {
        Self {
            shift: &parts[0],
            scale: &parts[1],
            gate: &parts[2],
        }
    }

    fn input(&self, x: &Array) -> Result<Array> {
        modulate(x, self.scale, self.shift)
    }

    fn residual(&self, x: &Array, update: &Array) -> Result<Array> {
        Ok(x.add(self.gate.multiply(update)?)?)
    }
}

fn modulate(x: &Array, scale: &Array, shift: &Array) -> Result<Array> {
    let one = Array::from_f32(1.0).as_dtype(x.dtype())?;
    Ok(fast::layer_norm(x, None, None, 1e-6)?
        .multiply(scale.add(one)?)?
        .add(shift)?)
}

fn time_condition(w: &Weights, time: &Array) -> Result<Array> {
    let time = time
        .multiply(Array::from_f32(1000.0).as_dtype(time.dtype())?)?
        .as_dtype(Dtype::Float32)?;
    let freq: Vec<f32> = (0..128)
        .map(|j| 10000.0_f32.powf(-(j as f32) / 128.0))
        .collect();
    let angles = time.multiply(Array::from_slice(&freq, &[1, 128]))?;
    let features = concatenate(&[angles.cos()?, angles.sin()?], -1)?.as_dtype(Dtype::Bfloat16)?;
    let inner = w.linear(&features, "time_guidance_embed.timestep_embedder.linear_1")?;
    w.linear(
        &silu(&inner)?,
        "time_guidance_embed.timestep_embedder.linear_2",
    )
}

struct DualStream<'a> {
    state: Array,
    attention: Modulation<'a>,
    feedforward: Modulation<'a>,
}

impl DualStream<'_> {
    fn project(&self, w: &Weights, prefix: &str, caption: bool) -> Result<[Array; 3]> {
        let input = self.attention.input(&self.state)?;
        let (projections, norms) = if caption {
            (
                ["add_q_proj", "add_k_proj", "add_v_proj"],
                ["norm_added_q", "norm_added_k"],
            )
        } else {
            (["to_q", "to_k", "to_v"], ["norm_q", "norm_k"])
        };
        let q = heads(
            &w.linear(&input, &format!("{prefix}.{}", projections[0]))?,
            HEADS,
        )?;
        let k = heads(
            &w.linear(&input, &format!("{prefix}.{}", projections[1]))?,
            HEADS,
        )?;
        let v = heads(
            &w.linear(&input, &format!("{prefix}.{}", projections[2]))?,
            HEADS,
        )?;
        Ok([
            w.rms(&q, &format!("{prefix}.{}", norms[0]), 1e-6)?,
            w.rms(&k, &format!("{prefix}.{}", norms[1]), 1e-6)?,
            v,
        ])
    }

    fn update(&mut self, w: &Weights, a: &Array, output: &str, ff: &str) -> Result<()> {
        self.state = self
            .attention
            .residual(&self.state, &w.linear(a, output)?)?;
        let f = self.feedforward.input(&self.state)?;
        let halves = w
            .linear(&f, &format!("{ff}.linear_in"))?
            .split_equal(2, -1)?;
        let f = swiglu(&halves[0], &halves[1])?;
        let f = w.linear(&f, &format!("{ff}.linear_out"))?;
        self.state = self.feedforward.residual(&self.state, &f)?;
        self.state.eval()?;
        Ok(())
    }
}

pub(crate) fn predict(w: &Weights, input: DenoiserInput<'_>) -> Result<Array> {
    let text_len = input.text_positions.len() as i32;
    let image_len = input.image_positions.len() as i32;
    check(
        input.latent,
        &[1, image_len, 128],
        Dtype::Bfloat16,
        "denoiser latent",
    )?;
    check(
        input.conditioning,
        &[1, text_len, 7680],
        Dtype::Bfloat16,
        "denoiser conditioning",
    )?;
    check(input.time, &[1], Dtype::Bfloat16, "denoiser time")?;
    let positions = [input.text_positions, input.image_positions].concat();
    let (cos, sin) = phases(&positions, 32, 2000.0)?;

    let time = silu(&time_condition(w, input.time)?)?;
    let img = w
        .linear(&time, "double_stream_modulation_img.linear")?
        .split_equal(6, -1)?;
    let txt = w
        .linear(&time, "double_stream_modulation_txt.linear")?
        .split_equal(6, -1)?;
    let join = w
        .linear(&time, "single_stream_modulation.linear")?
        .split_equal(3, -1)?;
    let joint = Modulation::new(&join);
    let mut image = DualStream {
        state: w.linear(input.latent, "x_embedder")?,
        attention: Modulation::new(&img),
        feedforward: Modulation::new(&img[3..]),
    };
    let mut text = DualStream {
        state: w.linear(input.conditioning, "context_embedder")?,
        attention: Modulation::new(&txt),
        feedforward: Modulation::new(&txt[3..]),
    };

    for layer in 0..5 {
        let prefix = format!("transformer_blocks.{layer}");
        let attn = format!("{prefix}.attn");
        let [iq, ik, iv] = image.project(w, &attn, false)?;
        let [tq, tk, tv] = text.project(w, &attn, true)?;
        let q = rotate_pairs(&concatenate(&[tq, iq], 2)?, &cos, &sin)?;
        let k = rotate_pairs(&concatenate(&[tk, ik], 2)?, &cos, &sin)?;
        let v = concatenate(&[tv, iv], 2)?;
        let a = unheads(&attention(&q, &k, &v, None)?)?.split_at_indices(&[text_len], 1)?;
        text.update(
            w,
            &a[0],
            &format!("{attn}.to_add_out"),
            &format!("{prefix}.ff_context"),
        )?;
        image.update(
            w,
            &a[1],
            &format!("{attn}.to_out.0"),
            &format!("{prefix}.ff"),
        )?;
    }

    let mut x = concatenate(&[text.state, image.state], 1)?;
    for layer in 0..20 {
        let prefix = format!("single_transformer_blocks.{layer}.attn");
        let packed = w
            .linear(&joint.input(&x)?, &format!("{prefix}.to_qkv_mlp_proj"))?
            .split_at_indices(&[WIDTH, 2 * WIDTH, 3 * WIDTH, 6 * WIDTH], -1)?;
        let q = w.rms(
            &heads(&packed[0], HEADS)?,
            &format!("{prefix}.norm_q"),
            1e-6,
        )?;
        let k = w.rms(
            &heads(&packed[1], HEADS)?,
            &format!("{prefix}.norm_k"),
            1e-6,
        )?;
        let v = heads(&packed[2], HEADS)?;
        let q = rotate_pairs(&q, &cos, &sin)?;
        let k = rotate_pairs(&k, &cos, &sin)?;
        let a = unheads(&attention(&q, &k, &v, None)?)?;
        let f = swiglu(&packed[3], &packed[4])?;
        let update = w.linear(&concatenate(&[a, f], -1)?, &format!("{prefix}.to_out"))?;
        x = joint.residual(&x, &update)?;
        x.eval()?;
    }

    let parts = x.split_at_indices(&[text_len], 1)?;
    let scale_shift = w.linear(&time, "norm_out.linear")?.split_equal(2, -1)?;
    let output = modulate(&parts[1], &scale_shift[0], &scale_shift[1])?;
    w.linear(&output, "proj_out")
}
