use half::bf16;
use mlx_rs::transforms::compile::compile;
use mlx_rs::{Array, Dtype, fast, ops::concatenate};
use resut_model_mlx::{
    Result,
    ops::{Weights, attention, check, heads, silu, unheads},
};

pub struct Denoiser {
    weights: Weights,
    caption: Array,
    text: Rotary,
    image: Rotary,
    joint: Rotary,
}

struct Rotary {
    cos: Array,
    sin: Array,
}

impl Rotary {
    fn new(rows: &[[f32; 4]]) -> Result<Self> {
        let frequencies: [f32; 16] = std::array::from_fn(|j| 10000_f32.powf(-(j as f32) / 16.));
        let angles: Vec<_> = rows
            .iter()
            .flatten()
            .flat_map(|p| frequencies.map(|f| f * p))
            .collect();
        let a = Array::from_slice(&angles, &[rows.len() as i32, 64]);
        Ok(Self {
            cos: a.cos()?,
            sin: a.sin()?,
        })
    }

    fn project(&self, w: &Weights, x: &Array, name: &str, axis: &str) -> Result<Array> {
        let n = x.shape()[1];
        let a = w
            .linear(x, &format!("{name}.attn.to_{axis}"))?
            .reshape(&[1, n, 24, 128])?;
        // Unlike Qwen, gain and adjacent-pair rotation both precede rounding.
        let gain = w
            .get(&format!("{name}.attn.norm_{axis}.weight"))?
            .as_dtype(Dtype::Float32)?;
        let qk = fast::rms_norm(a.as_dtype(Dtype::Float32)?, Some(&gain), 1e-6)?;
        let mut pairs = qk.reshape(&[1, n, 24, 64, 2])?.split_equal(2, -1)?;
        pairs.push(self.cos.reshape(&[1, n, 1, 64, 1])?);
        pairs.push(self.sin.reshape(&[1, n, 1, 64, 1])?);
        let mut rotate = compile(
            |args: &[Array]| -> mlx_rs::error::Result<Vec<Array>> {
                let (a, b, c, s) = (&args[0], &args[1], &args[2], &args[3]);
                Ok(vec![
                    a.multiply(c)?
                        .subtract(b.multiply(s)?)?
                        .as_dtype(Dtype::Bfloat16)?,
                    b.multiply(c)?
                        .add(a.multiply(s)?)?
                        .as_dtype(Dtype::Bfloat16)?,
                ])
            },
            true,
        );
        Ok(concatenate(&rotate(&pairs)?, -1)?
            .reshape(&[1, n, 24, 128])?
            .swap_axes(1, 2)?)
    }

    fn branches(&self, w: &Weights, name: &str, x: &Array) -> Result<Array> {
        let q = self.project(w, x, name, "q")?;
        let k = self.project(w, x, name, "k")?;
        let v = heads(&w.linear(x, &format!("{name}.attn.to_v"))?, 24)?;
        let a = unheads(&attention(&q, &k, &v, None)?)?;
        let a = w.linear(&a, &format!("{name}.attn.to_out.0"))?;
        let ff = w
            .linear(x, &format!("{name}.ff.linear_in"))?
            .split_equal(2, -1)?;
        // Fuse the pointwise work on the two strided views. Keep the SiLU
        // rounding boundary before the BF16 multiplication.
        let mut activate = compile(
            |(gate, value): (&Array, &Array)| {
                let g = gate.as_dtype(Dtype::Float32)?;
                g.multiply(mlx_rs::ops::sigmoid(&g)?)?
                    .as_dtype(Dtype::Bfloat16)?
                    .multiply(value)
            },
            true,
        );
        let f = w.linear(
            &activate((&ff[0], &ff[1]))?,
            &format!("{name}.ff.linear_out"),
        )?;

        Ok(a.add(f)?)
    }
}

fn time(w: &Weights, name: &str, a: bf16) -> Result<Array> {
    let z = bf16::from_f32(a.to_f32() * 1000.).to_f32();
    let angles: [f32; 128] = std::array::from_fn(|j| z * (-10000_f32.ln() * j as f32 / 128.).exp());
    let a = Array::from_slice(&angles, &[1, 128]);
    let features = concatenate(&[a.cos()?, a.sin()?], -1)?.as_dtype(Dtype::Bfloat16)?;
    let h = w.linear(&features, &format!("{name}.linear_1"))?;
    w.linear(&silu(&h)?, &format!("{name}.linear_2"))
}

fn modulate(x: &Array, scale: &Array, shift: &Array) -> Result<Array> {
    let gain = scale.add(Array::from_slice(&[bf16::ONE], &[1]))?;
    Ok(fast::layer_norm(x, None, None, 1e-6)?
        .multiply(gain)?
        .add(shift)?)
}

struct Stream {
    x: Array,
    shift: Array,
    scale: Array,
    gate: Array,
}

impl Stream {
    fn new(w: &Weights, phase: &str, stream: &str, e: &Array, x: Array) -> Result<Self> {
        let parts = w
            .linear(e, &format!("{phase}_stream_modulations.{stream}.linear"))?
            .split_equal(3, -1)?;
        Ok(Self {
            x,
            shift: parts[0].clone(),
            scale: parts[1].clone(),
            gate: parts[2].clone(),
        })
    }

    fn input(&self) -> Result<Array> {
        modulate(&self.x, &self.scale, &self.shift)
    }

    fn add(&mut self, update: &Array) -> Result<()> {
        self.x = self.x.add(self.gate.multiply(update)?)?;
        Ok(())
    }
}

impl Denoiser {
    pub(crate) fn new(
        weights: Weights,
        conditioning: &Array,
        text: &[[f32; 4]],
        image: &[[f32; 4]],
    ) -> Result<Self> {
        check(
            conditioning,
            &[1, text.len() as i32, 20480],
            Dtype::Bfloat16,
            "text features",
        )?;
        let caption = weights.linear(conditioning, "context_embedder")?;
        caption.eval()?;
        let text = Rotary::new(text)?;
        let image = Rotary::new(image)?;
        let joint = Rotary {
            cos: concatenate(&[&text.cos, &image.cos], 0)?,
            sin: concatenate(&[&text.sin, &image.sin], 0)?,
        };
        Ok(Self {
            weights,
            caption,
            text,
            image,
            joint,
        })
    }

    pub fn predict(
        &self,
        sample: &Array,
        times: (bf16, bf16),
        mut checkpoint: impl FnMut() -> Result<()>,
    ) -> Result<Array> {
        let w = &self.weights;
        check(
            sample,
            &[1, self.image.cos.shape()[0], 128],
            Dtype::Bfloat16,
            "sample",
        )?;
        let dest = time(w, "target_timestep_embedder", times.1)?;
        let ei = silu(&time(w, "timestep_embedder", times.0)?.add(&dest)?)?;
        let et = silu(&time(w, "timestep_embedder", bf16::ZERO)?.add(&dest)?)?;
        let mut t = Stream::new(w, "early", "txt", &et, self.caption.clone())?;
        let mut i = Stream::new(
            w,
            "early",
            "image",
            &ei,
            w.linear(sample, "x_embedders.image")?,
        )?;
        for (stream, rotary, prefix) in [
            (&mut t, &self.text, "txt_mode_blocks"),
            (&mut i, &self.image, "mode_blocks.image"),
        ] {
            for layer in 0..5 {
                stream.add(&rotary.branches(
                    w,
                    &format!("{prefix}.{layer}"),
                    &stream.input()?,
                )?)?;
                stream.x.eval()?;
            }
            checkpoint()?;
        }
        let mut t = Stream::new(w, "single", "txt", &et, t.x)?;
        let mut i = Stream::new(w, "single", "image", &ei, i.x)?;
        for layer in 0..28 {
            let input = concatenate(&[t.input()?, i.input()?], 1)?;
            let sum =
                self.joint
                    .branches(w, &format!("single_transformer_blocks.{layer}"), &input)?;
            let updates = sum.split_at_indices(&[self.caption.shape()[1]], 1)?;
            t.add(&updates[0])?;
            i.add(&updates[1])?;
            mlx_rs::transforms::eval([&t.x, &i.x])?;
            if layer % 4 == 3 {
                checkpoint()?;
            }
        }
        let head = w.linear(&ei, "norm_out.linear")?.split_equal(2, -1)?;
        w.linear(&modulate(&i.x, &head[0], &head[1])?, "proj_out")
    }
}
