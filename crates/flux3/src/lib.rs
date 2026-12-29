//! Single-image inference for the pinned FLUX 3 Image Klein distilled profile.
#![forbid(unsafe_code)]

mod inputs;
mod noise;
pub mod service;

pub use inputs::{
    ConditioningInput, Geometry, PACKED_FEATURES, PromptTokenizer, STEPS, Schedule, TEXT_LIMIT,
};

mod denoiser;
pub use denoiser::Denoiser;

use mlx_rs::{
    Array, Dtype,
    ops::{clip, concatenate},
};
use resut_contracts::ComponentRole;
use resut_model_mapped::{self as mapped, p7::StagedWeights};
pub use resut_model_mlx::Result;
use resut_model_mlx::{
    ops::{self, Weights},
    qwen3, vae,
};
use resut_model_store::{FLUX3, open_staged_weights, runtime_paths};
use std::path::{Path, PathBuf};

const ROLES: &str = include_str!("../../../docs/specs/flux3-image-klein-tensor-roles.tsv");

/// The caller holds the store read lease until this handle and its weights are dropped.
pub struct Pipeline {
    source: Source,
    tokenizer: PromptTokenizer,
    staged: StagedWeights,
}

enum Source {
    Store { root: PathBuf, converted: PathBuf },
    Cache(resut_model_store::CachedWeights),
}

pub enum Boundary<'a> {
    Checkpoint,
    TextEncoder(&'a Array),
    Denoiser(usize, &'a Array),
    Scheduler(usize, &'a Array),
    VaeDecode(&'a Array),
}

impl Pipeline {
    pub fn from_verified_store(root: &Path) -> Result<Self> {
        let (converted, path) = runtime_paths(root, &FLUX3)?;
        Ok(Self {
            source: Source::Store {
                root: root.into(),
                converted,
            },
            tokenizer: PromptTokenizer::load(&path)?,
            staged: StagedWeights::new()?,
        })
    }

    pub fn tokenize(&self, caption: &str) -> Result<ConditioningInput> {
        self.tokenizer.encode(caption)
    }

    pub fn release_kept_weights(&self) -> bool {
        self.staged.release()
    }

    fn component(
        &self,
        role: ComponentRole,
        names: &[&str],
        dtype: Dtype,
        checkpoint: impl FnMut() -> Result<()>,
    ) -> Result<Weights> {
        // Retaining both BF16 stages alongside the widened transformer
        // would exceed the existing widening allowance.
        self.staged.component(
            role,
            role == ComponentRole::Transformer,
            |mode| match &self.source {
                Source::Store { root, converted } => {
                    if (mode.buffered() || dtype == Dtype::Bfloat16)
                        && let Some(shards) =
                            open_staged_weights(role, root, &FLUX3, mode.buffered())?
                    {
                        mapped::load_shards(shards.iter(), mode, checkpoint)
                    } else {
                        Weights::load(converted, names, ROLES, dtype)
                    }
                }
                Source::Cache(weights) => {
                    mapped::load_shards(weights.shards(role), mode, checkpoint)
                }
            },
        )
    }

    pub fn encode(
        &self,
        input: &ConditioningInput,
        mut checkpoint: impl FnMut() -> Result<()>,
    ) -> Result<Array> {
        let w = self
            .component(
                ComponentRole::TextEncoder,
                &[
                    "text_encoder/model-00001-of-00002.safetensors",
                    "text_encoder/model-00002-of-00002.safetensors",
                ],
                Dtype::Bfloat16,
                &mut checkpoint,
            )?
            .widen_bf16(&mut checkpoint)?;
        let positions: Vec<_> = input.position_ids.iter().map(|&p| [p as i32]).collect();
        let mask: Vec<_> = input.attention_mask.iter().map(|&v| v == 1).collect();
        let outputs = qwen3::encode_positioned(
            &w,
            &input.token_ids,
            &mask,
            &[3, 7, 11, 15, 19, 23, 27, 31],
            qwen3::Rotary {
                positions: &positions,
                base: 5_000_000.,
                prefix: "model.language_model",
            },
            checkpoint,
        )?;
        let caption = concatenate(&outputs, -1)?;
        caption.eval()?;
        Ok(caption)
    }

    pub fn denoiser(
        &self,
        caption: &Array,
        text: &[[f32; 4]],
        image: &[[f32; 4]],
        mut checkpoint: impl FnMut() -> Result<()>,
    ) -> Result<Denoiser> {
        let w = self
            .component(
                ComponentRole::Transformer,
                &[
                    "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
                    "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
                ],
                Dtype::Bfloat16,
                &mut checkpoint,
            )?
            .widen_bf16(checkpoint)?;
        Denoiser::new(w, caption, text, image)
    }

    pub fn decoder(&self) -> Result<Decoder> {
        Ok(Decoder(self.component(
            ComponentRole::Vae,
            &["vae/diffusion_pytorch_model.safetensors"],
            Dtype::Float32,
            || Ok(()),
        )?))
    }

    pub fn run(
        &self,
        input: &ConditioningInput,
        geometry: Geometry,
        noise: &Array,
        mut observe: impl FnMut(Boundary<'_>) -> Result<()>,
    ) -> Result<Array> {
        ops::check(
            noise,
            &[1, geometry.tokens(), 128],
            Dtype::Float32,
            "initial sample",
        )?;
        self.staged.begin_job();
        let schedule = Schedule::new(STEPS as u16)?;
        let mut sample = noise.clone();
        {
            let caption = self.encode(input, || observe(Boundary::Checkpoint))?;
            observe(Boundary::TextEncoder(&caption))?;
            let denoiser = self.denoiser(
                &caption,
                &input.text_positions(),
                &geometry.image_positions(),
                || observe(Boundary::Checkpoint),
            )?;
            drop(caption);
            for (step, &times) in schedule.model_times.iter().enumerate() {
                let v = denoiser.predict(&sample, times, || observe(Boundary::Checkpoint))?;
                v.eval()?;
                observe(Boundary::Denoiser(step, &v))?;
                sample = schedule.update(step, schedule.timesteps[step], &sample, &v)?;
                sample.eval()?;
                observe(Boundary::Scheduler(step, &sample))?;
            }
        }
        let decoder = self.decoder()?;
        let latent = decoder.unpack(&sample, geometry)?;
        let raw = decoder.decode(&latent, || observe(Boundary::Checkpoint))?;
        observe(Boundary::VaeDecode(&raw))?;
        let rgb = raw
            .multiply(Array::from_f32(0.5))?
            .add(Array::from_f32(0.5))?
            .transpose_axes(&[0, 2, 3, 1])?;
        Ok(clip(rgb, (&Array::from_f32(0.), &Array::from_f32(1.)))?)
    }
}

impl Geometry {
    /// Preserve the primary BF16 realization, then widen exactly as in the FP32 witness.
    pub fn initial_sample(self, seed: u64) -> Result<Array> {
        Ok(
            Array::from_slice(&self.noise(seed), &[1, self.tokens(), 128])
                .as_dtype(Dtype::Float32)?,
        )
    }
}

impl Schedule {
    pub fn update(
        &self,
        step: usize,
        time: f32,
        sample: &Array,
        velocity: &Array,
    ) -> Result<Array> {
        if self.timesteps.get(step) != Some(&time) {
            return Err("scheduler time does not match step".into());
        }
        if sample.dtype() != Dtype::Float32
            || velocity.dtype() != Dtype::Float32
            || sample.shape() != velocity.shape()
        {
            return Err("expected matching FP32 sample and velocity".into());
        }
        let delta = Array::from_f32(self.sigmas[step + 1] - self.sigmas[step]);
        Ok(sample.add(velocity.multiply(delta)?)?)
    }
}

pub struct Decoder(Weights);
impl Decoder {
    pub fn unpack(&self, x: &Array, g: Geometry) -> Result<Array> {
        ops::check(
            x,
            &[1, g.tokens(), 128],
            Dtype::Float32,
            "packed decoder input",
        )?;
        let std = self
            .0
            .get("bn.running_var")?
            .add(Array::from_f32(0.0001))?
            .sqrt()?;
        let mean = self.0.get("bn.running_mean")?;
        let x = x.multiply(std)?.add(mean)?;
        let (h, w) = (g.rows(), g.columns());
        Ok(x.reshape(&[1, h, w, 32, 2, 2])?
            .transpose_axes(&[0, 3, 1, 4, 2, 5])?
            .reshape(&[1, 32, 2 * h, 2 * w])?)
    }

    pub fn decode(&self, x: &Array, checkpoint: impl FnMut() -> Result<()>) -> Result<Array> {
        if x.dtype() != Dtype::Float32 || !matches!(x.shape(),[1,32,h,w] if *h>0 && *w>0) {
            return Err("expected FP32 NCHW decoder latent".into());
        }
        let raw = vae::decode_with_checkpoints(&self.0, x, Some("post_quant_conv"), checkpoint)?;
        raw.eval()?;
        Ok(raw)
    }
}
