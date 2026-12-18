//! Single-image BF16 inference for the pinned Z-Image-Turbo bundle.
#![forbid(unsafe_code)]

mod denoiser;
mod inputs;
pub mod service;

use std::path::{Path, PathBuf};

use resut_contracts::QuantizedBits;

use mlx_rs::{Array, Dtype, ops::clip};
pub use resut_model_mlx::Result;
use resut_model_mlx::{invalid, ops, ops::Weights};

pub use denoiser::DenoiserInput;
pub use inputs::{ConditioningInput, Geometry, PromptTokenizer, Schedule};

pub const MODEL: &str = "Tongyi-MAI/Z-Image-Turbo";
pub const REVISION: &str = "f332072aa78be7aecdf3ee76d5c247082da564a6";
const TRANSFORMER_SHARDS: &[&str] = &[
    "transformer/diffusion_pytorch_model-00001-of-00003.safetensors",
    "transformer/diffusion_pytorch_model-00002-of-00003.safetensors",
    "transformer/diffusion_pytorch_model-00003-of-00003.safetensors",
];
const ROLES: &str = include_str!("../../../docs/specs/z-image-turbo-tensor-roles.tsv");

#[derive(Debug)]
pub struct Precision {
    pub text_encoder: Dtype,
    pub denoiser: Dtype,
    pub scheduler: Dtype,
    pub vae: Dtype,
    pub pixels: Dtype,
}

pub const PRECISION: Precision = Precision {
    text_encoder: Dtype::Bfloat16,
    denoiser: Dtype::Bfloat16,
    scheduler: Dtype::Float32,
    vae: Dtype::Bfloat16,
    pixels: Dtype::Float32,
};

#[derive(Clone, Copy)]
pub enum Boundary {
    TextEncoder,
    DenoiserFrame(usize),
    DenoiserTime(usize),
    Denoiser(usize),
    Scheduler(usize),
    VaeInput,
    VaeDecode,
}

pub struct Pipeline {
    tokenizer: PromptTokenizer,
    text: Weights,
    transformer: Weights,
    vae: Weights,
}

pub fn entry_path(root: &Path) -> PathBuf {
    resut_model_store::model_entry_path(root, MODEL, REVISION)
        .expect("pinned Z-Image bundle is in the model catalog")
}

impl Pipeline {
    /// Open the pinned G6a conversion in a caller-verified local store.
    /// The caller owns stream selection and residency.
    pub fn from_verified_store(root: &Path) -> Result<Self> {
        Self::open(root, None)
    }

    pub fn from_verified_affine_store(root: &Path, bits: QuantizedBits) -> Result<Self> {
        Self::open(root, Some(bits))
    }

    fn open(root: &Path, packed: Option<QuantizedBits>) -> Result<Self> {
        let (converted, tokenizer_path) = resut_model_store::runtime_paths(
            root,
            service::PROFILE.model,
            service::PROFILE.revision,
            packed,
        )?;
        let load = |assets: &[&str]| Weights::load(&converted, assets, ROLES, Dtype::Bfloat16);
        Ok(Self {
            tokenizer: PromptTokenizer::load(&tokenizer_path)?,
            text: load(&[
                "text_encoder/model-00001-of-00003.safetensors",
                "text_encoder/model-00002-of-00003.safetensors",
            ])?,
            transformer: if let Some(bits) = packed {
                Weights::load_affine(&converted, TRANSFORMER_SHARDS, ROLES, bits)?
            } else {
                load(TRANSFORMER_SHARDS)?
            },
            vae: load(&["vae/diffusion_pytorch_model.safetensors"])?,
        })
    }

    fn materialize_weights(&self, mut checkpoint: impl FnMut() -> Result<()>) -> Result<()> {
        for weights in [&self.text, &self.transformer, &self.vae] {
            weights.materialize(&mut checkpoint)?;
        }
        Ok(())
    }

    pub fn encode(&self, input: &ConditioningInput) -> Result<Array> {
        let count = input
            .attention_mask
            .iter()
            .take_while(|&&valid| valid)
            .count();
        if count == 0
            || input.token_ids.len() != inputs::TEXT_LENGTH
            || input.attention_mask.len() != input.token_ids.len()
            || input.attention_mask[count..].iter().any(|&valid| valid)
            || input.token_ids.iter().any(|&id| id >= 151936)
        {
            return Err(invalid(
                "expected valid Qwen tokens and a right-padded mask",
            ));
        }
        let [hidden] = resut_model_mlx::qwen3::encode(
            &self.text,
            &input.token_ids,
            &input.attention_mask,
            &[34],
        )?
        .try_into()
        .expect("one Qwen tap");
        let positions: Vec<_> = (0..count as i32).collect();
        Ok(hidden
            .squeeze_axes(&[0])?
            .take_axis(Array::from_slice(&positions, &[count as i32]), 0)?)
    }

    pub fn predict(&self, input: DenoiserInput<'_>) -> Result<Array> {
        denoiser::predict(&self.transformer, input)
    }

    pub fn decode(&self, latent: &Array) -> Result<Array> {
        if !matches!(latent.shape(), [1, 16, h, w] if *h > 0 && *w > 0)
            || latent.dtype() != PRECISION.vae
        {
            return Err(invalid(
                "decoder expects a positive 16-channel NCHW BF16 latent",
            ));
        }
        resut_model_mlx::vae::decode(&self.vae, latent, None)
    }

    /// Run one image at guidance scale zero from explicit FP32 noise.
    /// The observer receives native stage outputs and can interrupt the run.
    pub fn run(
        &self,
        prompt: &str,
        geometry: Geometry,
        steps: u16,
        noise: &Array,
        mut observe: impl FnMut(Boundary, &Array) -> Result<()>,
    ) -> Result<Array> {
        ops::check(
            noise,
            &geometry.noise_shape(),
            PRECISION.scheduler,
            "initial sample",
        )?;
        let schedule = Schedule::new(steps)?;
        let conditioning = self.encode(&self.tokenizer.encode(prompt)?)?;
        observe(Boundary::TextEncoder, &conditioning)?;
        let mut sample = noise.clone();
        for (step, &time) in schedule.timesteps.iter().enumerate() {
            let latent = sample
                .squeeze_axes(&[0])?
                .expand_dims(1)?
                .as_dtype(PRECISION.denoiser)?;
            let model_time = Schedule::model_time(time);
            observe(Boundary::DenoiserFrame(step), &latent)?;
            observe(Boundary::DenoiserTime(step), &model_time)?;
            let raw = self.predict(DenoiserInput {
                latent: &latent,
                conditioning: &conditioning,
                time: &model_time,
            })?;
            observe(Boundary::Denoiser(step), &raw)?;
            let velocity = raw
                .squeeze_axes(&[1])?
                .expand_dims(0)?
                .as_dtype(PRECISION.scheduler)?
                .negative()?;
            sample = schedule.update(step, time, &sample, &velocity)?;
            sample.eval()?;
            observe(Boundary::Scheduler(step), &sample)?;
        }
        let latent = decoder_input(&sample)?;
        observe(Boundary::VaeInput, &latent)?;
        let raw = self.decode(&latent)?;
        observe(Boundary::VaeDecode, &raw)?;
        let rgb = raw
            .as_dtype(PRECISION.pixels)?
            .add(Array::from_f32(1.0))?
            .multiply(Array::from_f32(0.5))?
            .transpose_axes(&[0, 2, 3, 1])?;
        Ok(clip(rgb, (&Array::from_f32(0.0), &Array::from_f32(1.0)))?)
    }
}

/// Apply the pinned solver-to-decoder transform to an FP32 NCHW sample.
pub fn decoder_input(sample: &Array) -> Result<Array> {
    if !matches!(sample.shape(), [1, 16, h, w] if *h > 0 && *w > 0)
        || sample.dtype() != PRECISION.scheduler
    {
        return Err(invalid(
            "expected a positive 16-channel NCHW FP32 solver sample",
        ));
    }
    let shift = Array::from_f32(0.1159)
        .as_dtype(PRECISION.vae)?
        .as_dtype(Dtype::Float32)?;
    Ok(sample
        .as_dtype(PRECISION.vae)?
        .as_dtype(Dtype::Float32)?
        .divide(Array::from_f32(0.3611))?
        .as_dtype(PRECISION.vae)?
        .as_dtype(Dtype::Float32)?
        .add(shift)?
        .as_dtype(PRECISION.vae)?)
}
