//! Single-image BF16 inference for the pinned FLUX.2 Klein 4B bundle.
#![deny(unsafe_code)]

mod inputs;
mod ops;
pub mod service;

pub use inputs::{ConditioningInput, Geometry, PromptTokenizer, Schedule, text_positions};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

fn invalid(message: impl Into<String>) -> Box<dyn std::error::Error + Send + Sync> {
    std::io::Error::new(std::io::ErrorKind::InvalidData, message.into()).into()
}

mod denoiser;
mod text;
mod vae;

use mlx_rs::{Array, Dtype};
use ops::Weights;
use std::path::Path;

pub use denoiser::DenoiserInput;

pub const PRECISION: Precision = Precision {
    text_encoder: Dtype::Bfloat16,
    denoiser: Dtype::Bfloat16,
    scheduler: Dtype::Bfloat16,
    vae: Dtype::Bfloat16,
    pixels: Dtype::Float32,
};

#[derive(Debug)]
pub struct Precision {
    pub text_encoder: Dtype,
    pub denoiser: Dtype,
    pub scheduler: Dtype,
    pub vae: Dtype,
    pub pixels: Dtype,
}

pub struct Pipeline {
    tokenizer: PromptTokenizer,
    text: Weights,
    transformer: Weights,
    vae: Weights,
}

pub enum Boundary {
    TextEncoder,
    Denoiser(usize),
    Scheduler(usize),
    VaeDecode,
}

impl Pipeline {
    /// Open the pinned G5a entry in a caller-verified local store. Uses only
    /// read operations. The caller owns stream selection and residency.
    pub fn from_verified_store(root: &Path) -> Result<Self> {
        let entry = resut_model_store::pinned_entry_path(root);
        let converted = entry.join("converted");
        Ok(Self {
            tokenizer: PromptTokenizer::load(&entry.join("original/tokenizer/tokenizer.json"))?,
            text: Weights::load(
                &converted,
                &[
                    "text_encoder/model-00001-of-00002.safetensors",
                    "text_encoder/model-00002-of-00002.safetensors",
                ],
            )?,
            transformer: Weights::load(
                &converted,
                &["transformer/diffusion_pytorch_model.safetensors"],
            )?,
            vae: Weights::load(&converted, &["vae/diffusion_pytorch_model.safetensors"])?,
        })
    }

    /// Complete lazy CPU-stream reads before reporting full model residency.
    pub(crate) fn materialize_weights(
        &self,
        mut checkpoint: impl FnMut() -> Result<()>,
    ) -> Result<()> {
        for weights in [&self.text, &self.transformer, &self.vae] {
            weights.materialize(&mut checkpoint)?;
        }
        Ok(())
    }

    pub fn encode(&self, input: &ConditioningInput) -> Result<Array> {
        text::encode(&self.text, input)
    }

    pub fn predict(&self, input: DenoiserInput<'_>) -> Result<Array> {
        denoiser::predict(&self.transformer, input)
    }

    pub fn decode(&self, latent: &Array) -> Result<Array> {
        vae::decode(&self.vae, latent)
    }

    /// Run one image from an explicit BF16 packed initial sample. The returned
    /// pixels are normalized FP32 NHWC. The observer sees the original stage
    /// outputs and can reject a run or capture them for comparison.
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
            &[1, geometry.tokens(), 128],
            Dtype::Bfloat16,
            "initial sample",
        )?;
        let schedule = Schedule::new(geometry, steps)?;
        let text_positions = text_positions();
        let image_positions = geometry.image_positions();
        let conditioning = self.encode(&self.tokenizer.encode(prompt)?)?;
        observe(Boundary::TextEncoder, &conditioning)?;
        let mut sample = noise.clone();
        for (step, &time) in schedule.timesteps.iter().enumerate() {
            let prediction = self.predict(DenoiserInput {
                latent: &sample,
                conditioning: &conditioning,
                time: &Schedule::model_time(time),
                image_positions: &image_positions,
                text_positions: &text_positions,
            })?;
            observe(Boundary::Denoiser(step), &prediction)?;
            sample = schedule.update(step, time, &sample, &prediction)?;
            sample.eval()?;
            observe(Boundary::Scheduler(step), &sample)?;
        }
        let latent = vae::unpack(&self.vae, &sample, geometry)?;
        let raw = self.decode(&latent)?;
        observe(Boundary::VaeDecode, &raw)?;
        vae::pixels(&raw)
    }
}
