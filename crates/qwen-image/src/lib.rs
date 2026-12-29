//! Single-image Qwen-Image-2.1 inference. Each learned component has a separate lifetime.
#![forbid(unsafe_code)]

mod decoder;
mod denoiser;
mod inputs;
mod noise;
pub mod service;
#[cfg(test)]
#[path = "../tests/support/mod.rs"]
pub mod support;
#[cfg(test)]
mod tests;
pub mod turbo;

pub use decoder::Decoder;
pub use denoiser::Denoiser;
pub use inputs::*;
pub use resut_model_mlx::Result;

use mlx_rs::{Array, Dtype};
use resut_contracts::ComponentRole;
use resut_model_mapped::load_direct;
use resut_model_mlx::{
    ops::{self, Weights},
    qwen3,
};
use resut_model_store::{
    Bundle, CachedWeights, QWEN_IMAGE, QWEN_IMAGE_TURBO, open_direct_weights, runtime_paths,
};
use std::path::{Path, PathBuf};

#[cfg(test)]
const ROLES: &str = include_str!("../../../docs/specs/qwen-image-2.1-tensor-roles.tsv");
const VAE_CONFIG: &str = "vae/config.json";

#[derive(Clone, Copy)]
enum Variant {
    Base,
    Turbo,
}

impl Variant {
    fn bundle(self) -> &'static Bundle {
        match self {
            Self::Base => &QWEN_IMAGE,
            Self::Turbo => &QWEN_IMAGE_TURBO,
        }
    }

    fn schedule(self, geometry: Geometry) -> Schedule {
        match self {
            Self::Base => Schedule::new(geometry),
            Self::Turbo => Schedule::turbo(),
        }
    }
}

pub struct Pipeline {
    variant: Variant,
    source: Source,
    tokenizer: PromptTokenizer,
    stats: Box<decoder::Stats>,
}

enum Source {
    Store(PathBuf),
    Cache(CachedWeights),
}

pub enum Boundary<'a> {
    Checkpoint,
    TextEncoder(&'a Array),
    Denoiser(usize, &'a Array),
    Scheduler(usize, &'a Array),
    VaeDecode(&'a Array),
}

impl Pipeline {
    /// The caller verifies the pin and holds the read lease across generation.
    fn load(variant: Variant, cache: Option<CachedWeights>, root: &Path) -> Result<Self> {
        if let Some(weights) = cache {
            if weights.model() != variant.bundle().model {
                return Err("Qwen weights belong to a different checkpoint".into());
            }
            return Ok(Self {
                variant,
                tokenizer: PromptTokenizer::from_bytes(&weights.tokenizer)?,
                stats: Box::new(decoder::Stats::parse(
                    weights
                        .configs
                        .get(VAE_CONFIG)
                        .ok_or("missing decoder configuration")?,
                )?),
                source: Source::Cache(weights),
            });
        }
        let (_, path) = runtime_paths(root, variant.bundle())?;
        let runtime = path
            .parent()
            .and_then(Path::parent)
            .ok_or("invalid processor directory")?;
        Ok(Self {
            variant,
            tokenizer: PromptTokenizer::from_bytes(&std::fs::read(&path)?)?,
            stats: Box::new(decoder::Stats::parse(&std::fs::read(
                runtime.join(VAE_CONFIG),
            )?)?),
            source: Source::Store(root.into()),
        })
    }

    pub fn tokenize(&self, prompt: &str) -> Result<ConditioningInput> {
        self.tokenizer.encode(prompt)
    }

    fn component(
        &self,
        role: ComponentRole,
        checkpoint: impl FnMut() -> Result<()>,
    ) -> Result<Weights> {
        match &self.source {
            Source::Cache(weights) => load_direct(weights.shards(role), checkpoint),
            Source::Store(root) => {
                let shards = open_direct_weights(role, root, self.variant.bundle())?;
                load_direct(shards.iter(), checkpoint)
            }
        }
    }

    pub fn encode(
        &self,
        input: &ConditioningInput,
        mut checkpoint: impl FnMut() -> Result<()>,
    ) -> Result<Array> {
        let w = self.component(ComponentRole::TextEncoder, &mut checkpoint)?;
        language(&w, input, checkpoint)
    }

    pub fn denoiser(
        &self,
        caption: &Array,
        input: &ConditioningInput,
        g: Geometry,
        mut checkpoint: impl FnMut() -> Result<()>,
    ) -> Result<Denoiser> {
        let w = self.component(ComponentRole::Transformer, &mut checkpoint)?;
        Denoiser::new(w, caption, input, g, checkpoint)
    }

    pub fn decoder(&self, mut checkpoint: impl FnMut() -> Result<()>) -> Result<Decoder> {
        let weights = self.component(ComponentRole::Vae, &mut checkpoint)?;
        let weights = match self.variant {
            Variant::Base => weights,
            Variant::Turbo => weights.widen_bf16(checkpoint)?,
        };
        Ok(Decoder::new(weights, (*self.stats).clone()))
    }

    pub fn run(
        &self,
        input: &ConditioningInput,
        g: Geometry,
        noise: &Array,
        mut observe: impl FnMut(Boundary<'_>) -> Result<()>,
    ) -> Result<Array> {
        ops::check(
            noise,
            &[1, g.tokens() as i32, 64],
            Dtype::Bfloat16,
            "initial sample",
        )?;
        let mut sample = noise.clone();
        let schedule = self.variant.schedule(g);
        {
            let caption = self.encode(input, || observe(Boundary::Checkpoint))?;
            observe(Boundary::TextEncoder(&caption))?;
            let denoiser = self.denoiser(&caption, input, g, || observe(Boundary::Checkpoint))?;
            drop(caption);
            for (step, &time) in schedule.model_times.iter().enumerate() {
                let velocity = denoiser.predict(&sample, time, || observe(Boundary::Checkpoint))?;
                observe(Boundary::Denoiser(step, &velocity))?;
                sample = schedule.update(step, &sample, &velocity)?;
                sample.eval()?;
                observe(Boundary::Scheduler(step, &sample))?;
            }
        }
        let decoder = self.decoder(|| observe(Boundary::Checkpoint))?;
        let latent = decoder.unpack(&sample, g)?;
        let raw = decoder.decode(&latent, || observe(Boundary::Checkpoint))?;
        observe(Boundary::VaeDecode(&raw))?;
        decoder::rgb(&raw)
    }
}

fn language(
    w: &Weights,
    input: &ConditioningInput,
    checkpoint: impl FnMut() -> Result<()>,
) -> Result<Array> {
    let ids: Vec<_> = input.token_ids().iter().map(|&id| id as u32).collect();
    let positions: Vec<_> = (0..ids.len() as i32).map(|p| [p]).collect();
    let outputs = qwen3::encode_positioned_chunked(
        w,
        &ids,
        &vec![true; ids.len()],
        &[35],
        qwen3::Rotary {
            positions: &positions,
            base: 5_000_000.,
            prefix: "model.language_model",
        },
        512,
        checkpoint,
    )?;
    let retained = outputs[0]
        .split_at_indices(&[DROP as i32], 1)?
        .remove(1)
        .contiguous()?;
    retained.eval()?;
    Ok(retained)
}

impl Geometry {
    pub fn initial_sample(self, seed: u64) -> Array {
        Array::from_slice(&self.noise(seed), &[1, self.tokens() as i32, 64])
    }
}

impl Schedule {
    pub fn update(&self, step: usize, sample: &Array, velocity: &Array) -> Result<Array> {
        if step >= self.model_times.len() {
            return Err("invalid Euler step".into());
        }
        // Keep Δσ and the widened velocity in FP32 through multiplication.
        // Round the product to BF16 before the widened sum and final BF16 cast.
        ops::euler(sample, velocity, self.sigmas[step + 1] - self.sigmas[step])
    }
}
