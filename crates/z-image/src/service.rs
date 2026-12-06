//! Typed service adapter for the pinned Z-Image-Turbo reference profile.
use mlx_rs::{Device, random, with_device};
use resut_contracts::{EffectiveSettings, GenerationRequest, Progress};
use resut_model_mlx::service::{self, ProgressUpdate, ReferenceProfile};

use crate::{Boundary, Geometry, MODEL, Pipeline, REVISION, Result};

pub const PROFILE: ReferenceProfile = ReferenceProfile {
    model: MODEL,
    revision: REVISION,
    dimensions: (256, 2048, 16),
    steps: (2, 50, 9),
    guidance: 0.0,
    scheduler: "z_image_euler",
};

pub fn activation_bytes(settings: &EffectiveSettings) -> u64 {
    // The reference Mac envelope uses a per-area term and a fixed reserve
    // for caption work, token alignment, and model load overhead.
    (2 << 30) + 10_000 * settings.width.get() * settings.height.get()
}

pub fn load(root: &std::path::Path, checkpoint: impl FnMut() -> Result<()>) -> Result<Pipeline> {
    let pipeline = Pipeline::from_verified_store(root)?;
    pipeline.materialize_weights(checkpoint)?;
    Ok(pipeline)
}

pub fn generate(
    pipeline: &Pipeline,
    request: &GenerationRequest,
    settings: &EffectiveSettings,
    mut checkpoint: impl FnMut(ProgressUpdate<'static>) -> Result<()>,
) -> Result<Vec<u8>> {
    let geometry = Geometry::new(request.width.get() as i32, request.height.get() as i32)?;
    let seed = u64::from_str_radix(request.seed.as_str(), 16)?;
    let noise = with_device(Device::cpu(), || {
        let key = random::key(seed)?;
        let noise = random::normal::<f32>(&geometry.noise_shape(), None, None, &key)?;
        noise.eval()?;
        Ok::<_, Box<dyn std::error::Error + Send + Sync>>(noise)
    })?;
    with_device(Device::gpu(), || {
        let pixels = pipeline.run(
            request.prompt.as_str(),
            geometry,
            settings.steps.get() as u16,
            &noise,
            |boundary, value| {
                value.eval()?;
                checkpoint(match boundary {
                    Boundary::TextEncoder => service::denoising_progress(0, settings.steps),
                    Boundary::Scheduler(step) => {
                        service::denoising_progress(step + 1, settings.steps)
                    }
                    Boundary::VaeDecode => Some(("png", Progress::Indeterminate {})),
                    Boundary::DenoiserFrame(_)
                    | Boundary::DenoiserTime(_)
                    | Boundary::Denoiser(_)
                    | Boundary::VaeInput => None,
                })
            },
        )?;
        service::encode_png(settings, pixels)
    })
}
