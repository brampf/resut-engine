//! Typed service adapter for the pinned FLUX reference profile.
use mlx_rs::{Device, Dtype, random, with_device};
use resut_contracts::{EffectiveSettings, GenerationRequest, Progress};
use resut_model_mlx::service::{self, ProgressUpdate, ReferenceProfile};

#[cfg(feature = "telemetry")]
use resut_model_mlx::telemetry::{PipelineTrace, Trace};

use crate::{Boundary, Geometry, Pipeline, Result};

pub const PROFILE: ReferenceProfile = ReferenceProfile {
    model: resut_model_store::MODEL,
    revision: resut_model_store::REVISION,
    dimensions: (256, 2048, 16),
    steps: (1, 50, 4),
    guidance: 1.0,
    scheduler: "flux2_euler",
};

pub fn activation_bytes(width: u64, height: u64) -> u64 {
    // Includes non-weight model load work and a margin over the reference Mac
    // activation peaks. The allocator cache is budgeted separately.
    // Reserve the page prefixes of 298 mapped text tensors (2,310,592 bytes
    // observed, fewer than 5 MiB even at one 16 KiB page per tensor).
    (1 << 30) + (5 << 20) + 10_000 * width * height
}

pub fn load(
    root: &std::path::Path,
    packed: Option<resut_contracts::QuantizedBits>,
    checkpoint: impl FnMut() -> Result<()>,
) -> Result<Pipeline> {
    let pipeline = if let Some(bits) = packed {
        Pipeline::from_verified_affine_store(root, bits)?
    } else {
        Pipeline::from_verified_store(root)?
    };
    pipeline.materialize_weights(checkpoint)?;
    Ok(pipeline)
}

pub fn generate(
    pipeline: &Pipeline,
    request: &GenerationRequest,
    settings: &EffectiveSettings,
    mut checkpoint: impl FnMut(ProgressUpdate<'static>) -> Result<()>,
    #[cfg(feature = "telemetry")] trace: Option<&mut Trace>,
) -> Result<Vec<u8>> {
    let geometry = Geometry::new(request.width.get() as i32, request.height.get() as i32)?;
    let seed = u64::from_str_radix(request.seed.as_str(), 16)?;
    let noise = with_device(Device::cpu(), || {
        let key = random::key(seed)?;
        let shape = [1, geometry.tokens(), 128];
        let noise =
            random::normal::<f32>(shape.as_slice(), None, None, &key)?.as_dtype(Dtype::Bfloat16)?;
        noise.eval()?;
        Ok::<_, Box<dyn std::error::Error + Send + Sync>>(noise)
    })?;
    with_device(Device::gpu(), || {
        #[cfg(feature = "telemetry")]
        let mut trace = PipelineTrace::new(trace);
        #[cfg(feature = "telemetry")]
        trace.start();
        let pixels = pipeline.run(
            request.prompt.as_str(),
            geometry,
            settings.steps.get() as u16,
            &noise,
            |boundary, value| {
                value.eval()?;
                #[cfg(feature = "telemetry")]
                let (operation, step, complete) = match boundary {
                    Boundary::TextEncoder => ("text_encoder", None, true),
                    Boundary::Denoiser(step) => ("denoiser", Some(step), false),
                    Boundary::Scheduler(step) => ("denoising", Some(step), true),
                    Boundary::VaeDecode => ("vae", None, true),
                };
                #[cfg(feature = "telemetry")]
                trace.boundary(
                    operation,
                    step,
                    complete,
                    #[cfg(feature = "diagnostics")]
                    value,
                );
                checkpoint(match boundary {
                    Boundary::TextEncoder => service::denoising_progress(0, settings.steps),
                    Boundary::Scheduler(step) => {
                        service::denoising_progress(step + 1, settings.steps)
                    }
                    Boundary::VaeDecode => Some(("png", Progress::Indeterminate {})),
                    Boundary::Denoiser(_) => None,
                })?;
                #[cfg(feature = "telemetry")]
                trace.after_checkpoint(complete);
                Ok(())
            },
        )?;
        service::encode_png(
            settings,
            pixels,
            #[cfg(feature = "telemetry")]
            &mut trace,
        )
    })
}
