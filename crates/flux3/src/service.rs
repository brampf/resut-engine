//! Public distilled text-to-image profile.
use crate::{Boundary, Geometry, Pipeline, Result};
use mlx_rs::{Array, Device, with_device};
use resut_contracts::{DType, EffectiveSettings, GenerationRequest, Progress, QuantizedBits};
use resut_model_mlx::service::{self, ProgressUpdate, ReferenceProfile};
#[cfg(feature = "telemetry")]
use resut_model_mlx::telemetry::{PipelineTrace, Trace};
use resut_model_store::FLUX3;
use std::path::Path;

pub const PROFILE: ReferenceProfile = ReferenceProfile {
    model: FLUX3.model,
    revision: FLUX3.revision,
    precisions: FLUX3.precisions,
    vae_dtype: DType::F32,
    fixed_activation_bytes: 2 << 30,
    reference_bytes_per_pixel: 10 * 1024,
    dimensions: (256, 1024, 16),
    max_image_area: 1024 * 1024,
    sizes: &[
        (256, 256),
        (320, 256),
        (512, 512),
        (768, 768),
        (1024, 768),
        (768, 1024),
        (1024, 1024),
    ],
    steps: (16, 16, 16),
    guidance: None,
    scheduler: "flux3_flow_map",
};

/// In addition to the image workspace, charge padded queries, including the
/// stacked caption, projected features, activations and causal mask.
pub fn text_allowance(padded: usize) -> u64 {
    padded as u64 * (512 << 10)
}

pub fn load(
    root: &Path,
    packed: Option<QuantizedBits>,
    mut checkpoint: impl FnMut() -> Result<()>,
) -> Result<Pipeline> {
    if packed.is_some() {
        return Err("FLUX 3 requires the BF16 conversion".into());
    }
    let pipeline = Pipeline::from_verified_store(root)?;
    checkpoint()?;
    Ok(pipeline)
}

pub fn generate(
    pipeline: &Pipeline,
    request: &GenerationRequest,
    settings: &EffectiveSettings,
    mut checkpoint: impl FnMut(ProgressUpdate<'static>) -> Result<()>,
    #[cfg(feature = "telemetry")] trace: Option<&mut Trace>,
) -> Result<Vec<u8>> {
    let g = Geometry::new(settings.width.get() as i32, settings.height.get() as i32)?;
    let seed = u64::from_str_radix(settings.seed.as_str(), 16)?;
    let input = pipeline.tokenize(request.prompt.as_str())?;
    checkpoint(None)?;
    with_device(Device::gpu(), || {
        #[cfg(feature = "telemetry")]
        let mut trace = PipelineTrace::new(trace);
        #[cfg(feature = "telemetry")]
        trace.start();
        let noise = Array::from_slice(&g.noise(seed), &[1, g.tokens(), 128]);
        let pixels = pipeline.run(&input, g, &noise, |event| {
            let (operation, step, complete, _value, progress) = match event {
                Boundary::Checkpoint => return checkpoint(None),
                Boundary::TextEncoder(x) => (
                    "text_encoder",
                    None,
                    true,
                    x,
                    service::denoising_progress(0, settings.steps),
                ),
                Boundary::Denoiser(i, x) => ("denoiser", Some(i), false, x, None),
                Boundary::Scheduler(i, x) => (
                    "denoising",
                    Some(i),
                    true,
                    x,
                    service::denoising_progress(i + 1, settings.steps),
                ),
                Boundary::VaeDecode(x) => (
                    "vae",
                    None,
                    true,
                    x,
                    Some(("png", Progress::Indeterminate {})),
                ),
            };
            #[cfg(feature = "telemetry")]
            trace.boundary(
                operation,
                step,
                complete,
                #[cfg(feature = "diagnostics")]
                _value,
            );
            #[cfg(not(feature = "telemetry"))]
            let _ = (operation, step, complete);
            checkpoint(progress)?;
            #[cfg(feature = "telemetry")]
            trace.after_checkpoint(complete);
            Ok(())
        })?;
        service::encode_png_with_rounding(
            settings,
            pixels,
            f32::round_ties_even,
            #[cfg(feature = "telemetry")]
            &mut trace,
        )
    })
}
