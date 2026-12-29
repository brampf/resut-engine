//! Fixed Qwen-Image-2.1 text-to-image profile.
use crate::{Boundary, Geometry, Pipeline, Result, Variant};
use mlx_rs::{Device, with_device};
use resut_contracts::{DType, EffectiveSettings, GenerationRequest, Progress};
use resut_model_mlx::service::{self, ProgressUpdate, PromptLimit, ReferenceProfile};
#[cfg(feature = "telemetry")]
use resut_model_mlx::telemetry::{PipelineTrace, Trace};
use resut_model_store::{QWEN_IMAGE, QWEN_LOAD_TEMPORARY_BYTES};
use std::path::Path;

pub const PROFILE: ReferenceProfile = ReferenceProfile {
    model: QWEN_IMAGE.model,
    revision: QWEN_IMAGE.revision,
    compute_dtype: DType::Bf16,
    vae_weights: DType::F32,
    vae_dtype: DType::F32,
    accelerated_fp32_max_area: None,
    fixed_activation_bytes: QWEN_LOAD_TEMPORARY_BYTES + (512 << 20),
    reference_bytes_per_pixel: 2560,
    dimensions: (256, 2560, 32),
    max_image_area: 4_194_304,
    // Discovery counts all rendered rows. The user-facing check counts retained rows.
    prompt_limit: PromptLimit::RenderedTokens(crate::TEXT_LIMIT + crate::DROP),
    steps: (40, 40, 40),
    guidance: None,
    scheduler: "qwen_image_euler",
};

/// 32 layers of BF16 K and V plus working activations (ADR 0033).
pub fn text_allowance(retained: usize) -> u64 {
    retained as u64 * (768 << 10)
}

pub fn load(
    cached: Option<resut_model_store::CachedWeights>,
    root: &Path,
    checkpoint: impl FnMut() -> Result<()>,
) -> Result<Pipeline> {
    load_variant(Variant::Base, cached, root, checkpoint)
}

pub(crate) fn load_variant(
    variant: Variant,
    cached: Option<resut_model_store::CachedWeights>,
    root: &Path,
    mut checkpoint: impl FnMut() -> Result<()>,
) -> Result<Pipeline> {
    let pipeline = Pipeline::load(variant, cached, root)?;
    checkpoint()?;
    Ok(pipeline)
}

pub fn generate(
    pipeline: &Pipeline,
    request: &GenerationRequest,
    settings: &EffectiveSettings,
    mut checkpoint: impl FnMut(ProgressUpdate<'static>) -> Result<()>,
    #[cfg(feature = "telemetry")] mut trace: Option<&mut Trace>,
) -> Result<Vec<u8>> {
    let g = Geometry::new(settings.width.get() as i32, settings.height.get() as i32)?;
    let seed = u64::from_str_radix(settings.seed.as_str(), 16)?;
    let input = pipeline.tokenize(request.prompt.as_str())?;
    checkpoint(None)?;
    with_device(Device::gpu(), || {
        #[cfg(feature = "telemetry")]
        let mut trace = {
            if let Some(log) = trace.as_deref_mut().filter(|log| log.collectors.telemetry) {
                record_precision(log, settings);
            }
            let mut trace = PipelineTrace::new(trace);
            trace.start();
            trace
        };
        let noise = g.initial_sample(seed);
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

/// Profile metadata is separate from the optional observed tensor diagnostics.
#[cfg(feature = "telemetry")]
fn record_precision(trace: &mut Trace, settings: &EffectiveSettings) {
    for row in &settings.precision {
        let stage = row.component.as_str();
        let mut record = |metric| {
            trace.instant(
                metric,
                Some(stage),
                "resut_profile",
                resut_contracts::Unit::Count,
                1.,
            );
        };
        if row.arithmetic == DType::Bf16 {
            record("arithmetic_dtype_bf16");
        } else if row.arithmetic == DType::F32 {
            record("arithmetic_dtype_f32");
        }
        // Scheduler and pixels have no learned weights.
        match (stage, row.weights) {
            ("text_encoder" | "denoiser" | "vae", DType::Bf16) => record("stored_weights_bf16"),
            ("vae", DType::F32) => record("stored_weights_f32"),
            _ => {}
        }
    }
}
