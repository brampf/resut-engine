//! Public distilled text-to-image profile.
use crate::{Boundary, Geometry, Pipeline, Result};
use mlx_rs::Device;
use resut_contracts::{DType, EffectiveSettings, GenerationRequest, Progress, QuantizedBits};
use resut_model_mlx::precision::{ACCELERATED_FP32_PRODUCTS, Fp32Products, with_fp32_products};
use resut_model_mlx::service::{self, ProgressUpdate, PromptLimit, ReferenceProfile};
#[cfg(feature = "telemetry")]
use resut_model_mlx::telemetry::{PipelineTrace, Trace};
use resut_model_store::FLUX3;
use std::path::Path;

const ACCELERATED_FP32_MAX_AREA: u64 = 2_088_960;

pub const PROFILE: ReferenceProfile = ReferenceProfile {
    model: FLUX3.model,
    revision: FLUX3.revision,
    precisions: FLUX3.precisions,
    compute_dtype: DType::F32,
    vae_dtype: DType::F32,
    accelerated_fp32_max_area: Some(ACCELERATED_FP32_MAX_AREA),
    // Together with the full conversion charge this covers even buffered
    // widening (one BF16 plus two times its bytes for FP32).
    fixed_activation_bytes: 13 << 30,
    // The full-resolution decoder runs after the transformer drops.
    // ADR 0030 checks both stages against this single reservation.
    reference_bytes_per_pixel: 3584,
    dimensions: (256, 2560, 16),
    max_image_area: 2048 * 2048,
    prompt_limit: PromptLimit::RenderedTokens(crate::TEXT_LIMIT),
    steps: (16, 16, 16),
    guidance: None,
    scheduler: "flux3_flow_map",
};

/// Reserve 512 KiB per padded slot for the joint stream. The measured
/// growth also bounds the earlier caption and mask through TEXT_LIMIT
/// (ADRs 0029 and 0030). Requalify for larger images or a new attention path.
pub fn text_allowance(padded: usize) -> u64 {
    padded as u64 * (512 << 10)
}

pub fn load(
    cached: Option<resut_model_store::CachedWeights>,
    root: &Path,
    packed: Option<QuantizedBits>,
    mut checkpoint: impl FnMut() -> Result<()>,
) -> Result<Pipeline> {
    if packed.is_some() {
        return Err("FLUX 3 requires the BF16 conversion".into());
    }
    let pipeline = if let Some(weights) = cached {
        Pipeline {
            tokenizer: crate::PromptTokenizer::from_bytes(&weights.tokenizer)?,
            source: crate::Source::Cache(weights),
        }
    } else {
        Pipeline::from_verified_store(root)?
    };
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
    // Effective settings already carry the profile's area decision.
    let products = if settings
        .optimizations
        .iter()
        .any(|(name, enabled)| name.as_str() == ACCELERATED_FP32_PRODUCTS && *enabled)
    {
        Fp32Products::Accelerated
    } else {
        Fp32Products::Exact
    };
    with_fp32_products(Device::gpu(), products, || {
        #[cfg(feature = "telemetry")]
        let mut trace = {
            if let Some(log) = trace.as_deref_mut().filter(|log| log.collectors.telemetry) {
                record_precision(log, settings, products);
            }
            let mut trace = PipelineTrace::new(trace);
            trace.start();
            trace
        };
        let noise = g.initial_sample(seed)?;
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
fn record_precision(trace: &mut Trace, settings: &EffectiveSettings, products: Fp32Products) {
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
        if row.arithmetic == DType::F32 {
            if matches!(products, Fp32Products::Accelerated)
                && matches!(stage, "text_encoder" | "denoiser" | "vae")
            {
                record(ACCELERATED_FP32_PRODUCTS);
            } else {
                record("arithmetic_dtype_f32");
            }
        }
        // Scheduler and pixels have no learned weights.
        match (stage, row.weights) {
            ("text_encoder" | "denoiser", DType::Bf16) => record("stored_weights_bf16"),
            ("vae", DType::F32) => record("stored_weights_f32"),
            _ => {}
        }
    }
}
