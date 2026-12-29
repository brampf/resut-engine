//! Shared request validation, Metal allocator telemetry and PNG output for model adapters.
use mlx_rs::{Array, memory};
use resut_contracts::*;

use crate::{
    Result, png,
    precision::{ACCELERATED_FP32_PRODUCTS, Fp32Products},
};

pub const CACHE_BYTES: u64 = 384 << 20;

pub enum PromptLimit {
    /// Original request bound for profiles without token-based admission.
    Scalars(usize),
    /// Checked with the installed tokenizer before admission.
    RenderedTokens(usize),
}

pub struct ReferenceProfile {
    pub model: &'static str,
    pub revision: &'static str,
    pub precisions: &'static [DType],
    /// Array dtype of the language model, denoiser and sampler state.
    pub compute_dtype: DType,
    pub vae_dtype: DType,
    pub accelerated_fp32_max_area: Option<u64>,
    pub dimensions: (u64, u64, u64),
    pub max_image_area: u64,
    pub prompt_limit: PromptLimit,
    pub fixed_activation_bytes: u64,
    pub reference_bytes_per_pixel: u64,
    pub steps: (u64, u64, u64),
    pub guidance: Option<f64>,
    pub scheduler: &'static str,
}

impl ReferenceProfile {
    pub fn fp32_products(&self, width: u64, height: u64) -> Fp32Products {
        if self
            .accelerated_fp32_max_area
            .is_some_and(|max| width.saturating_mul(height) <= max)
        {
            Fp32Products::Accelerated
        } else {
            Fp32Products::Exact
        }
    }

    pub fn activation_bytes(&self, width: u64, height: u64, precision: DType) -> u64 {
        // P4 measured the shared decoder with BF16 weights. Keep the packed reserve.
        let per_pixel = if precision == DType::Bf16 {
            self.reference_bytes_per_pixel
        } else {
            10_000
        };
        self.fixed_activation_bytes + per_pixel * width * height
    }

    pub fn capability(&self, state: ModelState, packed: Option<QuantizedBits>) -> ModelCapability {
        let (min, max, multiple) = self.dimensions;
        let size = DimensionLimit {
            min: positive(min),
            max: positive(max),
            multiple_of: positive(multiple),
        };
        ModelCapability {
            license: None,
            store_bytes: None,
            cache_bytes: None,
            installed_precisions: None,
            original_bytes: None,
            partial_bytes: None,
            model: ModelId::new(self.model.into()).unwrap(),
            revision: GitHash::new(self.revision.into()).unwrap(),
            state,
            tasks: vec![Task::TextToImage],
            profiles: vec![if packed.is_some() {
                Profile::Optimized
            } else {
                Profile::Reference
            }],
            precision: vec![weight_precision(packed)],
            schedulers: vec![id(self.scheduler)],
            optimizations: vec![],
            width: size,
            height: size,
            max_image_area: Some(positive(self.max_image_area)),
            max_prompt_tokens: match self.prompt_limit {
                PromptLimit::RenderedTokens(n) => Some(positive(n as u64)),
                PromptLimit::Scalars(_) => None,
            },
            admissible_max_square: None,
            steps: PositiveRange {
                min: positive(self.steps.0),
                max: positive(self.steps.1),
            },
            guidance: self.guidance.map(|value| NumberRange {
                min: number(value),
                max: number(value),
            }),
        }
    }

    pub fn settings(
        &self,
        request: &GenerationRequest,
        packed: Option<QuantizedBits>,
    ) -> std::result::Result<EffectiveSettings, Box<StructuredError>> {
        let invalid = |field, code, text: &str| {
            Box::new(StructuredError {
                error_revision: Revision1::V1,
                code,
                message: message(text),
                retryable: false,
                context: ErrorContext {
                    field: Some(message(field)),
                    ..Default::default()
                },
            })
        };
        if let PromptLimit::Scalars(limit) = self.prompt_limit
            && request.prompt.as_str().chars().count() > limit
        {
            return Err(invalid(
                "/prompt",
                ErrorCode::InvalidInput,
                &format!("Prompt exceeds the maximum of {limit} Unicode scalar values"),
            ));
        }
        if self.guidance.is_none() && request.parameters.guidance.is_some() {
            return Err(invalid(
                "/parameters/guidance",
                ErrorCode::UnsupportedCapability,
                "This model has no guidance input. Omit guidance.",
            ));
        }
        for (field, supported) in [
            (
                "/model",
                request.model.as_str() == self.model && request.revision.as_str() == self.revision,
            ),
            (
                "/profile",
                request.profile
                    == if packed.is_some() {
                        Profile::Optimized
                    } else {
                        Profile::Reference
                    },
            ),
            (
                "/parameters/precision",
                self.precisions.contains(&weight_precision(packed))
                    && request.parameters.precision.unwrap_or(DType::Bf16)
                        == weight_precision(packed),
            ),
            (
                "/parameters/scheduler",
                request
                    .parameters
                    .scheduler
                    .as_ref()
                    .is_none_or(|value| value.as_str() == self.scheduler),
            ),
            (
                "/parameters/guidance",
                request
                    .parameters
                    .guidance
                    .is_none_or(|value| Some(value.get()) == self.guidance),
            ),
            (
                "/parameters/optimizations",
                request.parameters.optimizations.is_empty(),
            ),
            ("/output_directory", request.output_directory.is_none()),
        ] {
            if !supported {
                return Err(invalid(
                    field,
                    ErrorCode::UnsupportedCapability,
                    "requested setting is unavailable in the configured model profile; see resut capabilities",
                ));
            }
        }
        let (min, max, multiple) = self.dimensions;
        for (field, value) in [("/width", request.width), ("/height", request.height)] {
            if !(min..=max).contains(&value.get()) || value.get() % multiple != 0 {
                return Err(invalid(
                    field,
                    ErrorCode::InvalidInput,
                    &format!("dimension must be {min} to {max} and divisible by {multiple}"),
                ));
            }
        }
        if request.width.get() * request.height.get() > self.max_image_area {
            return Err(invalid(
                "/height",
                ErrorCode::InvalidInput,
                &format!(
                    "width times height must not exceed {} pixels",
                    self.max_image_area
                ),
            ));
        }
        let (min, max, default) = self.steps;
        let steps = request.parameters.steps.unwrap_or(positive(default));
        if !(min..=max).contains(&steps.get()) {
            return Err(invalid(
                "/parameters/steps",
                ErrorCode::InvalidInput,
                &format!("step count must be {min} to {max}"),
            ));
        }
        let precision = [
            ("text_encoder", DType::Bf16, self.compute_dtype),
            ("denoiser", weight_precision(packed), self.compute_dtype),
            ("scheduler", self.compute_dtype, DType::F32),
            ("vae", self.vae_dtype, self.vae_dtype),
            ("pixels", self.vae_dtype, DType::F32),
        ]
        .into_iter()
        .map(|(component, weights, arithmetic)| ComponentPrecision {
            component: id(component),
            weights,
            arithmetic,
            accumulator: DType::F32,
        })
        .collect();
        Ok(EffectiveSettings {
            model: request.model.clone(),
            revision: request.revision.clone(),
            width: request.width,
            height: request.height,
            seed: request.seed.clone(),
            profile: request.profile,
            steps,
            guidance: number(self.guidance.unwrap_or(0.0)),
            scheduler: id(self.scheduler),
            hardware_path: id("apple_metal_mlx"),
            precision,
            optimizations: if let Some(bits) = packed {
                [(id(&format!("affine_{}", bits.tag())), true)].into()
            } else if matches!(
                self.fp32_products(request.width.get(), request.height.get()),
                Fp32Products::Accelerated
            ) {
                [(id(ACCELERATED_FP32_PRODUCTS), true)].into()
            } else {
                Default::default()
            },
        })
    }
}

fn weight_precision(packed: Option<QuantizedBits>) -> DType {
    match packed {
        None => DType::Bf16,
        Some(QuantizedBits::Int8) => DType::U8,
        Some(QuantizedBits::Int4) => DType::U4,
    }
}

pub type ProgressUpdate<'a> = Option<(&'a str, Progress)>;

pub fn encode_png(
    settings: &EffectiveSettings,
    pixels: Array,
    #[cfg(feature = "telemetry")] trace: &mut crate::telemetry::PipelineTrace<'_>,
) -> Result<Vec<u8>> {
    encode_png_with_rounding(
        settings,
        pixels,
        f32::round,
        #[cfg(feature = "telemetry")]
        trace,
    )
}

pub fn encode_png_with_rounding(
    settings: &EffectiveSettings,
    pixels: Array,
    round: fn(f32) -> f32,
    #[cfg(feature = "telemetry")] trace: &mut crate::telemetry::PipelineTrace<'_>,
) -> Result<Vec<u8>> {
    let pixels = pixels.contiguous()?;
    pixels.eval()?;
    #[cfg(feature = "telemetry")]
    {
        trace.boundary(
            "pixels",
            None,
            true,
            #[cfg(feature = "diagnostics")]
            &pixels,
        );
        trace.after_checkpoint(true);
    }
    let png = png::encode_with_rounding(
        settings.width.get() as u32,
        settings.height.get() as u32,
        pixels.try_as_slice::<f32>()?,
        round,
    )?;
    #[cfg(feature = "telemetry")]
    trace.png();
    Ok(png)
}

pub fn denoising_progress(completed: usize, total: Positive) -> ProgressUpdate<'static> {
    Some((
        "denoiser",
        Progress::Steps {
            completed: Count::new(completed as u64).unwrap(),
            total,
        },
    ))
}

pub fn configure(budget: u64) -> Result<()> {
    memory::set_memory_limit(budget as usize)?;
    memory::set_cache_limit(CACHE_BYTES as usize)?;
    Ok(())
}

pub fn clear_cache() -> Result<()> {
    memory::clear_cache()?;
    Ok(())
}

#[cfg(feature = "telemetry")]
pub fn reset_peak() -> Result<()> {
    memory::reset_peak_memory()?;
    Ok(())
}

#[cfg(feature = "telemetry")]
pub fn allocator_peak() -> Result<usize> {
    // An already resident allocation may predate the job's peak reset.
    Ok(memory::peak_memory()?.max(memory::active_memory()?))
}

#[cfg(feature = "telemetry")]
pub fn allocator_measurements(
    starting_peak: usize,
    load_peak: Option<usize>,
) -> Result<Vec<Measurement>> {
    let peak = allocator_peak()?
        .max(load_peak.unwrap_or_default())
        .max(starting_peak);
    let mut measurements = vec![
        allocator_measurement("mlx_active_bytes", memory::active_memory()?, None, false),
        allocator_measurement("mlx_cache_bytes", memory::cache_memory()?, None, false),
        allocator_measurement("mlx_peak_bytes", peak, None, true),
    ];
    if let Some(value) = load_peak {
        measurements.push(allocator_measurement(
            "mlx_model_load_peak_bytes",
            value,
            Some("model_load"),
            true,
        ));
    }
    Ok(measurements)
}

#[cfg(feature = "telemetry")]
fn allocator_measurement(
    metric: &str,
    value: usize,
    stage: Option<&str>,
    peak: bool,
) -> Measurement {
    Measurement {
        metric: id(metric),
        source: id("mlx_allocator"),
        unit: Unit::Bytes,
        stage: stage.map(id),
        observation: Observation::Measured {
            value: number(value as f64),
            method: if peak {
                MeasurementMethod::HighWater {
                    clock: Clock::HostMonotonic,
                }
            } else {
                MeasurementMethod::Instant {
                    clock: Clock::HostMonotonic,
                }
            },
        },
    }
}

fn id(value: &str) -> Identifier {
    Identifier::new(value.into()).unwrap()
}

fn positive(value: u64) -> Positive {
    Positive::new(value).unwrap()
}

fn message(value: &str) -> Message {
    Message::new(value.into()).unwrap()
}

fn number(value: f64) -> FiniteNumber {
    FiniteNumber::new(value).unwrap()
}
