use resut_contracts::*;
use serde::{Deserialize, Serialize};

use super::{count, failure, id, message, positive};

const GIB: u64 = 1 << 30;
const CACHE_BYTES: u64 = 512 << 20;
const DIMENSION: (u64, u64, u64) = (256, 2048, 16);
const STEPS: (u64, u64) = (1, 50);
const SCHEDULER: &str = "flux2_euler";

pub fn model(state: ModelState) -> ModelCapability {
    let (min, max, multiple) = DIMENSION;
    let size = DimensionLimit {
        min: positive(min),
        max: positive(max),
        multiple_of: positive(multiple),
    };
    ModelCapability {
        model: ModelId::new(resut_model_store::MODEL.into()).unwrap(),
        revision: GitHash::new(resut_model_store::REVISION.into()).unwrap(),
        state,
        tasks: vec![Task::TextToImage],
        profiles: vec![Profile::Reference],
        precision: vec![DType::Bf16],
        schedulers: vec![id(SCHEDULER)],
        optimizations: vec![],
        width: size,
        height: size,
        steps: PositiveRange {
            min: positive(STEPS.0),
            max: positive(STEPS.1),
        },
        guidance: Some(NumberRange {
            min: number(1.0),
            max: number(1.0),
        }),
    }
}

pub(super) fn number(value: f64) -> FiniteNumber {
    FiniteNumber::new(value).unwrap()
}

#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemoryPlan {
    pub resident_bytes: u64,
    pub activation_bytes: u64,
    pub peak_bytes: u64,
    pub headroom_bytes: u64,
}

pub fn effective(
    request: &GenerationRequest,
    weights: Option<u64>,
    budget: u64,
) -> Result<(EffectiveSettings, MemoryPlan), Box<StructuredError>> {
    let invalid = |field, code, text| {
        let mut error = failure(code, text);
        error.context.field = Some(message(field));
        Box::new(error)
    };
    let capability = model(ModelState::Available);
    for (field, supported) in [
        (
            "/model",
            request.model == capability.model && request.revision == capability.revision,
        ),
        ("/profile", capability.profiles.contains(&request.profile)),
        (
            "/parameters/precision",
            request
                .parameters
                .precision
                .is_none_or(|value| value == DType::Bf16),
        ),
        (
            "/parameters/scheduler",
            request
                .parameters
                .scheduler
                .as_ref()
                .is_none_or(|value| value.as_str() == SCHEDULER),
        ),
        (
            "/parameters/guidance",
            request
                .parameters
                .guidance
                .is_none_or(|value| value.get() == 1.0),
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
                "requested setting is unavailable in this FLUX reference profile; see resut capabilities",
            ));
        }
    }
    let steps = request.parameters.steps.unwrap_or(positive(4));
    let (min, max, multiple) = DIMENSION;
    for (field, value) in [("/width", request.width), ("/height", request.height)] {
        if !(min..=max).contains(&value.get()) || value.get() % multiple != 0 {
            return Err(invalid(
                field,
                ErrorCode::InvalidInput,
                "dimension must be 256 to 2048 and divisible by 16",
            ));
        }
    }
    if !(STEPS.0..=STEPS.1).contains(&steps.get()) {
        return Err(invalid(
            "/parameters/steps",
            ErrorCode::InvalidInput,
            "step count must be 1 to 50",
        ));
    }
    let resident_bytes = weights.ok_or_else(|| {
        Box::new(failure(
            ErrorCode::Unavailable,
            "import and convert the pinned FLUX model before generation",
        ))
    })?;
    let pixels = request.width.get() * request.height.get();
    let tokens = pixels / 256 + 512;
    // A conservative allowance for three FP32 attention planes, live token
    // projections/MLP values, VAE spatial transients, and framework overhead.
    let activation_bytes = 3 * 24 * tokens * tokens * 4 + 128 * 3072 * tokens + 512 * pixels + GIB;
    let peak_bytes = resident_bytes + activation_bytes + CACHE_BYTES;
    if peak_bytes > budget {
        let mut error = failure(
            ErrorCode::ResourceRefused,
            &format!(
                "estimated peak {peak_bytes} bytes (resident weights {resident_bytes}, activations {activation_bytes}, MLX cache {CACHE_BYTES}) exceeds budget {budget}; reduce image size or review the daemon memory budget"
            ),
        );
        error.context.resource = Some(id("unified_memory"));
        error.context.limit = Some(count(budget));
        return Err(Box::new(error));
    }
    let precision = [
        ("text_encoder", DType::Bf16, DType::F32),
        ("denoiser", DType::Bf16, DType::F32),
        ("scheduler", DType::F32, DType::F32),
        ("vae", DType::Bf16, DType::F32),
        ("pixels", DType::F32, DType::F32),
    ]
    .into_iter()
    .map(|(component, arithmetic, accumulator)| ComponentPrecision {
        component: id(component),
        weights: DType::Bf16,
        arithmetic,
        accumulator,
    })
    .collect();
    Ok((
        EffectiveSettings {
            model: request.model.clone(),
            revision: request.revision.clone(),
            width: request.width,
            height: request.height,
            seed: request.seed.clone(),
            profile: request.profile,
            steps,
            guidance: number(1.0),
            scheduler: id(SCHEDULER),
            hardware_path: id("apple_metal_mlx"),
            precision,
            optimizations: Default::default(),
        },
        MemoryPlan {
            resident_bytes,
            activation_bytes,
            peak_bytes,
            headroom_bytes: budget - peak_bytes,
        },
    ))
}

pub(super) fn cache_bytes() -> usize {
    CACHE_BYTES as usize
}
