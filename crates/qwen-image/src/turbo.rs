//! Turbo uses the same pipeline with a pinned checkpoint and fixed schedule.
pub use crate::Pipeline;

pub mod service {
    pub use crate::service::generate;
    use crate::{Pipeline, Result, TURBO_STEPS, Variant, service};
    use resut_contracts::DType;
    use resut_model_mlx::service::ReferenceProfile;
    use resut_model_store::{CachedWeights, QWEN_IMAGE_TURBO, QWEN_TURBO_VAE_BF16_BYTES};
    use std::path::Path;

    pub const PROFILE: ReferenceProfile = ReferenceProfile {
        model: QWEN_IMAGE_TURBO.model,
        revision: QWEN_IMAGE_TURBO.revision,
        vae_weights: DType::Bf16,
        fixed_activation_bytes: service::PROFILE.fixed_activation_bytes + QWEN_TURBO_VAE_BF16_BYTES,
        steps: (TURBO_STEPS as u64, TURBO_STEPS as u64, TURBO_STEPS as u64),
        ..service::PROFILE
    };

    pub fn load(
        cached: Option<CachedWeights>,
        root: &Path,
        checkpoint: impl FnMut() -> Result<()>,
    ) -> Result<Pipeline> {
        service::load_variant(Variant::Turbo, cached, root, checkpoint)
    }
}
