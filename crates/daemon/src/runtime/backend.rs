//! Assembly of the two pinned model adapters. The worker owns these handles.
use std::{io, path::Path};

use resut_contracts::{
    EffectiveSettings, GenerationRequest, GitHash, IpcResponse, ModelCapability, ModelId,
    ModelState,
};
use resut_flux::service as flux;
use resut_model_mlx::service::{ProgressUpdate, ReferenceProfile};
use resut_z_image::service as z_image;

pub(super) use resut_model_mlx::{
    Result,
    service::{CACHE_BYTES, clear_cache, configure},
};

pub fn convert_affine(
    root: &Path,
    model: ModelId,
    revision: GitHash,
    bits: resut_contracts::QuantizedBits,
) -> std::result::Result<IpcResponse, resut_model_store::Failure> {
    resut_model_store::convert_affine(
        root,
        model,
        revision,
        bits,
        resut_model_mlx::affine::pack_matrix,
    )
}

#[derive(Clone, Copy)]
pub(super) enum Model {
    Flux,
    ZImage,
}

impl Model {
    pub const ALL: [Self; 2] = [Self::Flux, Self::ZImage];

    pub fn profile(self) -> &'static ReferenceProfile {
        match self {
            Self::Flux => &flux::PROFILE,
            Self::ZImage => &z_image::PROFILE,
        }
    }

    pub fn capability(
        self,
        state: ModelState,
        packed: Option<resut_contracts::QuantizedBits>,
    ) -> ModelCapability {
        self.profile().capability(state, packed)
    }

    pub fn other(self) -> Self {
        match self {
            Self::Flux => Self::ZImage,
            Self::ZImage => Self::Flux,
        }
    }

    pub fn activation_bytes(self, width: u64, height: u64) -> u64 {
        match self {
            Self::Flux => flux::activation_bytes(width, height),
            Self::ZImage => z_image::activation_bytes(width, height),
        }
    }
}

enum Pipeline {
    Flux(resut_flux::Pipeline),
    ZImage(resut_z_image::Pipeline),
}

#[derive(Default)]
pub(super) struct Resident {
    pipeline: Option<Pipeline>,
    #[cfg(feature = "telemetry")]
    pub loads: u64,
    #[cfg(feature = "profiling")]
    pub loaded_at: Option<std::time::Instant>,
}

impl Resident {
    pub fn unload(&mut self) -> Result<()> {
        // Model adapters evaluate dispatches before returning to the worker.
        // Dropping the handle releases weights before the cache is purged.
        self.pipeline = None;
        clear_cache()
    }

    pub fn load(
        &mut self,
        model: Model,
        root: &Path,
        packed: Option<resut_contracts::QuantizedBits>,
        checkpoint: impl FnMut() -> Result<()>,
    ) -> Result<()> {
        let pipeline = match model {
            Model::Flux => Pipeline::Flux(flux::load(root, packed, checkpoint)?),
            Model::ZImage => Pipeline::ZImage(z_image::load(root, packed, checkpoint)?),
        };
        self.pipeline = Some(pipeline);
        Ok(())
    }

    pub fn generate(
        &self,
        request: &GenerationRequest,
        settings: &EffectiveSettings,
        checkpoint: impl FnMut(ProgressUpdate<'static>) -> Result<()>,
        #[cfg(feature = "telemetry")] trace: Option<&mut resut_model_mlx::telemetry::Trace>,
    ) -> Result<Vec<u8>> {
        match self.pipeline.as_ref() {
            Some(Pipeline::Flux(pipeline)) => flux::generate(
                pipeline,
                request,
                settings,
                checkpoint,
                #[cfg(feature = "telemetry")]
                trace,
            ),
            Some(Pipeline::ZImage(pipeline)) => z_image::generate(
                pipeline,
                request,
                settings,
                checkpoint,
                #[cfg(feature = "telemetry")]
                trace,
            ),
            None => Err(io::Error::other("requested model is not resident").into()),
        }
    }
}
