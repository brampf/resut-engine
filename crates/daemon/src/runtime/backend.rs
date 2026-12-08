//! Assembly of the two pinned model adapters. The worker owns these handles.
use std::{io, path::Path};

use resut_contracts::{EffectiveSettings, GenerationRequest, ModelCapability, ModelState};
use resut_flux::service as flux;
use resut_model_mlx::service::{ProgressUpdate, ReferenceProfile};
use resut_z_image::service as z_image;

pub(super) use resut_model_mlx::{
    Result,
    service::{
        CACHE_BYTES, allocator_measurements, allocator_peak, clear_cache, configure, reset_peak,
    },
};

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

    pub fn capability(self, state: ModelState) -> ModelCapability {
        self.profile().capability(state)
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
    pub loads: u64,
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
        checkpoint: impl FnMut() -> Result<()>,
    ) -> Result<()> {
        let pipeline = match model {
            Model::Flux => Pipeline::Flux(flux::load(root, checkpoint)?),
            Model::ZImage => Pipeline::ZImage(z_image::load(root, checkpoint)?),
        };
        self.pipeline = Some(pipeline);
        self.loads += 1;
        Ok(())
    }

    pub fn generate(
        &self,
        request: &GenerationRequest,
        settings: &EffectiveSettings,
        checkpoint: impl FnMut(ProgressUpdate<'static>) -> Result<()>,
    ) -> Result<Vec<u8>> {
        match self.pipeline.as_ref() {
            Some(Pipeline::Flux(pipeline)) => {
                flux::generate(pipeline, request, settings, checkpoint)
            }
            Some(Pipeline::ZImage(pipeline)) => {
                z_image::generate(pipeline, request, settings, checkpoint)
            }
            None => Err(io::Error::other("requested model is not resident").into()),
        }
    }
}
