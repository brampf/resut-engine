//! Assembly of the pinned model adapters. The worker owns these handles.
use std::{io, path::Path};

use resut_contracts::{EffectiveSettings, GenerationRequest, GitHash, IpcResponse, ModelId};
use resut_model_mlx::service::{ProgressUpdate, ReferenceProfile};

#[cfg(test)]
use super::tests;
#[cfg(not(test))]
pub(super) use resut_model_mlx::service::{clear_cache, configure};
pub(super) use resut_model_mlx::{Result, service::CACHE_BYTES};
#[cfg(test)]
pub(super) use tests::{Pipeline, clear_cache, configure, verify};

#[cfg(not(test))]
pub(super) fn verify(
    lease: &resut_model_store::ReadLease,
    model: Model,
    packed: Option<resut_contracts::QuantizedBits>,
) -> std::result::Result<Option<resut_model_store::CachedWeights>, resut_model_store::Failure> {
    let profile = model.profile();
    lease.verify_precision(profile.model, profile.revision, packed)
}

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

// The same row supplies the profile, typed handle, constructor and dispatch.
// Enum order is also the store's cursor order and the worker's eviction order.
macro_rules! adapters {
    ($($model:ident => $bundle:ident, $adapter:ident;)*) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(super) enum Model {
            $($model,)*
            #[cfg(test)]
            Fixture,
        }

        impl Model {
            pub const ALL: &'static [Self] = &[
                $(Self::$model,)*
                #[cfg(test)]
                Self::Fixture,
            ];

            pub fn profile(self) -> &'static ReferenceProfile {
                match self {
                    $(Self::$model => &$adapter::service::PROFILE,)*
                    #[cfg(test)]
                    Self::Fixture => &tests::PROFILE,
                }
            }
        }

        #[cfg(test)]
        #[test]
        fn registered_profiles_match_their_store_bundles() {
            $(
                let bundle = &resut_model_store::$bundle;
                let profile = Model::$model.profile();
                assert_eq!((profile.model, profile.revision), (bundle.model, bundle.revision));
                assert_eq!(profile.precisions, bundle.precisions);
            )*
        }

        #[cfg(not(test))]
        enum Pipeline {
            $($model($adapter::Pipeline),)*
        }

        #[cfg(not(test))]
        impl Pipeline {
            fn load(
                model: Model,
                cached: Option<resut_model_store::CachedWeights>,
                root: &Path,
                packed: Option<resut_contracts::QuantizedBits>,
                checkpoint: impl FnMut() -> Result<()>,
            ) -> Result<Self> {
                match model {
                    $(Model::$model => $adapter::service::load(cached, root, packed, checkpoint).map(Self::$model),)*
                }
            }

            fn generate(
                &self,
                request: &GenerationRequest,
                settings: &EffectiveSettings,
                checkpoint: impl FnMut(ProgressUpdate<'static>) -> Result<()>,
                #[cfg(feature = "telemetry")] trace: Option<&mut resut_model_mlx::telemetry::Trace>,
            ) -> Result<Vec<u8>> {
                match self {
                    $(Self::$model(pipeline) => $adapter::service::generate(
                        pipeline, request, settings, checkpoint,
                        #[cfg(feature = "telemetry")]
                        trace,
                    ),)*
                }
            }
        }
    };
}
resut_model_store::pinned_models!(adapters);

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
        cached: Option<resut_model_store::CachedWeights>,
        root: &Path,
        packed: Option<resut_contracts::QuantizedBits>,
        checkpoint: impl FnMut() -> Result<()>,
    ) -> Result<()> {
        self.pipeline = Some(Pipeline::load(model, cached, root, packed, checkpoint)?);
        Ok(())
    }

    pub fn generate(
        &self,
        request: &GenerationRequest,
        settings: &EffectiveSettings,
        checkpoint: impl FnMut(ProgressUpdate<'static>) -> Result<()>,
        #[cfg(feature = "telemetry")] trace: Option<&mut resut_model_mlx::telemetry::Trace>,
    ) -> Result<Vec<u8>> {
        self.pipeline
            .as_ref()
            .ok_or_else(|| io::Error::other("requested model is not resident"))?
            .generate(
                request,
                settings,
                checkpoint,
                #[cfg(feature = "telemetry")]
                trace,
            )
    }
}

#[cfg(test)]
pub(super) const QHD_CASES: &[(Model, u64, u64)] = &[
    (Model::Flux, 14_078_577_094, 41_984_330_182),
    (Model::ZImage, 20_252_118_470, 49_226_370_502),
];

/// Shared by submitters under the same store read lease. Parsing a verified
/// tokenizer here never opens a weight shard or initializes Metal.
#[derive(Default)]
pub(super) struct PromptAdmission {
    flux3: std::sync::OnceLock<resut_flux3::PromptTokenizer>,
    qwen: std::sync::OnceLock<resut_qwen_image::PromptTokenizer>,
}

fn tokenizer<'a, T>(
    cache: &'a std::sync::OnceLock<T>,
    lease: &resut_model_store::ReadLease,
    bundle: &resut_model_store::Bundle,
    parse: impl FnOnce(&[u8]) -> Result<T>,
) -> super::jobs::Api<&'a T> {
    if cache.get().is_none() {
        let bytes = lease
            .tokenizer_bytes(bundle)
            .map_err(|e| Box::new(e.structured()))?;
        let tokenizer = parse(&bytes).map_err(|_| {
            Box::new(crate::failure(
                resut_contracts::ErrorCode::IntegrityFailed,
                "Cannot read the installed prompt tokenizer",
            ))
        })?;
        let _ = cache.set(tokenizer);
    }
    Ok(cache.get().expect("initialized tokenizer"))
}

impl Model {
    pub fn accepts_step_override(self) -> bool {
        self != Self::QwenImage
    }

    pub fn max_prompt_bytes(self) -> u64 {
        match self {
            Self::Flux3 => resut_flux3::service::text_allowance(resut_flux3::TEXT_LIMIT),
            Self::QwenImage => {
                resut_qwen_image::service::text_allowance(resut_qwen_image::TEXT_LIMIT)
            }
            _ => 0,
        }
    }

    pub fn prompt_bytes(
        self,
        cache: &PromptAdmission,
        lease: &resut_model_store::ReadLease,
        prompt: &str,
    ) -> super::jobs::Api<u64> {
        match self {
            Self::Flux3 => tokenizer(
                &cache.flux3,
                lease,
                &resut_model_store::FLUX3,
                resut_flux3::PromptTokenizer::from_bytes,
            )?
            .encode(prompt)
            .map(|input| resut_flux3::service::text_allowance(input.token_ids.len())),
            Self::QwenImage => tokenizer(
                &cache.qwen,
                lease,
                &resut_model_store::QWEN_IMAGE,
                resut_qwen_image::PromptTokenizer::from_bytes,
            )?
            .encode(prompt)
            .map(|input| resut_qwen_image::service::text_allowance(input.retained())),
            _ => Ok(0),
        }
        .map_err(|e| {
            let mut error =
                crate::failure(resut_contracts::ErrorCode::InvalidInput, &e.to_string());
            error.context.field = Some(crate::message("/prompt"));
            Box::new(error)
        })
    }

    pub fn install_help(self, precision: &str) -> String {
        match self {
            Self::Flux3 => resut_model_store::FLUX3.import_help(),
            Self::QwenImage => resut_model_store::QWEN_IMAGE.import_help(),
            _ => format!(
                "Run resut model download {} --precision {precision}",
                self.profile().model
            ),
        }
    }
}
