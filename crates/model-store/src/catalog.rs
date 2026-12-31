use std::collections::{BTreeMap, BTreeSet};

use resut_contracts::{
    ComponentRole, Count, DType, GitHash, Identifier, Message, ModelFile, ModelId, ModelManifest,
    PortablePath, Positive, Revision1, Sha256, Tensor, json::decode_object,
};
use serde::{Deserialize, Serialize};

pub const FORMAT: &str = "mlx-safetensors";
const TEXT_INDEX: &str = "text_encoder/model.safetensors.index.json";

pub struct Bundle {
    pub tokenizer: &'static str,
    extra_runtime: &'static [&'static str],
    pub(crate) local_only: bool,
    pub model: &'static str,
    pub revision: &'static str,
    pub pipeline: &'static str,
    pub(crate) cache_repository: &'static str,
    pub(crate) conversion_revision: u64,
    pub(crate) license: &'static str,
    receipt: &'static [u8],
    roles: &'static str,
    indexes: &'static [&'static str],
    cast_component: Option<ComponentRole>,
}

pub static FLUX: Bundle = Bundle {
    extra_runtime: &[],
    local_only: false,
    tokenizer: "tokenizer/tokenizer.json",
    model: "black-forest-labs/FLUX.2-klein-4B",
    revision: "e7b7dc27f91deacad38e78976d1f2b499d76a294",
    pipeline: "flux2-klein-4b",
    cache_repository: "models--black-forest-labs--FLUX.2-klein-4B",
    conversion_revision: 1,
    license: "Apache-2.0",
    receipt: include_bytes!("../../../swift/Sources/ResutEngine/Assets/flux-assets.json"),
    roles: include_str!("../../../docs/specs/flux2-klein-4b-tensor-roles.tsv"),
    indexes: &[TEXT_INDEX],
    cast_component: None,
};

pub static Z_IMAGE: Bundle = Bundle {
    extra_runtime: &[],
    local_only: false,
    tokenizer: "tokenizer/tokenizer.json",
    model: "Tongyi-MAI/Z-Image-Turbo",
    revision: "f332072aa78be7aecdf3ee76d5c247082da564a6",
    pipeline: "z-image-turbo",
    cache_repository: "models--Tongyi-MAI--Z-Image-Turbo",
    conversion_revision: 2,
    license: "Apache-2.0",
    receipt: include_bytes!("../../../swift/Sources/ResutEngine/Assets/z-image-assets.json"),
    roles: include_str!("../../../docs/specs/z-image-turbo-tensor-roles.tsv"),
    indexes: &[
        TEXT_INDEX,
        "transformer/diffusion_pytorch_model.safetensors.index.json",
    ],
    cast_component: Some(ComponentRole::Transformer),
};

pub static FLUX3: Bundle = Bundle {
    tokenizer: "text_encoder/tokenizer.json",
    extra_runtime: &[
        "config.json",
        "text_encoder/config.json",
        "text_encoder/tokenizer_config.json",
        "transformer/config.json",
        "vae/config.json",
        "LICENSE.md",
        "NOTICE.md",
        "README.md",
        "text_encoder/LICENSE",
        "text_encoder/README.md",
    ],
    local_only: true,
    model: "black-forest-labs/flux-3-image-klein",
    revision: "3b767ff9b5261d71645e2ec49d87d298d955238d",
    pipeline: "flux3-image-klein",
    cache_repository: "models--black-forest-labs--flux-3-image-klein",
    conversion_revision: 3,
    license: concat!(
        "FLUX Kommunity License v1.0 (Black Forest Labs, gated, local import only) ",
        "https://huggingface.co/black-forest-labs/flux-3-image-klein/blob/3b767ff9b5261d71645e2ec49d87d298d955238d/LICENSE.md ",
        "Limited non-commercial use. Commercial output generation only for qualifying users below ",
        "USD 5 million gross annualized revenue including affiliates, subject to section 2(e) ",
        "review/filtering and disclosure conditions. Text encoder and tokenizer under Apache-2.0. ",
        "Notice https://huggingface.co/black-forest-labs/flux-3-image-klein/blob/3b767ff9b5261d71645e2ec49d87d298d955238d/NOTICE.md ",
        "Acceptable Use Policy https://bfl.ai/legal/usage-policy",
    ),
    receipt: include_bytes!("../../../swift/Sources/ResutEngine/Assets/flux3-assets.json"),
    roles: include_str!("../../../docs/specs/flux3-image-klein-tensor-roles.tsv"),
    indexes: &[
        TEXT_INDEX,
        "transformer/diffusion_pytorch_model.safetensors.index.json",
    ],
    cast_component: None,
};

/// Minimum scratch space in addition to the active weights for a buffered
/// Qwen load. The embedding is accumulated once before MLX copies it.
pub const QWEN_LOAD_TEMPORARY_BYTES: u64 = 1_244_659_712 + crate::safetensors::BUFFER_BYTES as u64;

pub static QWEN_IMAGE: Bundle = Bundle {
    tokenizer: "processor/tokenizer.json",
    extra_runtime: &[
        "LICENSE",
        "README.md",
        "model_index.json",
        "processor/added_tokens.json",
        "processor/chat_template.jinja",
        "processor/merges.txt",
        "processor/preprocessor_config.json",
        "processor/special_tokens_map.json",
        "processor/tokenizer_config.json",
        "processor/video_preprocessor_config.json",
        "processor/vocab.json",
        "scheduler/scheduler_config.json",
        "text_encoder/config.json",
        "text_encoder/generation_config.json",
        "transformer/config.json",
        "vae/config.json",
    ],
    local_only: true,
    model: "Qwen/Qwen-Image-2.1",
    revision: "d26bb61231c349cf6b7896fa83353113880e1ba3",
    pipeline: "qwen-image-2.1",
    cache_repository: "models--Qwen--Qwen-Image-2.1",
    conversion_revision: 3,
    license: concat!(
        "Qwen Research License Agreement (Hangzhou Tongyi Laboratory Technology Co., Ltd.). ",
        "Research and evaluation use only. ",
        "https://huggingface.co/Qwen/Qwen-Image-2.1/blob/d26bb61231c349cf6b7896fa83353113880e1ba3/LICENSE"
    ),
    receipt: include_bytes!("../../../swift/Sources/ResutEngine/Assets/qwen-image-assets.json"),
    roles: include_str!("../../../docs/specs/qwen-image-2.1-tensor-roles.tsv"),
    indexes: &[
        TEXT_INDEX,
        "transformer/diffusion_pytorch_model.safetensors.index.json",
    ],
    cast_component: None,
};

/// Stored BF16 payload of the active Turbo decoder coefficients. The FP32
/// widening can overlap their source allocations until evaluation completes.
pub const QWEN_TURBO_VAE_BF16_BYTES: u64 = 506_140_968;

pub static QWEN_IMAGE_TURBO: Bundle = Bundle {
    tokenizer: "processor/tokenizer.json",
    extra_runtime: &[
        "LICENSE",
        "README.md",
        "model_index.json",
        "processor/chat_template.jinja",
        "processor/processor_config.json",
        "processor/tokenizer_config.json",
        "scheduler/scheduler_config.json",
        "text_encoder/config.json",
        "text_encoder/generation_config.json",
        "transformer/config.json",
        "vae/config.json",
    ],
    local_only: true,
    model: "Qwen/Qwen-Image-2.1-Turbo",
    revision: "fc13ba1986fcb905854dc8de2f52eee395f49b5b",
    pipeline: "qwen-image-2.1-turbo",
    cache_repository: "models--Qwen--Qwen-Image-2.1-Turbo",
    conversion_revision: 3,
    license: concat!(
        "Qwen Research License Agreement (Hangzhou Tongyi Laboratory Technology Co., Ltd.). ",
        "Research and evaluation use only. ",
        "https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/fc13ba1986fcb905854dc8de2f52eee395f49b5b/LICENSE"
    ),
    receipt: include_bytes!(
        "../../../swift/Sources/ResutEngine/Assets/qwen-image-turbo-assets.json"
    ),
    roles: include_str!("../../../docs/specs/qwen-image-2.1-turbo-tensor-roles.tsv"),
    indexes: &["transformer/diffusion_pytorch_model.safetensors.index.json"],
    cast_component: None,
};

pub const MODEL_RECOMMENDATION: &str = concat!(
    "  Qwen-Image-2.1-Turbo is the recommended Qwen model (8 fixed steps).\n",
    "  Qwen-Image-2.1 remains available with 40 fixed steps.\n",
);

// One ordered list for the offline catalog and the daemon's typed adapters.
// The store never links an inference crate. Only the daemon resolves the crate names.
#[macro_export]
macro_rules! pinned_models {
    ($register:ident) => {
        $register! {
            Flux => FLUX, resut_flux;
            ZImage => Z_IMAGE, resut_z_image;
            Flux3 => FLUX3, resut_flux3;
            QwenImageTurbo => QWEN_IMAGE_TURBO, qwen_image_turbo;
            QwenImage => QWEN_IMAGE, resut_qwen_image;
        }
    };
}

macro_rules! catalog {
    ($($model:ident => $bundle:ident, $adapter:ident;)*) => {
        pub const BUNDLES: &[&Bundle] = &[$(&$bundle,)*];
    };
}
pinned_models!(catalog);

impl Bundle {
    pub(crate) fn is_qwen(&self) -> bool {
        matches!(self.pipeline, "qwen-image-2.1" | "qwen-image-2.1-turbo")
    }

    pub(crate) fn widens_vae(&self) -> bool {
        self.pipeline == QWEN_IMAGE_TURBO.pipeline
    }

    pub fn import_help(&self) -> String {
        if self.widens_vae() {
            return format!(
                concat!(
                    "{0} is the recommended Qwen model (8 fixed steps). ",
                    "The Engine requires 18 pinned files (32,451,624,677 bytes). ",
                    "{2} Review the terms before use. If authorized, use the Hugging Face client.\n",
                    "hf download {0} --revision {1} --exclude 'assets/*'\n",
                    "The Engine reads the cache directly. For local files use ",
                    "resut model import {0} --revision {1} --directory PATH."
                ),
                self.model, self.revision, self.license
            );
        }
        if self.is_qwen() {
            return format!(
                concat!(
                    "The Engine requires 27 pinned files from {0} (33,131,616,761 bytes). ",
                    "The full download also includes assets/qr.png, which the Engine ignores. ",
                    "{2} Review the terms before use. If authorized, use the Hugging Face client.\n",
                    "hf download {0} --revision {1}\n",
                    "The Engine reads the cache directly. For local files use ",
                    "resut model import {0} --revision {1} --directory PATH."
                ),
                self.model, self.revision, self.license
            );
        }
        format!(
            "Review and accept the terms yourself at https://huggingface.co/{0} and obtain revision {1}. A complete authorized Hugging Face cache snapshot works directly. Check it with resut model download {0} --offline --precision bf16 or use resut model import {0} --revision {1} --directory PATH for loose files. {2}",
            self.model, self.revision, self.license
        )
    }

    pub fn require_precision(&self, precision: DType) -> crate::Result<()> {
        if precision == DType::Bf16 {
            return Ok(());
        }
        Err(crate::Failure::new(
            resut_contracts::ErrorCode::UnsupportedCapability,
            format!("{} does not support precision {precision:?}", self.model),
        )
        .at("/precision"))
    }

    pub(crate) fn casts(&self, role: ComponentRole, dtype: DType) -> bool {
        self.cast_component == Some(role) && dtype == DType::F32
    }
}

#[cfg(test)]
pub(crate) static TEST: Bundle = Bundle {
    extra_runtime: &[],
    local_only: false,
    model: "test/fixture",
    revision: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    pipeline: "fixture",
    cache_repository: "models--test--fixture",
    conversion_revision: 1,
    license: "MIT",
    receipt: br#"{"assets":[]}"#,
    roles: "",
    indexes: &[],
    cast_component: None,
    tokenizer: "text_encoder/tokenizer.json",
};

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Asset {
    pub path: String,
    pub role: ComponentRole,
    pub bytes: u64,
    pub sha256: Sha256,
    pub blob: String,
    pub xet: Option<Sha256>,
    #[serde(skip)]
    pub tensors: BTreeMap<String, TensorSpec>,
}

#[derive(Clone)]
pub(crate) struct TensorSpec {
    pub tensor: Tensor,
    pub active: bool,
    pub cast_to_bf16: bool,
}

impl TensorSpec {
    pub fn converted_dtype(&self) -> DType {
        if self.cast_to_bf16 {
            DType::Bf16
        } else {
            self.tensor.dtype
        }
    }
}

pub(crate) struct Catalog {
    pub bundle: &'static Bundle,
    pub assets: Vec<Asset>,
}

impl Catalog {
    pub fn runtime_assets(&self) -> impl Iterator<Item = &Asset> {
        self.assets.iter().filter(|asset| {
            asset.path == self.bundle.tokenizer
                || self.bundle.extra_runtime.contains(&asset.path.as_str())
        })
    }

    pub fn pinned(bundle: &'static Bundle) -> Self {
        #[derive(Deserialize, Serialize)]
        #[serde(deny_unknown_fields)]
        struct Receipt {
            assets: Vec<Asset>,
        }
        let Receipt { mut assets } = decode_object(bundle.receipt).expect("pinned asset receipt");
        for line in bundle.roles.lines().skip(1) {
            let [path, name, dtype, shape, usage, _] = line
                .split('\t')
                .collect::<Vec<_>>()
                .try_into()
                .expect("tensor role row");
            if usage == "alternate" {
                continue;
            }
            let asset = assets
                .iter_mut()
                .find(|asset| asset.path == path)
                .expect("known asset");
            let shape = if shape == "scalar" {
                Vec::new()
            } else {
                shape
                    .split('×')
                    .map(|dimension| Count::new(dimension.parse().expect("dimension")).unwrap())
                    .collect()
            };
            let dtype = serde_json::from_value(dtype.to_ascii_lowercase().into()).expect("dtype");
            let tensor = Tensor {
                name: Message::new(name.into()).unwrap(),
                shape,
                dtype,
            };
            let active = match usage {
                "active" => true,
                "unused" => false,
                _ => panic!("unknown tensor usage"),
            };
            let cast_to_bf16 = active && bundle.casts(asset.role, dtype);
            assert!(
                asset
                    .tensors
                    .insert(
                        name.into(),
                        TensorSpec {
                            tensor,
                            active,
                            cast_to_bf16
                        }
                    )
                    .is_none()
            );
        }
        Self { bundle, assets }
    }

    pub fn manifest(&self) -> ModelManifest {
        ModelManifest {
            manifest_revision: Revision1::V1,
            model: ModelId::new(self.bundle.model.into()).unwrap(),
            upstream_repository: ModelId::new(self.bundle.model.into()).unwrap(),
            revision: GitHash::new(self.bundle.revision.into()).unwrap(),
            license: Message::new(self.bundle.license.into()).unwrap(),
            pipeline: Identifier::new(self.bundle.pipeline.into()).unwrap(),
            pipeline_revision: Positive::new(1).unwrap(),
            files: self.assets.iter().map(Asset::original_file).collect(),
            conversion: None,
        }
    }

    pub fn is_index(&self, path: &str) -> bool {
        self.bundle.indexes.contains(&path)
    }

    pub fn index_matches(&self, path: &str, bytes: &[u8]) -> crate::Result<()> {
        #[derive(Deserialize, Serialize)]
        #[serde(deny_unknown_fields)]
        struct Index {
            metadata: Metadata,
            weight_map: BTreeMap<String, String>,
        }

        #[derive(Deserialize, Serialize)]
        #[serde(deny_unknown_fields)]
        struct Metadata {
            #[serde(default, skip_serializing_if = "Option::is_none")]
            total_parameters: Option<u64>,
            total_size: u64,
        }

        let index: Index =
            decode_object(bytes).map_err(|error| crate::Failure::integrity(path, error))?;
        let (directory, _) = path.rsplit_once('/').expect("component index path");
        let mut names = BTreeSet::new();
        let mut total_parameters = 0;
        let mut total_size = 0;
        for asset in &self.assets {
            let (parent, shard) = asset.path.rsplit_once('/').unwrap_or(("", &asset.path));
            if parent != directory {
                continue;
            }
            for (name, spec) in &asset.tensors {
                if !names.insert(name)
                    || index.weight_map.get(name).map(String::as_str) != Some(shard)
                {
                    return Err(crate::Failure::integrity(
                        path,
                        format!("expected tensor {name} in {shard}"),
                    ));
                }
                let parameters = spec.tensor.shape.iter().map(|n| n.get()).product::<u64>();
                let width = match spec.tensor.dtype {
                    DType::Bf16 => 2,
                    DType::F32 => 4,
                    DType::I64 => 8,
                    _ => unreachable!("pinned index dtype"),
                };
                total_parameters += parameters;
                total_size += parameters * width;
            }
        }
        if names.len() != index.weight_map.len()
            || index
                .metadata
                .total_parameters
                .is_some_and(|count| count != total_parameters)
            || index.metadata.total_size != total_size
        {
            return Err(crate::Failure::integrity(
                path,
                "mismatched tensor index totals",
            ));
        }
        Ok(())
    }
}

impl Asset {
    /// PortablePath forbids dot-prefixed components in private manifests.
    /// Always resolve the literal upstream path in the source snapshot.
    pub fn original_path(&self) -> &str {
        match self.path.as_str() {
            ".gitattributes" => "gitattributes",
            path => path,
        }
    }

    pub fn original_file(&self) -> ModelFile {
        self.file("original", self.bytes, self.sha256.clone(), false)
    }

    pub fn converted_file(&self, prefix: &str, bytes: u64, hash: Sha256) -> ModelFile {
        self.file(prefix, bytes, hash, true)
    }

    fn file(&self, prefix: &str, bytes: u64, sha256: Sha256, active_only: bool) -> ModelFile {
        ModelFile {
            path: PortablePath::new(format!("{prefix}/{}", self.original_path())).unwrap(),
            role: self.role,
            size_bytes: Count::new(bytes).unwrap(),
            sha256,
            tensors: self
                .tensors
                .values()
                .filter(|spec| !active_only || spec.active)
                .map(|spec| {
                    let mut tensor = spec.tensor.clone();
                    if active_only {
                        tensor.dtype = spec.converted_dtype();
                    }
                    tensor
                })
                .collect(),
        }
    }

    pub fn has_active_tensors(&self) -> bool {
        self.tensors.values().any(|spec| spec.active)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

    use super::*;

    #[test]
    fn registry_keys_and_runtime_assets_are_unambiguous() {
        let mut pipelines = BTreeSet::new();
        let mut identities = BTreeSet::new();
        for bundle in BUNDLES {
            assert!(pipelines.insert(bundle.pipeline));
            assert!(identities.insert((bundle.model, bundle.revision)));
            let catalog = Catalog::pinned(bundle);
            assert!(
                catalog
                    .assets
                    .iter()
                    .any(|asset| asset.path == bundle.tokenizer)
            );
        }
    }

    #[test]
    fn catalogs_match_approved_checkpoint_receipts() {
        let handoff: Value =
            decode_object(include_bytes!("../../../docs/specs/checkpoint-assets.json")).unwrap();
        for (bundle, file_count, bytes, shards, casts) in [
            (&FLUX, 18, 15_980_131_745, 4, 0),
            (&Z_IMAGE, 19, 32_848_305_533, 6, 521),
        ] {
            let receipt = &handoff[bundle.pipeline];
            let catalog = Catalog::pinned(bundle);
            assert_eq!(receipt["repository"], bundle.model);
            assert_eq!(receipt["revision"], bundle.revision);
            assert_eq!(catalog.assets.len(), file_count);
            assert_eq!(
                catalog.assets.iter().map(|asset| asset.bytes).sum::<u64>(),
                bytes
            );
            for asset in catalog
                .assets
                .iter()
                .filter(|asset| !asset.tensors.is_empty())
            {
                let expected = &receipt["assets"][&asset.path];
                assert_eq!(expected["bytes"], asset.bytes);
                assert_eq!(expected["sha256"], asset.sha256.as_str());
                assert_eq!(expected["tensors"], asset.tensors.len());
            }
            assert_eq!(
                catalog
                    .assets
                    .iter()
                    .filter(|asset| asset.has_active_tensors())
                    .count(),
                shards
            );
            let specs = || {
                catalog
                    .assets
                    .iter()
                    .flat_map(|asset| asset.tensors.values())
            };
            assert_eq!(
                receipt["counts"]["active"],
                specs().filter(|spec| spec.active).count()
            );
            assert_eq!(
                receipt["counts"]["unused"],
                specs().filter(|spec| !spec.active).count()
            );
            assert_eq!(specs().filter(|spec| spec.cast_to_bf16).count(), casts);
            assert!(
                specs()
                    .filter(|spec| spec.active)
                    .all(|spec| spec.converted_dtype() == DType::Bf16)
            );
        }
    }
}
