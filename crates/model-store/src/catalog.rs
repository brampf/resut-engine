use std::collections::{BTreeMap, BTreeSet};

use resut_contracts::{
    ComponentRole, Count, DType, GitHash, Identifier, Message, ModelFile, ModelId, ModelManifest,
    PortablePath, Positive, Revision1, Sha256, Tensor, json::decode_object,
};
use serde::{Deserialize, Serialize};

pub const MODEL: &str = "black-forest-labs/FLUX.2-klein-4B";
pub const REVISION: &str = "e7b7dc27f91deacad38e78976d1f2b499d76a294";
pub const CACHE_REPOSITORY: &str = "models--black-forest-labs--FLUX.2-klein-4B";
pub const FORMAT: &str = "mlx-safetensors";
pub const INDEX: &str = "text_encoder/model.safetensors.index.json";

#[derive(Deserialize, Serialize)]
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

pub(crate) struct TensorSpec {
    pub tensor: Tensor,
    pub active: bool,
}

pub(crate) struct Catalog {
    pub assets: Vec<Asset>,
}

impl Catalog {
    pub fn pinned() -> Self {
        #[derive(Deserialize, Serialize)]
        #[serde(deny_unknown_fields)]
        struct Receipt {
            assets: Vec<Asset>,
        }
        let Receipt { mut assets } =
            decode_object(include_bytes!("flux-assets.json")).expect("pinned asset receipt");
        let roles = include_str!("../../../docs/specs/flux2-klein-4b-tensor-roles.tsv");
        for line in roles.lines().skip(1) {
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
            assert!(
                asset
                    .tensors
                    .insert(name.into(), TensorSpec { tensor, active })
                    .is_none()
            );
        }
        Self { assets }
    }

    pub fn manifest(&self) -> ModelManifest {
        ModelManifest {
            manifest_revision: Revision1::V1,
            model: ModelId::new(MODEL.into()).unwrap(),
            upstream_repository: ModelId::new(MODEL.into()).unwrap(),
            revision: GitHash::new(REVISION.into()).unwrap(),
            license: Message::new("Apache-2.0".into()).unwrap(),
            pipeline: Identifier::new("flux2-klein-4b".into()).unwrap(),
            pipeline_revision: Positive::new(1).unwrap(),
            files: self.assets.iter().map(Asset::original_file).collect(),
            conversion: None,
        }
    }

    pub fn index_matches(&self, bytes: &[u8]) -> crate::Result<()> {
        #[derive(Deserialize, Serialize)]
        #[serde(deny_unknown_fields)]
        struct Index {
            metadata: Metadata,
            weight_map: BTreeMap<String, String>,
        }

        #[derive(Deserialize, Serialize)]
        #[serde(deny_unknown_fields)]
        struct Metadata {
            total_parameters: u64,
            total_size: u64,
        }

        let index: Index =
            decode_object(bytes).map_err(|error| crate::Failure::integrity(INDEX, error))?;
        let mut names = BTreeSet::new();
        let mut total_parameters = 0;
        for asset in self
            .assets
            .iter()
            .filter(|asset| asset.role == ComponentRole::TextEncoder)
        {
            for (name, spec) in &asset.tensors {
                let shard = asset
                    .path
                    .strip_prefix("text_encoder/")
                    .expect("text encoder path");
                if !names.insert(name)
                    || index.weight_map.get(name).map(String::as_str) != Some(shard)
                {
                    return Err(crate::Failure::integrity(
                        INDEX,
                        format!("expected tensor {name} in {shard}"),
                    ));
                }
                debug_assert_eq!(spec.tensor.dtype, DType::Bf16);
                total_parameters += spec.tensor.shape.iter().map(|n| n.get()).product::<u64>();
            }
        }
        if names.len() != index.weight_map.len()
            || index.metadata.total_parameters != total_parameters
            || index.metadata.total_size != total_parameters * 2
        {
            return Err(crate::Failure::integrity(
                INDEX,
                "mismatched tensor index totals",
            ));
        }
        Ok(())
    }
}

impl Asset {
    pub fn original_file(&self) -> ModelFile {
        self.file("original", self.bytes, self.sha256.clone(), false)
    }

    pub fn converted_file(&self, bytes: u64, hash: Sha256) -> ModelFile {
        self.file("converted", bytes, hash, true)
    }

    fn file(&self, prefix: &str, bytes: u64, sha256: Sha256, active_only: bool) -> ModelFile {
        ModelFile {
            path: PortablePath::new(format!("{prefix}/{}", self.path)).unwrap(),
            role: self.role,
            size_bytes: Count::new(bytes).unwrap(),
            sha256,
            tensors: self
                .tensors
                .values()
                .filter(|spec| !active_only || spec.active)
                .map(|spec| spec.tensor.clone())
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
    fn catalog_matches_approved_checkpoint_receipt() {
        let handoff: Value =
            decode_object(include_bytes!("../../../docs/specs/checkpoint-assets.json")).unwrap();
        let flux = &handoff["flux2-klein-4b"];
        let catalog = Catalog::pinned();
        assert_eq!(flux["repository"], MODEL);
        assert_eq!(flux["revision"], REVISION);
        assert_eq!(catalog.assets.len(), 18);
        assert_eq!(
            catalog.assets.iter().map(|asset| asset.bytes).sum::<u64>(),
            15_980_131_745
        );
        for asset in catalog
            .assets
            .iter()
            .filter(|asset| !asset.tensors.is_empty())
        {
            let receipt = &flux["assets"][&asset.path];
            assert_eq!(receipt["bytes"], asset.bytes);
            assert_eq!(receipt["sha256"], asset.sha256.as_str());
            assert_eq!(receipt["tensors"], asset.tensors.len());
        }
        assert_eq!(
            catalog
                .assets
                .iter()
                .filter(|asset| asset.has_active_tensors())
                .count(),
            4
        );
        assert_eq!(
            catalog
                .assets
                .iter()
                .flat_map(|asset| asset.tensors.values())
                .filter(|spec| spec.active)
                .count(),
            609
        );
    }
}
