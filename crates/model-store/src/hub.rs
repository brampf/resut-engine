//! Resolve only the catalog's pinned snapshot. A loose blob is never inventory.
use std::{
    fs::File,
    io::{self, Seek},
    path::Path,
};

use resut_contracts::{
    Count, DType, ErrorCode, InstalledPrecision, ModelSource, ModelState, ModelSummary, Profile,
};
use sha2::{Digest, Sha256};

use crate::{
    Failure, Result,
    catalog::Catalog,
    files::{Deadline, Source, asset_error},
    progress::{self, Phase},
    safetensors,
    verification::{self, Cache, Identity},
};

pub(crate) struct Snapshot {
    pub files: Vec<File>,
    fingerprint: [u8; 32],
    identities: Vec<Identity>,
    deadline: Deadline,
}

impl Snapshot {
    fn open(hub: &Path, catalog: &Catalog, deadline: Deadline) -> Result<Self> {
        let source = Source::cache(hub, catalog.bundle)?;
        let mut files = Vec::new();
        let mut identities = Vec::new();
        let mut hash = Sha256::new();
        hash.update(catalog.bundle.revision);
        for asset in &catalog.assets {
            let file = source.read(asset).map_err(|mut error| {
                if catalog.bundle.is_qwen() {
                    error.message.push_str(". ");
                    error.message.push_str(&catalog.bundle.import_help());
                }
                error
            })?;
            safetensors::require_size(&file, &asset.path, asset.bytes)?;
            hash.update(&asset.path);
            hash.update(asset.sha256.as_str());
            let identity = verification::file_identity(&file, &asset.path)?;
            hash.update(identity);
            identities.push(identity);
            files.push(file);
        }
        Ok(Self {
            files,
            identities,
            fingerprint: hash.finalize().into(),
            deadline,
        })
    }

    /// The receipt covers the very descriptors returned here. Re-resolve the
    /// entire namespace after hashing to catch renames as well as in-place edits.
    pub fn verified(cache: &Cache<'_>, catalog: &Catalog, deadline: Deadline) -> Result<Self> {
        Self::verify(cache, catalog, deadline, true, None)
    }

    pub fn verify(
        cache: &Cache<'_>,
        catalog: &Catalog,
        deadline: Deadline,
        hash_missing: bool,
        previous: Option<CacheInfo>,
    ) -> Result<Self> {
        let hub = cache
            .hub
            .ok_or_else(|| Failure::new(ErrorCode::NotFound, "no Hugging Face cache configured"))?;
        let mut snapshot = Self::open(hub, catalog, deadline)?;
        if !cache.rehash && previous.is_some_and(|info| info.fingerprint == snapshot.fingerprint) {
            return Ok(snapshot);
        }
        let receipt_cache = Cache {
            store: hub,
            ..*cache
        };
        let open_receipt = || receipt_cache.open(&format!("hub-{}", catalog.bundle.pipeline));
        let mut receipt = cache.root.exists().then(open_receipt).flatten();
        if !cache.rehash
            && receipt
                .as_mut()
                .is_some_and(|f| verification::matches(f, &snapshot.fingerprint))
        {
            return Ok(snapshot);
        }
        if !hash_missing {
            return Err(Failure::new(
                ErrorCode::Unavailable,
                "cache snapshot needs verification",
            ));
        }
        if let Some(file) = &mut receipt {
            let _ = file.set_len(0);
        }
        // APFS may defer the ctime update after a sibling clone is deleted.
        // Retry once with fresh descriptors, never carry hashes across identities.
        for retry in [false, true] {
            for (file, asset) in snapshot.files.iter_mut().zip(&catalog.assets) {
                deadline.check()?;
                progress::begin(Phase::Rehash, &asset.path, asset.bytes);
                safetensors::import(file, io::sink(), asset, catalog, deadline)?;
                file.rewind().map_err(|e| asset_error(&asset.path, e))?;
            }
            deadline.check()?;
            let current = Self::open(hub, catalog, deadline)?;
            if current.fingerprint == snapshot.fingerprint {
                break;
            }
            if retry {
                return Err(Failure::integrity(
                    "snapshot",
                    "Hugging Face cache changed during verification",
                ));
            }
            snapshot = current;
        }
        if let Some(mut file) = receipt.or_else(open_receipt) {
            verification::record(&mut file, &snapshot.fingerprint);
        }
        Ok(snapshot)
    }
}

/// Owned descriptors and verified runtime bytes. No path is reopened by an adapter.
pub struct CachedWeights {
    bundle: &'static crate::Bundle,
    pub tokenizer: Vec<u8>,
    pub configs: std::collections::BTreeMap<String, Vec<u8>>,
    shards: Vec<(resut_contracts::ComponentRole, safetensors::WeightShard)>,
}

impl CachedWeights {
    pub fn model(&self) -> &'static str {
        self.bundle.model
    }

    pub fn shards(
        &self,
        role: resut_contracts::ComponentRole,
    ) -> impl Iterator<Item = &safetensors::WeightShard> {
        self.shards
            .iter()
            .filter(move |(r, _)| *r == role)
            .map(|(_, shard)| shard)
    }
}

impl Snapshot {
    pub fn weights(
        self,
        root: &crate::files::Directory,
        catalog: &Catalog,
    ) -> Result<CachedWeights> {
        self.weights_with(catalog, |file| root.anonymous_clone(file))
    }

    pub(crate) fn weights_with(
        self,
        catalog: &Catalog,
        isolate: impl Fn(&File) -> Result<Option<File>>,
    ) -> Result<CachedWeights> {
        use resut_contracts::ComponentRole;
        use safetensors::ReadMode;
        use std::io::Read;
        let mut tokenizer = Vec::new();
        let mut configs = std::collections::BTreeMap::new();
        let qwen = catalog.bundle.is_qwen();
        let mut shards = Vec::new();
        for ((file, identity), asset) in self
            .files
            .into_iter()
            .zip(self.identities)
            .zip(&catalog.assets)
        {
            let is_tokenizer = asset.path == catalog.bundle.tokenizer;
            if is_tokenizer
                || (qwen
                    && (asset.path.ends_with("config.json") || asset.path == "model_index.json"))
            {
                let mut bytes = Vec::with_capacity(asset.bytes as usize);
                (&file)
                    .take(asset.bytes)
                    .read_to_end(&mut bytes)
                    .map_err(|e| asset_error(&asset.path, e))?;
                if safetensors::finish_hash(Sha256::new_with_prefix(&bytes)) != asset.sha256 {
                    return Err(Failure::integrity(
                        &asset.path,
                        if is_tokenizer {
                            "tokenizer changed during load"
                        } else {
                            "configuration changed during load"
                        },
                    ));
                }
                if is_tokenizer {
                    tokenizer = bytes;
                } else {
                    configs.insert(asset.path.clone(), bytes);
                }
            }
            if !asset.has_active_tensors() {
                continue;
            }
            let map = asset.role == ComponentRole::TextEncoder
                && catalog.bundle.pipeline == crate::FLUX.pipeline;
            // Even buffered shards can be consumed much later, notably the
            // FLUX 3 decoder after denoising. Isolate all active payloads.
            let (file, mode) = match isolate(&file)? {
                Some(clone) => {
                    // The initial identity predates the receipt check. If it
                    // changes, authenticate the clone we will actually use.
                    let mut replacement = None;
                    verification::refresh_shared_identity(&file, &asset.path, identity, || {
                        // Take a fresh clone inside the new identity fence so
                        // an edit after the first clone is also detected.
                        self.deadline.check()?;
                        let fresh = isolate(&file)?
                            .ok_or_else(|| verification::shared_change(&asset.path))?;
                        let before = verification::file_identity(&fresh, &asset.path)?;
                        safetensors::rehash_shared(
                            &fresh,
                            &asset.path,
                            asset.bytes,
                            &asset.sha256,
                            self.deadline,
                        )?;
                        if verification::file_identity(&fresh, &asset.path)? != before {
                            return Err(verification::shared_change(&asset.path));
                        }
                        replacement = Some(fresh);
                        Ok(())
                    })?;
                    (
                        replacement.unwrap_or(clone),
                        if map {
                            ReadMode::Mapped
                        } else {
                            ReadMode::Buffered
                        },
                    )
                }
                None => (file, ReadMode::shared(identity, asset, self.deadline)),
            };
            let shard = safetensors::WeightShard::original(file, asset, mode)?;
            shards.push((asset.role, shard));
        }
        Ok(CachedWeights {
            bundle: catalog.bundle,
            tokenizer,
            configs,
            shards,
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CacheInfo {
    pub fingerprint: [u8; 32],
    pub bytes: u64,
    pub weight_bytes: u64,
}

impl CacheInfo {
    pub(crate) fn new(snapshot: &Snapshot, catalog: &Catalog) -> Self {
        Self {
            fingerprint: snapshot.fingerprint,
            bytes: catalog.assets.iter().map(|a| a.bytes).sum(),
            weight_bytes: Self::active_bytes(catalog),
        }
    }

    fn active_bytes(catalog: &Catalog) -> u64 {
        catalog
            .assets
            .iter()
            .flat_map(|asset| asset.tensors.values().map(move |spec| (asset, spec)))
            .filter(|(_, spec)| spec.active)
            .map(|(asset, spec)| {
                let width = if spec.converted_dtype() == DType::F32
                    || (catalog.bundle.widens_vae()
                        && asset.role == resut_contracts::ComponentRole::Vae)
                {
                    4
                } else {
                    2
                };
                spec.tensor.shape.iter().map(|n| n.get()).product::<u64>() * width
            })
            .sum()
    }
    pub fn report(self, summary: &mut ModelSummary) {
        summary.cache_bytes = Some(Count::new(self.bytes).unwrap());
        summary
            .installed_precisions
            .get_or_insert_default()
            .push(InstalledPrecision {
                precision: DType::Bf16,
                profile: Profile::Reference,
                state: ModelState::Available,
                source: Some(ModelSource::HuggingFaceCache),
                store_bytes: Count::new(0).unwrap(),
                admissible_max_square: None,
            });
        summary.state = ModelState::Available;
    }
}

pub(crate) fn add_to_summary(
    summary: &mut ModelSummary,
    catalog: &Catalog,
    cache: &Cache<'_>,
    deadline: Deadline,
    inspecting: bool,
) -> Result<()> {
    if summary
        .installed_precisions
        .iter()
        .flatten()
        .any(|v| v.precision == DType::Bf16)
    {
        return Ok(());
    }
    match Snapshot::verified(cache, catalog, deadline) {
        Ok(snapshot) => CacheInfo::new(&snapshot, catalog).report(summary),
        Err(e) if e.code == ErrorCode::NotFound => {}
        Err(e) if matches!(e.code, ErrorCode::Cancelled | ErrorCode::DeadlineExceeded) => {
            return Err(e);
        }
        // A failing cache entry must not hide a different model or prevent
        // use of a working private precision. Inspection retains the cause.
        Err(e) if summary.state == ModelState::Absent => {
            if inspecting {
                return Err(e);
            }
            summary.state = ModelState::Error;
        }
        Err(_) => {}
    }
    Ok(())
}

#[test]
fn charge_active_runtime_payload_independently_of_shared_disk_size() {
    for (bundle, bytes) in [
        (&crate::FLUX, 14_078_506_566),
        (&crate::Z_IMAGE, 20_251_977_862),
        (&crate::FLUX3, 17_192_461_452),
        (&crate::QWEN_IMAGE, 30_379_334_224),
        (&crate::QWEN_IMAGE_TURBO, 30_379_334_224),
    ] {
        assert_eq!(CacheInfo::active_bytes(&Catalog::pinned(bundle)), bytes);
    }
}
