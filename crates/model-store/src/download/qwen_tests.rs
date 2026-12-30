use super::*;
use crate::{CacheInfo, QWEN_IMAGE, QWEN_LOAD_TEMPORARY_BYTES, hub::Snapshot, verification::Cache};
use resut_contracts::{ComponentRole, Count};
use std::collections::{BTreeMap, BTreeSet};

const SNAPSHOT_BYTES: u64 = 33_131_616_761;
const ACTIVE_BYTES: u64 = 30_379_334_224;

#[test]
fn pins_roles_and_buffered_load_match_q1() {
    let catalog = Catalog::pinned(&QWEN_IMAGE);
    let handoff: serde_json::Value = serde_json::from_slice(include_bytes!(
        "../../../../docs/specs/qwen-image-2.1-assets.json"
    ))
    .unwrap();
    assert_eq!(handoff["model"], QWEN_IMAGE.model);
    assert_eq!(handoff["revision"], QWEN_IMAGE.revision);
    assert_eq!(handoff["assets"].as_object().unwrap().len(), 27);
    assert_eq!(catalog.assets.len(), 27);
    let mut paths = BTreeSet::new();
    for asset in &catalog.assets {
        assert!(paths.insert(asset.original_path()));
        let pin = &handoff["assets"][&asset.path];
        assert_eq!(pin["bytes"], asset.bytes);
        assert_eq!(pin["sha256"], asset.sha256.as_str());
        assert_eq!(pin["blob"], asset.blob);
        assert_eq!(asset.xet.is_some(), asset.blob.len() == 64);
    }
    let manifest = catalog.manifest();
    assert_eq!(
        manifest
            .files
            .iter()
            .map(|f| f.size_bytes.get())
            .sum::<u64>(),
        SNAPSHOT_BYTES
    );
    assert_eq!(catalog.runtime_assets().count(), 17);
    assert_eq!(
        catalog.runtime_assets().map(|a| a.bytes).sum::<u64>(),
        15_903_645
    );
    assert_eq!(
        catalog
            .assets
            .iter()
            .filter(|a| a.has_active_tensors())
            .count(),
        7
    );
    let mut largest = 0;
    for (role, dtype, total, active, expected) in [
        (
            ComponentRole::TextEncoder,
            DType::Bf16,
            750,
            397,
            15_136_802_816,
        ),
        (
            ComponentRole::Transformer,
            DType::Bf16,
            297,
            297,
            14_230_249_472,
        ),
        (ComponentRole::Vae, DType::F32, 238, 128, 1_012_281_936),
    ] {
        let tensors = catalog
            .assets
            .iter()
            .filter(|a| a.role == role)
            .flat_map(|a| a.tensors.values());
        assert_eq!(tensors.clone().count(), total);
        let mut count = 0;
        let mut size = 0;
        for spec in tensors.filter(|t| t.active) {
            assert_eq!(spec.tensor.dtype, dtype);
            assert!(!spec.cast_to_bf16);
            let bytes = spec.tensor.shape.iter().map(|d| d.get()).product::<u64>()
                * if dtype == DType::F32 { 4 } else { 2 };
            largest = largest.max(bytes);
            count += 1;
            size += bytes;
        }
        assert_eq!((count, size), (active, expected));
    }
    assert_eq!(largest, 1_244_659_712);
    assert_eq!(
        largest + safetensors::BUFFER_BYTES as u64,
        QWEN_LOAD_TEMPORARY_BYTES
    );
}

#[test]
fn qwen_download_command_is_the_whole_revision_without_patterns() {
    let help = QWEN_IMAGE.import_help();
    let command = format!(
        "hf download {} --revision {}",
        QWEN_IMAGE.model, QWEN_IMAGE.revision
    );
    assert_eq!(
        help.lines()
            .filter(|line| line.starts_with("hf download "))
            .collect::<Vec<_>>(),
        [command.as_str()]
    );
    assert!(!help.contains("--include") && !help.contains("--exclude"));
}

#[test]
fn local_only_pin_explains_the_missing_snapshot() {
    assert!(crate::lookup(QWEN_IMAGE.model, QWEN_IMAGE.revision).is_some());
    assert!(Acquisition::parse(QWEN_IMAGE.model, vec![DType::Bf16]).is_ok());
    for packed in [DType::U4, DType::U8] {
        assert!(Acquisition::for_bundle(&QWEN_IMAGE, false, vec![packed]).is_err());
    }
    let temp = tempfile::tempdir().unwrap();
    let base = temp.path().canonicalize().unwrap();
    let root = base.join("private");
    let mut request = Acquisition::for_bundle(&QWEN_IMAGE, false, vec![DType::Bf16]).unwrap();
    request.cache_root = Some(base.join("hub"));
    let plan = request.plan(&root).unwrap();
    assert!(!plan.supported);
    assert_eq!(plan.files.len(), 27);
    assert_eq!(plan.original_bytes_needed, SNAPSHOT_BYTES);
    assert_eq!(plan.transfer_bytes, 0);
    for offline in [true, false] {
        let failure = request.acquire(&root, offline).unwrap_err();
        if offline {
            assert_eq!(failure.resource, Some("download_required"));
            assert!(failure.message.contains(".gitattributes"));
        } else {
            assert_eq!(failure.code, ErrorCode::UnsupportedCapability);
        }
        for detail in [
            "Qwen Research License Agreement",
            "Research and evaluation use only",
            "https://huggingface.co/Qwen/Qwen-Image-2.1/blob/",
            "/LICENSE",
            "33,131,616,761 bytes",
            "hf download Qwen/Qwen-Image-2.1 --revision d26bb61231c349cf6b7896fa83353113880e1ba3\n",
            "model import",
        ] {
            assert!(failure.message.contains(detail), "{detail}");
        }
    }
    assert!(!root.exists() && !base.join("hub").exists());
}

#[test]
#[ignore = "read only the pinned Qwen snapshot headers, indexes and small files"]
fn snapshot_headers() {
    let hub = cache_root().unwrap();
    let source = Source::cache(&hub, &QWEN_IMAGE).unwrap();
    let catalog = Catalog::pinned(&QWEN_IMAGE);
    let mut indexes = 0;
    let mut active = 0;
    let mut payload = 0;
    for asset in &catalog.assets {
        let mut file = source.read(asset).unwrap();
        safetensors::require_size(&file, &asset.path, asset.bytes).unwrap();
        if asset.path.ends_with(".safetensors") {
            let identity = crate::verification::identity(&file.metadata().unwrap());
            let mode = safetensors::ReadMode::shared(identity, asset, Deadline::start());
            let shard = safetensors::WeightShard::original(file, asset, mode).unwrap();
            if asset.role != ComponentRole::Vae {
                assert!(shard.tensors().iter().all(|t| t.start.is_multiple_of(2)));
            }
            active += shard.tensors().len();
            payload += shard.tensors().iter().map(|t| t.len).sum::<u64>();
        } else {
            assert!(asset.bytes < 12 << 20);
            safetensors::import(
                &mut file,
                std::io::sink(),
                asset,
                &catalog,
                Deadline::start(),
            )
            .unwrap();
            indexes += usize::from(catalog.is_index(&asset.path));
        }
    }
    assert_eq!((indexes, active, payload), (2, 822, ACTIVE_BYTES));
}

#[test]
#[ignore = "rehash all 27 files in the authorized Qwen cache without import or inference"]
fn real_snapshot() {
    let hub = cache_root().unwrap();
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    let cache = Cache {
        root: &root,
        store: &root,
        hub: Some(&hub),
        rehash: true,
    };
    cache.check_roots().unwrap();
    let catalog = Catalog::pinned(&QWEN_IMAGE);
    let snapshot = Snapshot::verified(&cache, &catalog, Deadline::start()).unwrap();
    let info = CacheInfo::new(&snapshot, &catalog);
    assert_eq!(
        (snapshot.files.len(), info.bytes, info.weight_bytes),
        (27, SNAPSHOT_BYTES, ACTIVE_BYTES)
    );
    // Keep shared descriptors read-only. No clones, converted files or model arrays.
    let weights = snapshot.weights_with(&catalog, |_| Ok(None)).unwrap();
    assert_eq!(weights.tokenizer.len(), 11_422_654);
    assert_eq!(weights.configs["vae/config.json"].len(), 2079);
    let mut count = 0;
    let mut total = 0;
    let mut shards = 0;
    for role in [
        ComponentRole::TextEncoder,
        ComponentRole::Transformer,
        ComponentRole::Vae,
    ] {
        for shard in weights.shards(role) {
            shards += 1;
            for t in shard.tensors() {
                println!(
                    "{role:?}\t{}\t{:?}\t{:?}\t{}",
                    t.name, t.dtype, t.shape, t.len
                );
                assert!(!t.cast);
                count += 1;
                total += t.len;
            }
        }
    }
    assert_eq!((shards, count, total), (7, 822, ACTIVE_BYTES));
    println!(
        "27 verified files, {} bytes, {shards} shards, {count} active tensors, {total} bytes",
        info.bytes
    );
}

#[test]
fn turbo_has_its_own_receipt_and_single_text_shard() {
    use crate::{QWEN_IMAGE_TURBO, QWEN_TURBO_VAE_BF16_BYTES};
    let catalog = Catalog::pinned(&QWEN_IMAGE_TURBO);
    let base = Catalog::pinned(&QWEN_IMAGE);
    assert_eq!(catalog.assets.len(), 18);
    assert_eq!(
        catalog.assets.iter().map(|a| a.bytes).sum::<u64>(),
        32_451_624_677
    );
    assert!(!catalog.is_index("text_encoder/model.safetensors.index.json"));
    assert!(catalog.is_index("transformer/diffusion_pytorch_model.safetensors.index.json"));
    let active_text_shards: Vec<_> = catalog
        .assets
        .iter()
        .filter(|a| a.role == ComponentRole::TextEncoder && a.has_active_tensors())
        .collect();
    assert_eq!(active_text_shards.len(), 1);
    let text = active_text_shards[0];
    assert_eq!(
        (text.path.as_str(), text.bytes),
        ("text_encoder/model.safetensors", 17_534_340_584)
    );
    let tensors = |catalog: &Catalog, role| -> BTreeMap<String, (Vec<Count>, bool)> {
        catalog
            .assets
            .iter()
            .filter(|a| a.role == role)
            .flat_map(|a| a.tensors.iter())
            .map(|(name, spec)| (name.clone(), (spec.tensor.shape.clone(), spec.active)))
            .collect()
    };
    for (role, count) in [
        (ComponentRole::TextEncoder, 750),
        (ComponentRole::Transformer, 297),
        (ComponentRole::Vae, 238),
    ] {
        let turbo = tensors(&catalog, role);
        assert_eq!(turbo.len(), count);
        assert_eq!(turbo, tensors(&base, role));
    }
    let mut vae_bytes = 0;
    for asset in &catalog.assets {
        for spec in asset.tensors.values() {
            assert_eq!(spec.tensor.dtype, DType::Bf16);
            assert!(!spec.cast_to_bf16);
            if asset.role == ComponentRole::Vae && spec.active {
                vae_bytes += 2 * spec.tensor.shape.iter().map(|d| d.get()).product::<u64>();
            }
        }
    }
    assert_eq!(vae_bytes, QWEN_TURBO_VAE_BF16_BYTES);
    let help = QWEN_IMAGE_TURBO.import_help();
    assert!(help.contains("32,451,624,677 bytes"));
    assert!(help.contains(&format!(
        "hf download {} --revision {} --exclude 'assets/*'",
        QWEN_IMAGE_TURBO.model, QWEN_IMAGE_TURBO.revision
    )));
    assert!(help.contains("Research and evaluation use only"));
}
