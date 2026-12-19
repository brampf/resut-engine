use std::io::Read;

use resut_contracts::{Command, ComponentRole, ModelManifest, ModelState, Quantization, Reply};

use super::*;
use crate::{FLUX3, Removal, runtime_paths};

const ORIGINALS: u64 = 20_321_000_992;
const PAYLOAD: u64 = 17_192_461_452;
const CONVERTED: u64 = 17_192_561_420;
const RUNTIME: u64 = 7_100_068;

#[test]
fn receipt_matches_handoff_and_only_active_weights_are_retained() {
    let handoff: serde_json::Value = serde_json::from_slice(include_bytes!(
        "../../../../docs/specs/flux3-image-klein-assets.json"
    ))
    .unwrap();
    let catalog = Catalog::pinned(&FLUX3);
    assert_eq!(handoff["model"], FLUX3.model);
    assert_eq!(handoff["revision"], FLUX3.revision);
    assert_eq!(catalog.assets.len(), 26);
    assert_eq!(
        handoff["assets"].as_object().unwrap().len(),
        catalog.assets.len()
    );
    let mut names = std::collections::BTreeSet::new();
    for asset in &catalog.assets {
        assert!(names.insert(&asset.path));
        let expected = &handoff["assets"][&asset.path];
        assert_eq!(expected["bytes"], asset.bytes);
        assert_eq!(expected["sha256"], asset.sha256.as_str());
    }
    assert_eq!(
        catalog
            .assets
            .iter()
            .map(|a| a.tensors.len())
            .sum::<usize>(),
        1323
    );
    assert_eq!(
        catalog.runtime_assets().map(|a| a.bytes).sum::<u64>(),
        RUNTIME
    );
    for (role, dtype, count, bytes) in [
        (ComponentRole::TextEncoder, DType::Bf16, 353, 7_237_484_544),
        (ComponentRole::Transformer, DType::Bf16, 316, 9_756_494_848),
        (ComponentRole::Vae, DType::F32, 142, 198_482_060),
    ] {
        let active = catalog
            .assets
            .iter()
            .filter(|a| a.role == role)
            .flat_map(|a| a.tensors.values())
            .filter(|spec| spec.active);
        let mut size = 0;
        let mut tensors = 0;
        for spec in active {
            assert_eq!(spec.tensor.dtype, dtype);
            assert_eq!(spec.converted_dtype(), dtype);
            tensors += 1;
            size += spec.tensor.shape.iter().map(|d| d.get()).product::<u64>()
                * if dtype == DType::F32 { 4 } else { 2 };
        }
        assert_eq!((tensors, size), (count, bytes));
    }
}

#[test]
fn gated_plan_and_refusal_precede_staging_and_transfer() {
    for bits in [DType::U4, DType::U8] {
        let failure = Acquisition::for_bundle(&FLUX3, false, vec![DType::Bf16, bits])
            .err()
            .unwrap();
        assert_eq!(failure.code, ErrorCode::UnsupportedCapability);
    }
    let temp = tempfile::tempdir().unwrap();
    let base = temp.path().canonicalize().unwrap();
    let root = base.join("store");
    let mut request = Acquisition::for_bundle(&FLUX3, false, vec![DType::Bf16]).unwrap();
    request.cache_root = Some(base.join("empty"));
    let plan = request.plan(&root).unwrap();
    assert!(!plan.supported);
    assert_eq!(plan.files.len(), 26);
    assert_eq!(plan.original_bytes_needed, ORIGINALS);
    assert_eq!(plan.conversion_bytes_needed, PAYLOAD + 6 * 1024 * 1024);
    assert_eq!(
        plan.required_free_bytes,
        ORIGINALS + plan.conversion_bytes_needed
    );
    assert_eq!(plan.transfer_bytes, 0);
    assert_eq!(plan.license, request.catalog.manifest().license.as_str());
    for fact in [
        "FLUX Kommunity License v1.0",
        "LICENSE.md",
        "non-commercial",
        "including affiliates",
        "2(e)",
        "Apache-2.0",
    ] {
        assert!(plan.license.contains(fact));
    }
    for offline in [false, true] {
        let error = request
            .stage_with(&root, (!offline).then_some(base.as_path()))
            .err()
            .unwrap();
        assert!(
            error
                .message
                .contains("https://huggingface.co/black-forest-labs/flux-3-image-klein")
        );
        assert!(error.message.contains("model import"));
        assert!(error.message.contains("--offline"));
        if offline {
            assert_eq!(error.field.as_deref(), Some("LICENSE.md"));
            assert_eq!(error.resource, Some("download_required"));
        } else {
            assert_eq!(error.code, ErrorCode::UnsupportedCapability);
        }
        assert!(!root.exists());
    }
}

#[test]
fn gated_cache_requires_a_verified_snapshot_and_leaves_it_intact() {
    let temp = tempfile::tempdir().unwrap();
    let base = temp.path().canonicalize().unwrap();
    let root = base.join("store");
    let hub = base.join("hub");
    let repo = hub.join(FLUX3.cache_repository);
    let snapshot = repo.join("snapshots").join(FLUX3.revision);
    let mut request = Acquisition::for_bundle(&FLUX3, false, vec![DType::Bf16]).unwrap();
    request.cache_root = Some(hub);
    request.catalog.assets.truncate(1);
    let asset = &mut request.catalog.assets[0];
    let bytes = b"fixture";
    asset.bytes = bytes.len() as u64;
    asset.sha256 = safetensors::finish_hash(<sha2::Sha256 as sha2::Digest>::new_with_prefix(bytes));
    let path = snapshot.join(&asset.path);
    std::fs::create_dir_all(repo.join("blobs")).unwrap();
    std::fs::write(repo.join("blobs").join(&asset.blob), bytes).unwrap();
    assert!(!request.plan(&root).unwrap().supported);
    std::fs::create_dir_all(snapshot).unwrap();
    std::fs::write(&path, b"corrupt").unwrap();
    assert!(request.stage(&root, true).is_err());
    assert!(!root.exists());
    std::fs::write(&path, bytes).unwrap();
    let plan = request.stage(&root, true).unwrap().publish().unwrap();
    assert!(plan.supported);
    assert_eq!((plan.cache_bytes, plan.transfer_bytes), (7, 0));
    assert_eq!(std::fs::read(path).unwrap(), bytes);
    assert_eq!(
        std::fs::read(FLUX3.entry_path(&root).join("original/LICENSE.md")).unwrap(),
        bytes
    );
}

#[test]
#[ignore = "full authorized cache import and conversion into a fresh RESUT_FLUX3_STORE_ROOT"]
fn flux3_real_conversion() {
    let root = PathBuf::from(env::var_os("RESUT_FLUX3_STORE_ROOT").unwrap());
    assert!(
        root.is_absolute() && !root.try_exists().unwrap(),
        "use a new absolute store path"
    );
    let request = Acquisition::for_bundle(&FLUX3, false, vec![DType::Bf16]).unwrap();
    let stage = request.stage(&root, true).unwrap();
    assert_eq!(stage.plan.cache_bytes, ORIGINALS);
    assert_eq!(stage.plan.transfer_bytes, 0);
    println!(
        "Before import: {} originals, {} estimated conversion bytes. {}",
        stage.plan.original_bytes_needed, stage.plan.conversion_bytes_needed, stage.plan.license
    );
    stage.publish().unwrap();

    let model = ModelId::new(FLUX3.model.into()).unwrap();
    let revision = GitHash::new(FLUX3.revision.into()).unwrap();
    let catalogs = &[Catalog::pinned(&FLUX3)];
    let execute = |command| {
        store::execute(&root, catalogs, command, None)
            .unwrap()
            .reply
    };
    let Reply::Model {
        manifest: Some(converted),
        ..
    } = execute(Command::ModelConvert {
        model: model.clone(),
        revision: revision.clone(),
    })
    else {
        panic!()
    };
    check_conversion(&root, &converted);

    // Each uncached inspect reopens all files and validates every SHA-256.
    let reopen = |original_bytes, extra_bytes| {
        let Reply::Model {
            model: summary,
            manifest: Some(manifest),
        } = execute(Command::ModelInspect {
            model: model.clone(),
            revision: revision.clone(),
        })
        else {
            panic!()
        };
        assert_eq!(summary.state, ModelState::Available);
        assert_eq!(summary.original_bytes.unwrap().get(), original_bytes);
        assert_eq!(summary.store_bytes.get(), CONVERTED + extra_bytes);
        assert_eq!(manifest, converted);
    };
    reopen(ORIGINALS, ORIGINALS);
    store::execute_with_packer(
        &root,
        catalogs,
        Command::ModelRemove {
            model: model.clone(),
            revision: revision.clone(),
        },
        None,
        None,
        Removal::Originals,
    )
    .unwrap();
    assert!(
        !FLUX3
            .entry_path(&root)
            .join("original")
            .try_exists()
            .unwrap()
    );
    reopen(0, RUNTIME);
    let (_, tokenizer) = runtime_paths(&root, &FLUX3, None).unwrap();
    assert!(tokenizer.ends_with("runtime/text_encoder/tokenizer.json"));
    assert!(tokenizer.with_file_name("config.json").is_file());
}

fn check_conversion(root: &Path, manifest: &ModelManifest) {
    let conversion = manifest.conversion.as_ref().unwrap();
    assert_eq!(conversion.quantization, Quantization::None {});
    assert_eq!(conversion.revision.get(), 3);
    assert_eq!(conversion.files.len(), 5);
    let mut payload = 0;
    let mut total = 0;
    let mut tensors = 0;
    for file in &conversion.files {
        let mut shard = File::open(FLUX3.entry_path(root).join(file.path.as_str())).unwrap();
        let mut prefix = [0; 8];
        shard.read_exact(&mut prefix).unwrap();
        let header = 8 + u64::from_le_bytes(prefix);
        assert_eq!(header % 64, 0);
        let bytes = shard.metadata().unwrap().len();
        assert_eq!(bytes, file.size_bytes.get());
        payload += bytes - header;
        total += bytes;
        tensors += file.tensors.len();
        println!("{}  {}  {bytes}", file.sha256.as_str(), file.path.as_str());
    }
    assert_eq!((tensors, payload, total), (811, PAYLOAD, CONVERTED));
}
