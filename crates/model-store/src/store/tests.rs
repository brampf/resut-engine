use std::{
    collections::BTreeMap,
    fs,
    os::unix::fs::{PermissionsExt, symlink},
    sync::Barrier,
};

use resut_contracts::{
    AbsolutePath, ComponentRole, DType, GitHash, Message, ModelId, Sha256, Tensor,
};
use sha2::{Digest, Sha256 as Hasher};

use super::*;
use crate::catalog::{Asset, FLUX, FLUX3, TEST, TensorSpec, Z_IMAGE};

const SHARD: &str = "transformer/test.safetensors";
const HEADER: &str = r#"{"drop":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},"keep":{"dtype":"BF16","shape":[2],"data_offsets":[2,6]}}"#;
const PAYLOAD: &[u8] = &[1, 2, 0x80, 0x3f, 0xa0, 0xbf];

fn wire(header: &str) -> Vec<u8> {
    wire_payload(header, PAYLOAD)
}

fn wire_payload(header: &str, payload: &[u8]) -> Vec<u8> {
    let mut buffer = (header.len() as u64).to_le_bytes().to_vec();
    buffer.extend_from_slice(header.as_bytes());
    buffer.extend_from_slice(payload);
    buffer
}

fn hash(bytes: &[u8]) -> Sha256 {
    let hex = Hasher::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<Vec<_>>()
        .join("");
    Sha256::new(hex).unwrap()
}

struct Fixture {
    _temp: tempfile::TempDir,
    root: std::path::PathBuf,
    source: std::path::PathBuf,
    catalog: Catalog,
}

impl Fixture {
    fn new() -> Self {
        Self::with_shard(
            &FLUX,
            wire(HEADER),
            DType::Bf16,
            &[("drop", 1, false), ("keep", 2, true)],
        )
    }

    fn with_shard(
        bundle: &'static Bundle,
        bytes: Vec<u8>,
        dtype: DType,
        terms: &[(&str, u64, bool)],
    ) -> Self {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path().canonicalize().unwrap();
        let root = base.join("store namespace");
        let source = base.join("snapshot ; literal");
        fs::create_dir_all(source.join("transformer")).unwrap();
        fs::write(source.join(SHARD), &bytes).unwrap();
        let mut tensors = BTreeMap::new();
        for &(name, width, active) in terms {
            tensors.insert(
                name.into(),
                TensorSpec {
                    tensor: Tensor {
                        name: Message::new(name.into()).unwrap(),
                        shape: vec![Count::new(width).unwrap()],
                        dtype,
                    },
                    active,
                    cast_to_bf16: active && bundle.casts(ComponentRole::Transformer, dtype),
                },
            );
        }
        let sha256 = hash(&bytes);
        let catalog = Catalog {
            bundle,
            assets: vec![Asset {
                path: SHARD.into(),
                role: ComponentRole::Transformer,
                bytes: bytes.len() as u64,
                blob: sha256.as_str().into(),
                sha256,
                xet: None,
                tensors,
            }],
        };
        Self {
            _temp: temp,
            root,
            source,
            catalog,
        }
    }

    fn import(&self) -> Result<IpcResponse> {
        execute(
            &self.root,
            std::slice::from_ref(&self.catalog),
            Command::ModelImport {
                model: ModelId::new(self.catalog.bundle.model.into()).unwrap(),
                revision: GitHash::new(self.catalog.bundle.revision.into()).unwrap(),
                directory: AbsolutePath::new(self.source.to_str().unwrap().into()).unwrap(),
            },
            None,
        )
    }

    fn command(&self, make: impl FnOnce(ModelId, GitHash) -> Command) -> Result<IpcResponse> {
        execute(
            &self.root,
            std::slice::from_ref(&self.catalog),
            make(
                ModelId::new(self.catalog.bundle.model.into()).unwrap(),
                GitHash::new(self.catalog.bundle.revision.into()).unwrap(),
            ),
            None,
        )
    }

    fn entry(&self) -> std::path::PathBuf {
        self.root
            .join("models")
            .join(self.catalog.bundle.pipeline)
            .join(self.catalog.bundle.revision)
    }

    fn list(&self) -> Result<IpcResponse> {
        execute(
            &self.root,
            std::slice::from_ref(&self.catalog),
            Command::ModelList {
                page: resut_contracts::Page {
                    limit: Positive::new(25).unwrap(),
                    cursor: None,
                },
            },
            None,
        )
    }
}

fn assert_integrity(error: Failure, field: &str, detail: &str) {
    assert_eq!(error.code, ErrorCode::IntegrityFailed);
    assert_eq!(error.field.as_deref(), Some(field));
    assert!(error.message.contains(detail), "{}", error.message);
}

#[test]
fn rejects_missing_corrupted_and_mismatched_shards_without_publishing() {
    let fixture = Fixture::new();
    let shard = fixture.source.join(SHARD);
    fs::remove_file(&shard).unwrap();
    assert_integrity(
        fixture.import().unwrap_err(),
        SHARD,
        "required file is missing",
    );
    fs::write(&shard, b"wrong file").unwrap();
    assert_integrity(fixture.import().unwrap_err(), SHARD, "size mismatch");
    fs::write(&shard, wire(&HEADER.replace("[2]", "[3]"))).unwrap();
    assert_integrity(fixture.import().unwrap_err(), SHARD, "shape does not match");
    let mut corrupt = wire(HEADER);
    *corrupt.last_mut().unwrap() ^= 1;
    fs::write(&shard, corrupt).unwrap();
    assert_integrity(fixture.import().unwrap_err(), SHARD, "SHA-256 mismatch");

    assert!(!fixture.entry().exists());
    assert!(!fixture.entry().with_file_name(PENDING_IMPORT).exists());
    fs::write(&shard, wire(HEADER)).unwrap();
    assert!(fixture.import().is_ok());
}

#[test]
fn rejects_duplicate_headers_and_invalid_tensor_ranges() {
    for (header, expected) in [
        (
            HEADER.replace("\"shape\":[2]", "\"dtype\":\"BF16\""),
            "duplicate member",
        ),
        (HEADER.replace("[2,6]", "[1,5]"), "gap or overlap"),
    ] {
        let mut fixture = Fixture::new();
        let bytes = wire(&header);
        fixture.catalog.assets[0].bytes = bytes.len() as u64;
        fixture.catalog.assets[0].sha256 = hash(&bytes);
        fs::write(fixture.source.join(SHARD), bytes).unwrap();
        assert_integrity(fixture.import().unwrap_err(), SHARD, expected);
        assert!(!fixture.entry().exists());
    }
}

#[test]
fn stale_staging_is_invisible_and_retry_preserves_originals() {
    let fixture = Fixture::new();
    fixture.import().unwrap();
    let staging = fixture.entry().join(PENDING_CONVERSION);
    fs::create_dir(&staging).unwrap();
    fs::set_permissions(&staging, fs::Permissions::from_mode(0o700)).unwrap();
    fs::write(staging.join(MANIFEST), b"interrupted").unwrap();

    let Reply::Models { models, .. } = fixture.list().unwrap().reply else {
        panic!("expected models")
    };
    assert_eq!(models[0].state, ModelState::Absent);
    assert_eq!(models[0].store_bytes.get(), wire(HEADER).len() as u64);

    let result = fixture
        .command(|model, revision| Command::ModelConvert { model, revision })
        .unwrap();
    assert!(!staging.exists());
    let Reply::Model {
        model,
        manifest: Some(manifest),
    } = result.reply
    else {
        panic!("expected model")
    };
    assert_eq!(model.state, ModelState::Available);
    let output = fixture.entry().join("converted").join(SHARD);
    let converted = fs::read(&output).unwrap();
    let json_len = u64::from_le_bytes(converted[..8].try_into().unwrap()) as usize;
    assert_eq!(8 + json_len, 128);
    let text = std::str::from_utf8(&converted[8..8 + json_len]).unwrap();
    assert_eq!(
        text.trim_end(),
        r#"{"keep":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}"#
    );
    assert_eq!(&converted[8 + json_len..], &[0x80, 0x3f, 0xa0, 0xbf]);
    assert_eq!(
        manifest.conversion.unwrap().files[0].sha256,
        hash(&converted)
    );
    let original = fixture.entry().join("original").join(SHARD);
    assert_eq!(fs::read(&original).unwrap(), wire(HEADER));
    assert_eq!(
        fs::metadata(&original).unwrap().permissions().mode() & 0o777,
        0o400
    );
    assert_eq!(fs::read(fixture.source.join(SHARD)).unwrap(), wire(HEADER));

    // A same-size payload corruption after publication cannot be listed as available.
    fs::set_permissions(&output, fs::Permissions::from_mode(0o600)).unwrap();
    let mut tampered = converted;
    *tampered.last_mut().unwrap() ^= 1;
    fs::write(&output, tampered).unwrap();
    assert_integrity(
        fixture.list().unwrap_err(),
        "converted/transformer/test.safetensors",
        "SHA-256 mismatch",
    );

    fixture
        .command(|model, revision| Command::ModelRemove { model, revision })
        .unwrap();
    assert!(!fixture.entry().exists());
    assert!(!fixture.entry().with_file_name(PENDING_REMOVE).exists());
    assert_eq!(fs::read(fixture.source.join(SHARD)).unwrap(), wire(HEADER));
}

#[test]
fn transformer_cast_records_source_precision_and_rounds_once() {
    const FP32_HEADER: &str = r#"{"keep":{"dtype":"F32","shape":[8],"data_offsets":[0,32]}}"#;
    let payload: Vec<u8> = [
        0x3f80_8000u32, // Tie, even lower result.
        0x3f81_8000,    // Tie, even upper result.
        0xbf80_8001,    // Round away from zero.
        0x0000_8001,    // Subnormal rounds up.
        0x8000_0000,    // Negative zero.
        0x7f7f_ffff,    // Finite overflow rounds to infinity.
        0xff80_0000,    // Negative infinity.
        0x7f80_0001,    // A NaN whose payload would otherwise disappear.
    ]
    .into_iter()
    .flat_map(u32::to_le_bytes)
    .collect();
    let original = wire_payload(FP32_HEADER, &payload);
    let fixture = Fixture::with_shard(&Z_IMAGE, original.clone(), DType::F32, &[("keep", 8, true)]);
    fixture.import().unwrap();
    let converted = fixture
        .command(|model, revision| Command::ModelConvert { model, revision })
        .unwrap();
    let inspected = fixture
        .command(|model, revision| Command::ModelInspect { model, revision })
        .unwrap();
    assert_eq!(converted, inspected);
    let Reply::Model {
        manifest: Some(manifest),
        ..
    } = inspected.reply
    else {
        panic!("expected model manifest")
    };
    assert_eq!(manifest.files[0].tensors[0].dtype, DType::F32);
    let conversion = manifest.conversion.unwrap();
    assert_eq!(conversion.revision.get(), 2);
    assert_eq!(conversion.files[0].tensors[0].dtype, DType::Bf16);
    assert_eq!(
        fs::read(fixture.entry().join("original").join(SHARD)).unwrap(),
        original
    );

    let file = fs::read(fixture.entry().join("converted").join(SHARD)).unwrap();
    let json_len = u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
    let json: serde_json::Value = serde_json::from_slice(&file[8..8 + json_len]).unwrap();
    assert_eq!(json["__metadata__"]["keep"], "F32->BF16");
    assert_eq!(json["keep"]["data_offsets"], serde_json::json!([0, 16]));
    let expected = [
        0x3f80u16, 0x3f82, 0xbf81, 0x0001, 0x8000, 0x7f80, 0xff80, 0x7fc0,
    ];
    assert_eq!(
        file[8 + json_len..],
        expected
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>(),
    );
    fixture
        .command(|model, revision| Command::ModelRemove { model, revision })
        .unwrap();
    assert!(!fixture.entry().exists());
    assert_eq!(fs::read(fixture.source.join(SHARD)).unwrap(), original);
}

#[test]
fn simultaneous_operations_share_the_same_committed_store() {
    let fixture = Fixture::new();
    let ready = Barrier::new(2);
    std::thread::scope(|scope| {
        let first = scope.spawn(|| {
            ready.wait();
            fixture.import().unwrap()
        });
        let second = scope.spawn(|| {
            ready.wait();
            fixture.import().unwrap()
        });
        assert_eq!(first.join().unwrap(), second.join().unwrap());
    });

    std::thread::scope(|scope| {
        let convert = || {
            ready.wait();
            fixture
                .command(|model, revision| Command::ModelConvert { model, revision })
                .unwrap()
        };
        let first = scope.spawn(convert);
        let second = scope.spawn(convert);
        assert_eq!(first.join().unwrap(), second.join().unwrap());
    });
    let inspected = fixture
        .command(|model, revision| Command::ModelInspect { model, revision })
        .unwrap();
    assert!(
        matches!(inspected.reply, Reply::Model { model, .. } if model.state == ModelState::Available)
    );
}

#[test]
fn original_and_manifest_corruption_prevent_conversion() {
    let fixture = Fixture::new();
    fixture.import().unwrap();
    let shard = fixture.entry().join("original").join(SHARD);
    let manifest = fixture.entry().join(MANIFEST);
    let good = fs::read(&manifest).unwrap();
    fs::set_permissions(&manifest, fs::Permissions::from_mode(0o600)).unwrap();
    for (json, reason) in [
        (b"[]".as_slice(), "expected"),
        (
            br#"{"manifest_revision":1,"manifest_revision":1}"#.as_slice(),
            "duplicate member",
        ),
    ] {
        fs::write(&manifest, json).unwrap();
        let error = fixture
            .command(|model, revision| Command::ModelConvert { model, revision })
            .unwrap_err();
        assert_integrity(error, MANIFEST, reason);
    }
    fs::write(&manifest, br#"{"manifest_revision":2,"future_field":true}"#).unwrap();
    let error = fixture
        .command(|model, revision| Command::ModelConvert { model, revision })
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::IncompatibleVersion);
    assert!(error.message.contains("revision 2"));
    fs::write(&manifest, good).unwrap();
    fs::set_permissions(&shard, fs::Permissions::from_mode(0o600)).unwrap();
    let mut bytes = wire(HEADER);
    *bytes.last_mut().unwrap() ^= 1;
    fs::write(&shard, bytes).unwrap();
    let error = fixture
        .command(|model, revision| Command::ModelConvert { model, revision })
        .unwrap_err();
    assert_integrity(error, SHARD, "SHA-256 mismatch");
    assert!(!fixture.entry().join("converted").exists());
    assert!(!fixture.entry().join(PENDING_CONVERSION).exists());
}

#[test]
fn persisted_manifest_rejects_positional_tensor_objects() {
    let fixture = Fixture::new();
    fixture.import().unwrap();
    let manifest = fixture.entry().join(MANIFEST);
    let mut json: serde_json::Value =
        serde_json::from_slice(&fs::read(&manifest).unwrap()).unwrap();
    let tensor = &mut json["files"][0]["tensors"][0];
    *tensor = serde_json::json!([tensor["name"], tensor["shape"], tensor["dtype"]]);
    fs::set_permissions(&manifest, fs::Permissions::from_mode(0o600)).unwrap();
    fs::write(&manifest, serde_json::to_vec(&json).unwrap()).unwrap();

    let error = fixture
        .command(|model, revision| Command::ModelConvert { model, revision })
        .unwrap_err();
    assert_integrity(error, MANIFEST, "/files/0/tensors/0");
    assert!(!fixture.entry().join("converted").exists());
}

#[test]
fn source_links_are_confined_to_pinned_cache_objects() {
    let mut fixture = Fixture::new();
    let hub = fixture.root.parent().unwrap().join("hub");
    let repo = hub.join(FLUX.cache_repository);
    let snapshot = repo.join("snapshots").join(FLUX.revision);
    let xet = "ab".repeat(32);
    let xet_blob = hub.join("blobs").join("ab").join(&xet);
    fs::create_dir_all(xet_blob.parent().unwrap()).unwrap();
    fs::write(&xet_blob, wire(HEADER)).unwrap();
    let asset = &mut fixture.catalog.assets[0];
    asset.xet = Some(Sha256::new(xet.clone()).unwrap());
    fs::create_dir_all(repo.join("blobs")).unwrap();
    let blob = repo.join("blobs").join(&asset.blob);
    symlink(format!("../../blobs/ab/{xet}"), &blob).unwrap();
    let shard = snapshot.join(SHARD);
    fs::create_dir_all(shard.parent().unwrap()).unwrap();
    symlink(format!("../../../blobs/{}", asset.blob), &shard).unwrap();

    fs::remove_file(fixture.source.join(SHARD)).unwrap();
    symlink(&xet_blob, fixture.source.join(SHARD)).unwrap();
    let error = fixture.import().unwrap_err();
    assert_eq!(error.code, ErrorCode::UnsafePath);

    fixture.source = snapshot;
    fs::remove_file(&blob).unwrap();
    symlink(&xet_blob, &blob).unwrap();
    assert_integrity(fixture.import().unwrap_err(), SHARD, "different Xet object");
    fs::remove_file(&blob).unwrap();
    symlink(format!("../../blobs/ab/{xet}"), &blob).unwrap();
    fixture.import().unwrap();

    fs::remove_file(&shard).unwrap();
    symlink(format!("../../../../blobs/ab/{xet}"), &shard).unwrap();
    fixture.import().unwrap();
}

#[test]
#[cfg(target_os = "macos")]
fn cloned_original_survives_source_write_and_unlink() {
    let fixture = Fixture::new();
    let source = fixture.source.join(SHARD);
    let imported = fixture.import().unwrap();
    let stored = fixture.entry().join("original").join(SHARD);
    let metadata = fs::metadata(&stored).unwrap();
    use std::os::unix::fs::MetadataExt;
    assert_ne!(metadata.ino(), fs::metadata(&source).unwrap().ino());
    assert_eq!(metadata.permissions().mode() & 0o777, 0o400);
    assert_eq!(metadata.nlink(), 1);
    fs::write(&source, vec![0; wire(HEADER).len()]).unwrap();
    fs::remove_file(&source).unwrap();
    assert_eq!(fs::read(&stored).unwrap(), wire(HEADER));
    assert_eq!(
        fixture
            .command(|model, revision| Command::ModelInspect { model, revision })
            .unwrap(),
        imported,
    );

    // Exercise the real clone syscall directly so an unexpected byte-copy
    // fallback cannot make the APFS part of the fixture pass.
    let directory = Directory::absolute(fixture.root.parent().unwrap(), false)
        .unwrap()
        .unwrap();
    directory
        .clone_asset(&File::open(&stored).unwrap(), "clone-probe")
        .unwrap();
}

#[test]
fn cross_volume_fallback_copies_verifies_and_seals() {
    let fixture = Fixture::new();
    let directory = Directory::absolute(fixture.root.parent().unwrap(), false)
        .unwrap()
        .unwrap();
    let mut source = File::open(fixture.source.join(SHARD)).unwrap();
    let asset = &fixture.catalog.assets[0];
    stage_original(
        &directory,
        "copied",
        &mut source,
        asset,
        &fixture.catalog,
        Deadline::start(),
        |_, _, _| Err(rustix::io::Errno::XDEV.into()),
    )
    .unwrap();
    let copied = fixture._temp.path().join("copied");
    assert_eq!(fs::read(&copied).unwrap(), wire(HEADER));
    assert_eq!(
        fs::metadata(&copied).unwrap().permissions().mode() & 0o777,
        0o400
    );

    let mut source = File::open(fixture.source.join(SHARD)).unwrap();
    let failure = publish(
        &directory,
        "pending",
        "committed",
        Deadline::start(),
        |stage| {
            stage_original(
                stage,
                "copied",
                &mut source,
                asset,
                &fixture.catalog,
                Deadline::start(),
                |_, _, _| Err(rustix::io::Errno::NOTSUP.into()),
            )?;
            Err(Failure::io("write next original", rustix::io::Errno::NOSPC))
        },
    )
    .unwrap_err();
    assert_eq!(failure.structured().code, ErrorCode::ResourceRefused);
    assert!(directory.private_child("pending").unwrap().is_none());
    assert!(directory.private_child("committed").unwrap().is_none());

    let mut corrupted = wire(HEADER);
    *corrupted.last_mut().unwrap() ^= 1;
    fs::write(fixture.source.join(SHARD), corrupted).unwrap();
    let mut source = File::open(fixture.source.join(SHARD)).unwrap();
    assert_integrity(
        stage_original(
            &directory,
            "corrupt",
            &mut source,
            asset,
            &fixture.catalog,
            Deadline::start(),
            |_, _, _| Err(rustix::io::Errno::NOTSUP.into()),
        )
        .unwrap_err(),
        SHARD,
        "SHA-256",
    );
}

#[test]
fn offline_verification_rehashes_on_identity_change_and_on_demand() {
    let fixture = Fixture::new();
    fixture.import().unwrap();
    let cache_root = fixture.root.with_file_name("data");
    let cache = Cache {
        root: &cache_root,
        store: &fixture.root,
        rehash: false,
        hub: None,
    };
    let inspect = |cache: &Cache<'_>| {
        execute(
            &fixture.root,
            std::slice::from_ref(&fixture.catalog),
            Command::ModelInspect {
                model: ModelId::new(fixture.catalog.bundle.model.into()).unwrap(),
                revision: resut_contracts::GitHash::new(fixture.catalog.bundle.revision.into())
                    .unwrap(),
            },
            Some(cache),
        )
    };
    let original = inspect(&cache).unwrap();
    let pipeline = fixture.catalog.bundle.pipeline;
    let mut prior = [0; 32];
    cache
        .open(pipeline)
        .unwrap()
        .read_exact(&mut prior)
        .unwrap();
    assert_eq!(inspect(&cache).unwrap(), original);

    let stored = fixture.entry().join("original").join(SHARD);
    let replacement = stored.with_extension("replacement");
    fs::write(&replacement, wire(HEADER)).unwrap();
    fs::set_permissions(&replacement, fs::Permissions::from_mode(0o400)).unwrap();
    fs::rename(&replacement, &stored).unwrap();
    assert_eq!(inspect(&cache).unwrap(), original);
    assert!(!verification::matches(
        &mut cache.open(pipeline).unwrap(),
        &prior
    ));

    fs::set_permissions(&stored, fs::Permissions::from_mode(0o600)).unwrap();
    let mut corrupt = wire(HEADER);
    *corrupt.last_mut().unwrap() ^= 1;
    fs::write(&stored, corrupt).unwrap();
    fs::set_permissions(&stored, fs::Permissions::from_mode(0o400)).unwrap();
    assert_integrity(inspect(&cache).unwrap_err(), SHARD, "SHA-256");

    // Seed a matching receipt to prove that --rehash bypasses even a hit.
    let entry = Directory::absolute(&fixture.entry(), false)
        .unwrap()
        .unwrap();
    let forged =
        verification::fingerprint(&entry, &fixture.catalog, &fixture.catalog.manifest()).unwrap();
    verification::record(&mut cache.open(pipeline).unwrap(), &forged);
    assert!(inspect(&cache).is_ok());
    let full = Cache {
        rehash: true,
        ..cache
    };
    assert_integrity(inspect(&full).unwrap_err(), SHARD, "SHA-256");
    assert_integrity(inspect(&cache).unwrap_err(), SHARD, "SHA-256");
}

#[test]
fn flux3_local_import_preserves_fp32_and_retains_runtime_assets() {
    let payload = 1.234567_f32.to_le_bytes();
    let header = r#"{"keep":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    let mut fixture = Fixture::with_shard(
        &FLUX3,
        wire_payload(header, &payload),
        DType::F32,
        &[("keep", 1, true)],
    );
    let decoder = "vae/test.safetensors";
    fs::create_dir(fixture.source.join("vae")).unwrap();
    fs::rename(fixture.source.join(SHARD), fixture.source.join(decoder)).unwrap();
    fixture.catalog.assets[0].role = ComponentRole::Vae;
    fixture.catalog.assets[0].path = decoder.into();
    let mut inactive = fixture.catalog.assets[0].clone();
    inactive.path = "vae/unused.safetensors".into();
    inactive.tensors.get_mut("keep").unwrap().active = false;
    fs::copy(
        fixture.source.join(decoder),
        fixture.source.join(&inactive.path),
    )
    .unwrap();
    fixture.catalog.assets.push(inactive);
    let tokenizer = b"tokenizer data";
    let config = "text_encoder/config.json";
    fs::create_dir(fixture.source.join("text_encoder")).unwrap();
    for (path, role, data) in [
        (
            FLUX3.tokenizer,
            ComponentRole::Tokenizer,
            tokenizer.as_slice(),
        ),
        (config, ComponentRole::TextEncoder, b"{}"),
    ] {
        fs::write(fixture.source.join(path), data).unwrap();
        fixture.catalog.assets.push(Asset {
            path: path.into(),
            role,
            bytes: data.len() as u64,
            sha256: hash(data),
            blob: hash(data).as_str().into(),
            xet: None,
            tensors: BTreeMap::new(),
        });
    }

    let model = ModelId::new(FLUX3.model.into()).unwrap();
    let revision = GitHash::new(FLUX3.revision.into()).unwrap();
    fixture.import().unwrap();
    let converted = fixture
        .command(|model, revision| Command::ModelConvert { model, revision })
        .unwrap();
    let Reply::Model {
        manifest: Some(manifest),
        ..
    } = converted.reply
    else {
        panic!()
    };
    let conversion = manifest.conversion.unwrap();
    assert_eq!(conversion.files.len(), 1);
    assert_eq!(conversion.files[0].tensors[0].dtype, DType::F32);
    let (dir, original) = runtime_paths(&fixture.root, &FLUX3).unwrap();
    assert!(!dir.join("vae/unused.safetensors").exists());
    assert_eq!(
        original,
        fixture.entry().join("original/text_encoder/tokenizer.json")
    );
    let bytes = fs::read(dir.join(decoder)).unwrap();
    assert_eq!(&bytes[bytes.len() - 4..], &payload);
    assert_eq!(hash(&bytes), conversion.files[0].sha256);
    execute_with_removal(
        &fixture.root,
        std::slice::from_ref(&fixture.catalog),
        Command::ModelRemove { model, revision },
        None,
        Removal::Originals,
    )
    .unwrap();
    let (_, retained) = runtime_paths(&fixture.root, &FLUX3).unwrap();
    assert_eq!(
        retained,
        fixture.entry().join("runtime/text_encoder/tokenizer.json")
    );
    assert_eq!(fs::read(&retained).unwrap(), tokenizer);
    let cache = Cache {
        root: &fixture._temp.path().join("cache"),
        store: &fixture.root,
        rehash: false,
        hub: None,
    };
    let inspect = || {
        execute(
            &fixture.root,
            std::slice::from_ref(&fixture.catalog),
            Command::ModelList {
                page: Page {
                    limit: Positive::new(1).unwrap(),
                    cursor: None,
                },
            },
            Some(&cache),
        )
    };
    inspect().unwrap();
    let retained_config = retained.with_file_name("config.json");
    fs::set_permissions(&retained_config, fs::Permissions::from_mode(0o600)).unwrap();
    fs::write(&retained_config, b"[]").unwrap();
    assert_integrity(inspect().unwrap_err(), config, "SHA-256");
    fs::write(retained_config, b"{}").unwrap();
    inspect().unwrap();
    fs::set_permissions(&retained, fs::Permissions::from_mode(0o600)).unwrap();
    fs::write(retained, b"tokenizer edit").unwrap();
    assert_integrity(inspect().unwrap_err(), FLUX3.tokenizer, "SHA-256");
}

#[test]
fn offline_pages_follow_pipeline_cursors_in_catalog_order() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap().join("absent");
    let catalogs = [&FLUX, &Z_IMAGE, &TEST].map(Catalog::pinned);
    let page = |cursor: Option<&str>, limit| {
        execute(
            &root,
            &catalogs,
            Command::ModelList {
                page: Page {
                    limit: Positive::new(limit).unwrap(),
                    cursor: cursor.map(|text| Identifier::new(text.into()).unwrap()),
                },
            },
            None,
        )
    };
    let mut cursor = None;
    for bundle in [&FLUX, &Z_IMAGE, &TEST] {
        let Reply::Models {
            models,
            next_cursor,
        } = page(cursor.as_ref().map(Identifier::as_str), 1)
            .unwrap()
            .reply
        else {
            panic!()
        };
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].model.as_str(), bundle.model);
        assert_eq!(models[0].state, ModelState::Absent);
        cursor = next_cursor;
    }
    assert!(cursor.is_none());
    for invalid in [TEST.pipeline, "unknown"] {
        assert_eq!(
            page(Some(invalid), 1).unwrap_err().code,
            ErrorCode::InvalidInput
        );
    }
    assert_eq!(page(None, 101).unwrap_err().code, ErrorCode::InvalidInput);
    assert!(!root.exists());
}

impl Fixture {
    fn hub(&self) -> std::path::PathBuf {
        self.root.with_file_name("hub")
    }

    fn snapshot(&self) -> std::path::PathBuf {
        self.hub()
            .join(self.catalog.bundle.cache_repository)
            .join("snapshots")
            .join(self.catalog.bundle.revision)
    }

    fn discover(&self, rehash: bool) -> Result<ModelSummary> {
        let cache = Cache {
            root: &self.root,
            store: &self.root,
            hub: Some(&self.hub()),
            rehash,
        };
        let Reply::Models { mut models, .. } = execute(
            &self.root,
            std::slice::from_ref(&self.catalog),
            Command::ModelList {
                page: Page {
                    cursor: None,
                    limit: Positive::new(1).unwrap(),
                },
            },
            Some(&cache),
        )?
        .reply
        else {
            panic!()
        };
        Ok(models.remove(0))
    }
}

#[test]
fn snapshot_inventory_is_pinned_verified_cancellable_and_never_owned() {
    use std::sync::atomic::{AtomicBool, Ordering};
    static STOP: AtomicBool = AtomicBool::new(false);
    let fixture = Fixture::new();
    let snapshot = fixture.snapshot();
    let other = snapshot.with_file_name("a".repeat(40));
    fs::create_dir_all(other.join("transformer")).unwrap();
    fs::write(other.join(SHARD), wire(HEADER)).unwrap();
    assert_eq!(fixture.discover(false).unwrap().state, ModelState::Absent);
    fs::create_dir_all(snapshot.join("transformer")).unwrap();
    let shard = snapshot.join(SHARD);
    let good = wire(HEADER);
    fs::write(&shard, &good).unwrap();
    let interrupt = |rehash| {
        STOP.store(false, Ordering::Relaxed);
        progress::observe(
            crate::Observer {
                cancelled: &STOP,
                report: |phase, _, _, _| {
                    assert_eq!(phase, Phase::Rehash);
                    STOP.store(true, Ordering::Relaxed);
                },
            },
            || fixture.discover(rehash),
        )
    };
    assert_eq!(interrupt(false).unwrap_err().code, ErrorCode::Cancelled);
    let ready = fixture.discover(false).unwrap();
    assert_eq!(ready.state, ModelState::Available);
    assert_eq!(ready.cache_bytes.unwrap().get(), good.len() as u64);
    assert_eq!(ready.store_bytes.get(), 0);
    assert_eq!(interrupt(false).unwrap(), ready);
    assert_eq!(interrupt(true).unwrap_err().code, ErrorCode::Cancelled);
    assert_eq!(fixture.discover(false).unwrap(), ready);
    let replacement = shard.with_extension("new");
    fs::write(&replacement, &good).unwrap();
    fs::rename(&replacement, &shard).unwrap();
    assert_eq!(interrupt(false).unwrap_err().code, ErrorCode::Cancelled);
    let mut bad = good.clone();
    *bad.last_mut().unwrap() ^= 1;
    for bytes in [&bad[..], &good[1..], &[]] {
        fs::write(&shard, bytes).unwrap();
        assert_eq!(fixture.discover(false).unwrap().state, ModelState::Error);
    }
    fs::remove_file(&shard).unwrap();
    assert_ne!(
        fixture.discover(false).unwrap().state,
        ModelState::Available
    );
    fs::write(&shard, &good).unwrap();
    fixture.import().unwrap();
    fixture
        .command(|model, revision| Command::ModelConvert { model, revision })
        .unwrap();
    let stored = fixture.discover(false).unwrap();
    assert_eq!(stored.cache_bytes.unwrap().get(), 0);
    assert_eq!(
        stored.installed_precisions.unwrap()[0].source,
        Some(resut_contracts::ModelSource::EngineStore)
    );
    let cache = Cache {
        root: &fixture.root,
        store: &fixture.root,
        hub: Some(&fixture.hub()),
        rehash: false,
    };
    for removal in [
        Removal::Precision(DType::Bf16),
        Removal::Originals,
        Removal::All,
        Removal::Partial,
    ] {
        let reply = execute_with_removal(
            &fixture.root,
            std::slice::from_ref(&fixture.catalog),
            Command::ModelRemove {
                model: ready.model.clone(),
                revision: ready.revision.clone(),
            },
            Some(&cache),
            removal,
        )
        .unwrap();
        assert!(
            matches!(reply.reply,Reply::Model{model,..} if model.cache_bytes==ready.cache_bytes && model.state==ModelState::Available)
        );
        assert_eq!(fs::read(&shard).unwrap(), good);
        assert_eq!(fs::read(other.join(SHARD)).unwrap(), good);
    }
}

#[test]
fn retired_slots_do_not_shadow_bf16_or_own_shared_files() {
    use crate::download::tests::assert_offline_bf16_reuse;
    use resut_contracts::ModelSource;

    let fixture = Fixture::new();
    fixture.import().unwrap();
    let entry = fixture.entry();
    let mut retired = fixture.catalog.manifest();
    retired.conversion = Some(Conversion {
        format: Identifier::new("mlx-affine-q8".into()).unwrap(),
        revision: Positive::new(1).unwrap(),
        files: vec![],
        quantization: Quantization::None {},
    });
    let legacy = entry.join("converted");
    let directory = Directory::absolute(&entry, false).unwrap().unwrap();
    directory.ensure_private_child("converted").unwrap();
    let receipt = serde_json::to_vec(&retired).unwrap();
    fs::write(legacy.join(MANIFEST), &receipt).unwrap();
    fs::set_permissions(legacy.join(MANIFEST), fs::Permissions::from_mode(0o400)).unwrap();
    let numbered = entry.join("converted-q4");
    directory.ensure_private_child("converted-q4").unwrap();
    // Even an incomplete retired payload has a discoverable size and can be removed.
    fs::write(numbered.join("shard"), b"retired").unwrap();

    let model = ModelId::new(FLUX.model.into()).unwrap();
    let revision = GitHash::new(FLUX.revision.into()).unwrap();
    let hub = fixture.hub();
    let cache = Cache {
        root: &fixture.root,
        store: &fixture.root,
        hub: Some(&hub),
        rehash: true,
    };
    let inspect_model = || {
        let reply = execute(
            &fixture.root,
            std::slice::from_ref(&fixture.catalog),
            Command::ModelInspect {
                model: model.clone(),
                revision: revision.clone(),
            },
            Some(&cache),
        )
        .unwrap()
        .reply;
        let Reply::Model {
            model,
            manifest: Some(manifest),
        } = reply
        else {
            panic!()
        };
        (model, manifest)
    };
    let (listed, manifest) = inspect_model();
    assert_eq!(manifest, retired);
    assert_eq!(listed, fixture.discover(true).unwrap());
    assert_eq!(listed.state, ModelState::Error);
    let rows = listed.installed_precisions.unwrap();
    for (row, precision, bytes) in [
        (&rows[0], DType::U8, receipt.len() as u64),
        (&rows[1], DType::U4, 7),
    ] {
        assert_eq!(row.precision, precision);
        assert_eq!(row.store_bytes.get(), bytes);
        assert_eq!(row.state, ModelState::Error);
        assert_eq!(row.source, Some(ModelSource::EngineStore));
        assert_eq!(row.admissible_max_square, None);
    }

    let remove = |removal| {
        execute_with_removal(
            &fixture.root,
            std::slice::from_ref(&fixture.catalog),
            Command::ModelRemove {
                model: model.clone(),
                revision: revision.clone(),
            },
            Some(&cache),
            removal,
        )
        .unwrap()
    };
    remove(Removal::Originals);
    assert!(!entry.join("original").exists());
    assert_eq!(inspect_model().0.state, ModelState::Error);

    let shared = fixture.snapshot().join(SHARD);
    fs::create_dir_all(shared.parent().unwrap()).unwrap();
    let original = wire(HEADER);
    fs::write(&shared, &original).unwrap();
    let (summary, manifest) = inspect_model();
    assert_eq!(summary.state, ModelState::Available);
    assert_eq!(manifest, fixture.catalog.manifest());
    let rows = summary.installed_precisions.unwrap();
    assert_eq!(rows[2].precision, DType::Bf16);
    assert_eq!(rows[2].source, Some(ModelSource::HuggingFaceCache));
    assert_offline_bf16_reuse(&fixture.root, &fixture.catalog, Some(hub.clone()));

    fixture.import().unwrap();
    fixture
        .command(|model, revision| Command::ModelConvert { model, revision })
        .unwrap();
    let (converted, _) = runtime_paths(&fixture.root, &FLUX).unwrap();
    assert_eq!(converted, entry.join("converted-bf16"));
    let dense = fs::read(converted.join(SHARD)).unwrap();
    let (summary, manifest) = inspect_model();
    assert_eq!(summary.cache_bytes.unwrap().get(), 0);
    assert_eq!(manifest.conversion.unwrap().format.as_str(), FORMAT);
    remove(Removal::Originals);
    assert_offline_bf16_reuse(&fixture.root, &fixture.catalog, None);
    remove(Removal::Precision(DType::U8));
    assert!(!legacy.exists());
    assert_eq!(fs::read(numbered.join("shard")).unwrap(), b"retired");
    remove(Removal::Precision(DType::U4));
    assert!(!numbered.exists());
    assert_eq!(fs::read(converted.join(SHARD)).unwrap(), dense);
    assert_eq!(fs::read(shared).unwrap(), original);
    assert_eq!(inspect_model().0.installed_precisions.unwrap().len(), 1);
}

#[test]
fn snapshot_layouts_and_clone_survive_shared_file_changes() {
    use std::os::unix::fs::MetadataExt;
    let aligned = wire(&format!("{HEADER} "));
    let mut f = Fixture::with_shard(
        &FLUX,
        aligned.clone(),
        DType::Bf16,
        &[("drop", 1, false), ("keep", 2, true)],
    );
    f.catalog.assets[0].role = ComponentRole::TextEncoder;
    let xet = "ab".repeat(32);
    f.catalog.assets[0].xet = Some(Sha256::new(xet.clone()).unwrap());
    let name = f.catalog.assets[0].blob.clone();
    let repo = f.hub().join(FLUX.cache_repository);
    let shared = f.hub().join("blobs/ab").join(&xet);
    let blob = repo.join("blobs").join(&name);
    let shard = f.snapshot().join(SHARD);
    for file in [&shared, &blob, &shard] {
        fs::create_dir_all(file.parent().unwrap()).unwrap();
    }
    fs::write(&shared, &aligned).unwrap();
    fs::write(&blob, &aligned).unwrap();
    symlink(format!("../../../blobs/{name}"), &shard).unwrap();
    let ready = || assert_eq!(f.discover(true).unwrap().state, ModelState::Available);
    ready();
    fs::remove_file(&blob).unwrap();
    symlink(format!("../../blobs/ab/{xet}"), &blob).unwrap();
    ready();
    fs::remove_file(&shard).unwrap();
    symlink(format!("../../../../blobs/ab/{xet}"), &shard).unwrap();
    ready();
    fs::remove_file(&shard).unwrap();
    symlink(&shared, &shard).unwrap();
    assert_ne!(f.discover(false).unwrap().state, ModelState::Available);
    fs::remove_file(&shard).unwrap();
    symlink(format!("../../../blobs/{name}"), &shard).unwrap();
    let root = Directory::absolute(&f.root, false).unwrap().unwrap();
    let cache = Cache {
        root: &f.root,
        store: &f.root,
        hub: Some(&f.hub()),
        rehash: false,
    };
    let verify = || crate::hub::Snapshot::verified(&cache, &f.catalog, Deadline::start()).unwrap();
    let before = verify();
    fs::write(&shared, b"").unwrap();
    assert!(before.weights(&root, &f.catalog).is_err());
    fs::write(&shared, &aligned).unwrap();
    let weights = verify().weights(&root, &f.catalog).unwrap();
    let held = weights.shards(ComponentRole::TextEncoder).next().unwrap();
    fs::write(&shared, b"").unwrap();
    fs::remove_file(&shared).unwrap();
    if let Some(file) = held.mapped_file() {
        assert_eq!(file.metadata().unwrap().nlink(), 0);
        let bytes = held
            .read_tensor(0, Vec::new(), Vec::extend_from_slice)
            .unwrap();
        assert_eq!(bytes, &PAYLOAD[2..]);
    } else {
        assert!(held.read_tensor(0, Vec::<u8>::new(), |_, _| {}).is_err());
    }
    assert_ne!(f.discover(false).unwrap().state, ModelState::Available);
}

#[test]
fn every_active_tensor_matches_conversion_across_recipes() {
    let words = [
        0x3f80_8000u32,
        0x3f81_8000,
        0xbf80_8001,
        0x0000_8001,
        0x8000_0000,
        0x7f7f_ffff,
        0xff80_0000,
        0x7f80_0001,
    ];
    let fp32 = wire_payload(
        r#"{"keep":{"dtype":"F32","shape":[8],"data_offsets":[0,32]}}"#,
        &words
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>(),
    );
    for mut f in [
        Fixture::new(),
        Fixture::with_shard(&Z_IMAGE, fp32.clone(), DType::F32, &[("keep", 8, true)]),
        Fixture::with_shard(&FLUX3, fp32.clone(), DType::F32, &[("keep", 8, true)]),
        Fixture::with_shard(
            &FLUX3,
            wire(&format!("{HEADER} ")),
            DType::Bf16,
            &[("drop", 1, false), ("keep", 2, true)],
        ),
    ] {
        if f.catalog.assets[0].tensors["keep"].tensor.dtype == DType::F32
            && f.catalog.bundle.pipeline == FLUX3.pipeline
        {
            f.catalog.assets[0].role = ComponentRole::Vae;
        }
        fs::create_dir_all(f.snapshot().parent().unwrap()).unwrap();
        fs::rename(&f.source, f.snapshot()).unwrap();
        safetensors::compare_to_conversion(&f.catalog, &f.hub(), &f.root);
    }
}

#[test]
fn buffered_shard_rejects_changes_during_and_before_tensor_read() {
    let f = Fixture::new();
    fs::create_dir_all(f.snapshot().parent().unwrap()).unwrap();
    fs::rename(&f.source, f.snapshot()).unwrap();
    let cache = Cache {
        root: &f.root,
        store: &f.root,
        hub: Some(&f.hub()),
        rehash: false,
    };
    let verified = crate::hub::Snapshot::verified(&cache, &f.catalog, Deadline::start()).unwrap();
    let weights = verified.weights_with(&f.catalog, |_| Ok(None)).unwrap();
    let held = weights.shards(ComponentRole::Transformer).next().unwrap();
    assert!(held.mapped_file().is_none());
    let mut dst = vec![std::mem::MaybeUninit::uninit(); held.tensors()[0].len as usize];
    held.read_tensor_into(0, &mut dst).unwrap();
    let path = f.snapshot().join(SHARD);
    let mut changed = fs::read(&path).unwrap();
    *changed.last_mut().unwrap() ^= 1;
    assert!(
        held.read_tensor(0, Vec::<u8>::new(), |_, _| fs::write(&path, &changed)
            .unwrap())
            .is_err()
    );
    let changed = held.read_tensor_into(0, &mut dst).unwrap_err();
    assert_eq!(changed.structured().code, ErrorCode::IntegrityFailed);
    assert!(changed.to_string().contains("shared file changed"));

    let file = fs::OpenOptions::new().write(true).open(path).unwrap();
    // Leave one byte of this tensor readable so the first positional read is short.
    file.set_len(held.tensors()[0].start + 1).unwrap();
    let short = held.read_tensor_into(0, &mut dst).unwrap_err();
    assert_eq!(short.structured().code, ErrorCode::IntegrityFailed);
    assert!(short.to_string().contains("unexpected end of file"));
    file.set_len(0).unwrap();
    assert!(
        held.read_tensor(0, Vec::<u8>::new(), |_, _| panic!("truncated tensor"))
            .is_err()
    );
}

fn with_verified_cache(test: impl FnOnce(Fixture, crate::hub::Snapshot)) {
    let f = Fixture::new();
    fs::create_dir_all(f.snapshot().parent().unwrap()).unwrap();
    fs::rename(&f.source, f.snapshot()).unwrap();
    let cache = Cache {
        root: &f.root,
        store: &f.root,
        hub: Some(&f.hub()),
        rehash: false,
    };
    let verified = crate::hub::Snapshot::verified(&cache, &f.catalog, Deadline::start()).unwrap();
    test(f, verified);
}

fn update_ctime(path: &Path, edit: bool) {
    use std::{fs::FileTimes, os::unix::fs::FileExt};
    let file = fs::OpenOptions::new().write(true).open(path).unwrap();
    let before = verification::identity(&file.metadata().unwrap());
    let mtime = file.metadata().unwrap().modified().unwrap();
    if edit {
        file.write_all_at(&[0xff], file.metadata().unwrap().len() - 1)
            .unwrap();
    }
    file.set_times(FileTimes::new().set_modified(mtime))
        .unwrap();
    let after = verification::identity(&file.metadata().unwrap());
    assert_eq!(before[..40], after[..40]);
    assert_eq!(before[56..], after[56..]);
    assert_ne!(before, after);
}

#[test]
fn cache_load_rechecks_ctime_only_changes_on_the_used_descriptor() {
    use std::{
        cell::Cell,
        io::{Seek, Write},
    };
    for (edit_source, edit_clone) in [(false, false), (true, false), (false, true)] {
        with_verified_cache(|f, verified| {
            let path = f.snapshot().join(SHARD);
            let calls = Cell::new(0);
            let result = verified.weights_with(&f.catalog, |_| {
                let mut bytes = fs::read(&path).unwrap();
                if calls.get() == 0 {
                    // Inject the change after taking the first isolated snapshot.
                    update_ctime(&path, edit_source);
                } else if edit_clone {
                    *bytes.last_mut().unwrap() ^= 1;
                }
                calls.set(calls.get() + 1);
                let mut clone = tempfile::tempfile().unwrap();
                clone.write_all(&bytes).unwrap();
                clone.rewind().unwrap();
                Ok(Some(clone))
            });
            assert_eq!(calls.get(), 2);
            if edit_source || edit_clone {
                let error = result.err().unwrap();
                assert_eq!(error.code, ErrorCode::IntegrityFailed);
                assert!(error.message.contains("shared file changed"));
            } else {
                let weights = result.unwrap();
                let shard = weights.shards(ComponentRole::Transformer).next().unwrap();
                let bytes = shard
                    .read_tensor(0, Vec::new(), Vec::extend_from_slice)
                    .unwrap();
                assert_eq!(bytes, &PAYLOAD[2..]);
            }
        });
    }
}

#[test]
fn shared_load_and_tensor_reads_recover_from_ctime_only_changes() {
    with_verified_cache(|f, verified| {
        let path = f.snapshot().join(SHARD);
        update_ctime(&path, false);
        let weights = verified.weights_with(&f.catalog, |_| Ok(None)).unwrap();
        let shard = weights.shards(ComponentRole::Transformer).next().unwrap();
        let mut reads = 0;
        let bytes = shard
            .read_tensor(0, Vec::new(), |values, bytes| {
                if reads == 0 {
                    update_ctime(&path, false);
                }
                reads += 1;
                values.extend_from_slice(bytes);
            })
            .unwrap();
        assert_eq!(bytes, &PAYLOAD[2..]);
        assert_eq!(reads, 2);

        // A later read uses the refreshed identity and avoids another hash.
        use crate::progress::{Observer, observe};
        static CANCELLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let mut dst = [std::mem::MaybeUninit::uninit(); 4];
        observe(
            Observer {
                cancelled: &CANCELLED,
                report: |_, _, _, _| panic!("unchanged shard was hashed"),
            },
            || shard.read_tensor_into(0, &mut dst),
        )
        .unwrap();

        update_ctime(&path, false);
        shard.read_tensor_into(0, &mut dst).unwrap();
        update_ctime(&path, true);
        assert_eq!(
            shard.read_tensor_into(0, &mut dst).unwrap_err().code,
            ErrorCode::IntegrityFailed
        );
    });
}

#[test]
fn direct_conversion_read_rejects_in_place_identity_change() {
    let f = Fixture::new();
    let converted = tempfile::NamedTempFile::new().unwrap();
    let asset = &f.catalog.assets[0];
    let mut original = File::open(f.source.join(SHARD)).unwrap();
    safetensors::convert(&mut original, converted.as_file(), asset, Deadline::start()).unwrap();

    let read = File::open(converted.path()).unwrap();
    let held = safetensors::WeightShard::converted_buffered(read, asset).unwrap();
    let mut dst = vec![std::mem::MaybeUninit::uninit(); held.tensors()[0].len as usize];
    held.read_tensor_into(0, &mut dst).unwrap();

    fs::set_permissions(converted.path(), fs::Permissions::from_mode(0o400)).unwrap();
    let error = held.read_tensor_into(0, &mut dst).unwrap_err();
    assert_eq!(error.structured().code, ErrorCode::IntegrityFailed);
    assert!(error.to_string().contains("conversion changed"));
}

#[test]
fn flux3_buffered_decoder_survives_chmod_and_deletion_after_isolation() {
    let payload = [0x01, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x00, 0x80];
    let bytes = wire_payload(
        r#"{"keep":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#,
        &payload,
    );
    let mut f = Fixture::with_shard(&FLUX3, bytes, DType::F32, &[("keep", 2, true)]);
    f.catalog.assets[0].role = ComponentRole::Vae;
    fs::create_dir_all(f.snapshot().parent().unwrap()).unwrap();
    fs::rename(&f.source, f.snapshot()).unwrap();
    let cache = Cache {
        root: &f.root,
        store: &f.root,
        hub: Some(&f.hub()),
        rehash: false,
    };
    let root = Directory::absolute(&f.root, true).unwrap().unwrap();
    let path = f.snapshot().join(SHARD);
    let can_clone = root
        .anonymous_clone(&File::open(&path).unwrap())
        .unwrap()
        .is_some();
    #[cfg(target_os = "macos")]
    assert!(can_clone, "exercise the APFS path on the reference volume");
    let verify = || crate::hub::Snapshot::verified(&cache, &f.catalog, Deadline::start()).unwrap();
    let weights = verify().weights(&root, &f.catalog).unwrap();
    let fallback = verify().weights_with(&f.catalog, |_| Ok(None)).unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o400)).unwrap();
    fs::remove_file(&path).unwrap();
    for (source, isolated) in [(&weights, can_clone), (&fallback, false)] {
        let decoder = source.shards(ComponentRole::Vae).next().unwrap();
        assert!(decoder.mapped_file().is_none());
        let result = decoder.read_tensor(0, Vec::new(), Vec::extend_from_slice);
        if isolated {
            assert_eq!(result.unwrap(), payload);
        } else {
            assert_eq!(result.unwrap_err().code, ErrorCode::IntegrityFailed);
        }
    }
}

#[test]
fn cache_io_failure_is_local_to_one_inventory_row() {
    // Opening a socket as a regular file fails with an OS error outside
    // integrity, path and permission failures, even under a privileged test.
    let f = Fixture::new();
    let hub = f.hub();
    let bad = hub
        .join(Z_IMAGE.cache_repository)
        .join("snapshots")
        .join(Z_IMAGE.revision);
    fs::create_dir_all(bad.join("transformer")).unwrap();
    let socket = f.root.with_file_name("io");
    let _listener = std::os::unix::net::UnixListener::bind(&socket).unwrap();
    fs::rename(socket, bad.join(SHARD)).unwrap();
    fs::create_dir_all(f.snapshot().parent().unwrap()).unwrap();
    fs::rename(&f.source, f.snapshot()).unwrap();
    let cache = Cache {
        root: &f.root,
        store: &f.root,
        hub: Some(&hub),
        rehash: false,
    };
    let catalogs = [
        Catalog {
            bundle: &Z_IMAGE,
            assets: f.catalog.assets.clone(),
        },
        f.catalog,
    ];
    let inspect = Command::ModelInspect {
        model: ModelId::new(Z_IMAGE.model.into()).unwrap(),
        revision: GitHash::new(Z_IMAGE.revision.into()).unwrap(),
    };
    let err = execute(&f.root, &catalogs, inspect, Some(&cache)).unwrap_err();
    assert_eq!(err.code, ErrorCode::ExecutionFailed);
    assert_eq!(err.field.as_deref(), Some(SHARD));
    let list = Command::ModelList {
        page: Page {
            cursor: None,
            limit: Positive::new(2).unwrap(),
        },
    };
    let Reply::Models { models, .. } = execute(&f.root, &catalogs, list, Some(&cache))
        .unwrap()
        .reply
    else {
        panic!()
    };
    assert_eq!(models[0].state, ModelState::Error);
    assert_eq!(models[1].state, ModelState::Available);
}

#[test]
fn stray_incomplete_files_do_not_count_toward_snapshot_or_staging() {
    let f = Fixture::new();
    let repo = f.hub().join(FLUX.cache_repository);
    let blobs = repo.join("blobs");
    let name = &f.catalog.assets[0].blob;
    fs::create_dir_all(&blobs).unwrap();
    fs::create_dir_all(f.snapshot().join("transformer")).unwrap();
    fs::rename(f.source.join(SHARD), blobs.join(name)).unwrap();
    symlink(format!("../../../blobs/{name}"), f.snapshot().join(SHARD)).unwrap();
    let expected = f.discover(false).unwrap();
    assert_eq!(expected.state, ModelState::Available);
    assert_eq!(expected.partial_bytes.unwrap().get(), 0);
    for token in ["other", "resutenginev1"] {
        let path = blobs.join(format!("{name}.{token}.incomplete"));
        fs::write(&path, b"incomplete").unwrap();
        assert_eq!(f.discover(false).unwrap(), expected);
        assert_eq!(f.discover(true).unwrap(), expected);
        assert_eq!(fs::read(path).unwrap(), b"incomplete");
    }
    assert!(!repo.join("refs").exists());
}

#[test]
fn qwen_snapshot_readiness_ignores_the_unlisted_qr_image() {
    let f = Fixture::with_shard(
        &crate::QWEN_IMAGE,
        wire(HEADER),
        DType::Bf16,
        &[("drop", 1, false), ("keep", 2, true)],
    );
    let snapshot = f.snapshot();
    fs::create_dir_all(snapshot.parent().unwrap()).unwrap();
    fs::rename(&f.source, &snapshot).unwrap();
    let ready = f.discover(true).unwrap();
    assert_eq!(ready.state, ModelState::Available);
    assert_eq!(
        ready.installed_precisions.as_ref().unwrap()[0].source,
        Some(resut_contracts::ModelSource::HuggingFaceCache)
    );
    fs::create_dir(snapshot.join("assets")).unwrap();
    fs::write(snapshot.join("assets/qr.png"), b"unlisted").unwrap();
    assert_eq!(f.discover(true).unwrap(), ready);
    fs::remove_file(snapshot.join(SHARD)).unwrap();
    assert_ne!(f.discover(true).unwrap().state, ModelState::Available);
}

#[test]
fn qwen_snapshot_and_explicit_import_keep_the_same_runtime_inputs() {
    use crate::{QWEN_IMAGE, hub::Snapshot};

    let mut f = Fixture::with_shard(
        &QWEN_IMAGE,
        wire(&format!("{HEADER} ")),
        DType::Bf16,
        &[("drop", 1, false), ("keep", 2, true)],
    );
    let decoder = wire_payload(
        r#"{"keep":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        &1.234567_f32.to_le_bytes(),
    );
    let config = "vae/config.json";
    let attributes = ".gitattributes";
    for (path, role, data) in [
        (
            attributes,
            ComponentRole::PipelineConfig,
            b"metadata".as_slice(),
        ),
        (QWEN_IMAGE.tokenizer, ComponentRole::Tokenizer, b"tokens"),
        (config, ComponentRole::Vae, b"{}"),
        (
            "vae/test.safetensors",
            ComponentRole::Vae,
            decoder.as_slice(),
        ),
    ] {
        let file = f.source.join(path);
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::write(file, data).unwrap();
        let mut tensors = BTreeMap::new();
        if path.ends_with(".safetensors") {
            let mut spec = f.catalog.assets[0].tensors["keep"].clone();
            spec.tensor.dtype = DType::F32;
            spec.tensor.shape = vec![Count::new(1).unwrap()];
            tensors.insert("keep".into(), spec);
        }
        f.catalog.assets.push(Asset {
            path: path.into(),
            role,
            bytes: data.len() as u64,
            blob: hash(data).as_str().into(),
            sha256: hash(data),
            xet: None,
            tensors,
        });
    }

    // Exercise both a flat import and the same files at the exact cache pin.
    f.import().unwrap();
    assert_eq!(
        fs::read(f.entry().join("original/gitattributes")).unwrap(),
        b"metadata"
    );
    fs::create_dir_all(f.snapshot().parent().unwrap()).unwrap();
    fs::rename(&f.source, f.snapshot()).unwrap();
    f.source = f.snapshot();
    let cache = Cache {
        root: &f.root,
        store: &f.root,
        hub: Some(&f.hub()),
        rehash: true,
    };
    let verify = || Snapshot::verified(&cache, &f.catalog, Deadline::start()).unwrap();
    let snapshot = verify();
    fs::write(f.source.join(config), b"[]").unwrap();
    assert!(snapshot.weights_with(&f.catalog, |_| Ok(None)).is_err());
    fs::write(f.source.join(config), b"{}").unwrap();
    let weights = verify().weights_with(&f.catalog, |_| Ok(None)).unwrap();
    assert_eq!(weights.tokenizer, b"tokens");
    assert_eq!(weights.configs[config], b"{}");
    safetensors::compare_to_conversion(&f.catalog, &f.hub(), &f.root);
    fs::remove_file(f.source.join(attributes)).unwrap();
    assert!(Snapshot::verified(&cache, &f.catalog, Deadline::start()).is_err());
    let error = f.import().unwrap_err();
    assert_eq!(error.field.as_deref(), Some(attributes));
    assert!(error.message.contains(&QWEN_IMAGE.import_help()));
    fs::write(f.source.join(attributes), b"metadata").unwrap();
    f.import().unwrap();
    f.command(|model, revision| Command::ModelConvert { model, revision })
        .unwrap();
    execute_with_removal(
        &f.root,
        std::slice::from_ref(&f.catalog),
        Command::ModelRemove {
            model: ModelId::new(QWEN_IMAGE.model.into()).unwrap(),
            revision: GitHash::new(QWEN_IMAGE.revision.into()).unwrap(),
        },
        None,
        Removal::Originals,
    )
    .unwrap();
    let (_, tokenizer) = runtime_paths(&f.root, &QWEN_IMAGE).unwrap();
    assert_eq!(fs::read(tokenizer).unwrap(), b"tokens");
    assert_eq!(
        fs::read(f.entry().join("runtime").join(config)).unwrap(),
        b"{}"
    );
    f.list().unwrap();
}

#[test]
fn qwen_pins_share_a_hub_without_accepting_each_others_shards() {
    use crate::{QWEN_IMAGE, QWEN_IMAGE_TURBO, hub::Snapshot};

    let base_bytes = wire(HEADER);
    let mut turbo_bytes = base_bytes.clone();
    *turbo_bytes.last_mut().unwrap() ^= 1;
    let base = Fixture::with_shard(
        &QWEN_IMAGE,
        base_bytes.clone(),
        DType::Bf16,
        &[("drop", 1, false), ("keep", 2, true)],
    );
    let mut turbo = Fixture::with_shard(
        &QWEN_IMAGE_TURBO,
        turbo_bytes.clone(),
        DType::Bf16,
        &[("drop", 1, false), ("keep", 2, true)],
    );
    let text_path = "text_encoder/model.safetensors";
    fs::create_dir(turbo.source.join("text_encoder")).unwrap();
    fs::write(turbo.source.join(text_path), &turbo_bytes).unwrap();
    let mut text = turbo.catalog.assets[0].clone();
    text.path = text_path.into();
    text.role = ComponentRole::TextEncoder;
    turbo.catalog.assets.push(text);
    let hub = base.hub();
    let snapshot = |fixture: &Fixture| {
        hub.join(fixture.catalog.bundle.cache_repository)
            .join("snapshots")
            .join(fixture.catalog.bundle.revision)
    };
    for f in [&base, &turbo] {
        let target = snapshot(f);
        fs::create_dir_all(target.parent().unwrap()).unwrap();
        fs::rename(&f.source, target).unwrap();
    }
    let cache = Cache {
        root: &base.root,
        store: &base.root,
        hub: Some(&hub),
        rehash: false,
    };
    let verify = |f: &Fixture| Snapshot::verified(&cache, &f.catalog, Deadline::start());
    for (f, payload) in [(&base, &base_bytes), (&turbo, &turbo_bytes)] {
        let cached = verify(f)
            .unwrap()
            .weights_with(&f.catalog, |_| Ok(None))
            .unwrap();
        assert_eq!(cached.model(), f.catalog.bundle.model);
        let text_shards: Vec<_> = cached.shards(ComponentRole::TextEncoder).collect();
        if f.catalog.bundle.model == QWEN_IMAGE_TURBO.model {
            assert_eq!(text_shards.len(), 1);
            let actual = text_shards[0]
                .read_tensor(0, Vec::new(), Vec::extend_from_slice)
                .unwrap();
            assert_eq!(actual, payload[payload.len() - 4..]);
        } else {
            assert!(text_shards.is_empty());
        }
        let mut shards = cached.shards(ComponentRole::Transformer);
        let actual = shards
            .next()
            .unwrap()
            .read_tensor(0, Vec::new(), Vec::extend_from_slice)
            .unwrap();
        assert!(shards.next().is_none());
        assert_eq!(actual, payload[payload.len() - 4..]);
    }
    let target = snapshot(&turbo).join(SHARD);
    fs::remove_file(&target).unwrap();
    assert!(verify(&turbo).is_err());
    fs::write(&target, base_bytes).unwrap();
    assert!(matches!(
        verify(&turbo),
        Err(Failure {
            code: ErrorCode::IntegrityFailed,
            ..
        })
    ));
    assert!(verify(&base).is_ok());
    fs::write(&target, turbo_bytes).unwrap();
    assert!(verify(&turbo).is_ok());
}
