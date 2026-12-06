use std::{
    io::{Read, Write},
    path::Path,
};

use resut_contracts::{
    Command, Conversion, Count, ErrorCode, Identifier, IpcResponse, ModelManifest, ModelState,
    ModelSummary, Positive, Quantization, Reply, Revision1,
    json::{decode_object, decode_object_value},
};

use crate::{
    Failure, MODEL, REVISION, Result,
    catalog::{Catalog, FORMAT},
    files::{Deadline, Directory, Source, asset_error},
    safetensors,
};

pub(crate) const PIPELINE_DIR: &str = "flux2-klein-4b";
const MANIFEST: &str = "manifest.json";
const PENDING_IMPORT: &str = "pending-import";
const PENDING_CONVERSION: &str = "pending-conversion";
const PENDING_REMOVE: &str = "pending-remove";

pub(crate) fn execute(root: &Path, catalog: &Catalog, command: Command) -> Result<IpcResponse> {
    let (create, mutate) = match &command {
        Command::ModelList { page } => {
            if page.limit.get() > 100 || page.cursor.is_some() {
                return Err(Failure::new(
                    ErrorCode::InvalidInput,
                    "model list requires a limit from 1 to 100 and a cursor issued by this store",
                ));
            }
            (false, false)
        }
        Command::ModelInspect { model, revision }
        | Command::ModelImport {
            model, revision, ..
        }
        | Command::ModelConvert { model, revision }
        | Command::ModelRemove { model, revision } => {
            if model.as_str() != MODEL || revision.as_str() != REVISION {
                return Err(Failure::new(
                    ErrorCode::UnsupportedCapability,
                    format!("this build supports {MODEL} at revision {REVISION} only"),
                ));
            }
            (
                matches!(command, Command::ModelImport { .. }),
                !matches!(command, Command::ModelInspect { .. }),
            )
        }
        _ => {
            return Err(Failure::new(
                ErrorCode::UnsupportedCapability,
                "expected a local G5a model command",
            ));
        }
    };

    let deadline = Deadline::start();
    let mut store_lock = None;
    let mut pipeline = None;
    if let Some(root) = Directory::absolute(root, create)? {
        root.require_private()?;
        store_lock = Some(root.lock(deadline, mutate)?);
        if create {
            pipeline = Some(
                root.ensure_private_child("models")?
                    .ensure_private_child(PIPELINE_DIR)?,
            );
        } else if let Some(models) = root.private_child("models")? {
            pipeline = models.private_child(PIPELINE_DIR)?;
        }
    }

    let mut entry = None;
    if let Some(pipeline) = &pipeline {
        if mutate {
            pipeline.discard(PENDING_IMPORT)?;
            pipeline.discard(PENDING_REMOVE)?;
        }
        entry = pipeline.private_child(REVISION)?;
        if let Some(entry) = &entry
            && mutate
        {
            entry.discard(PENDING_CONVERSION)?;
        }
    }

    let expected = catalog.manifest();
    let reply = match command {
        Command::ModelList { .. } | Command::ModelInspect { .. } => {
            let (summary, manifest) = if let Some(entry) = &entry {
                let manifest = read_verified(entry, catalog, &expected, deadline, true)?;
                (summary(&manifest, true), manifest)
            } else {
                (summary(&expected, false), expected)
            };
            if matches!(command, Command::ModelList { .. }) {
                Reply::Models {
                    models: vec![summary],
                    next_cursor: None,
                }
            } else {
                model_reply(summary, Some(manifest))
            }
        }
        Command::ModelImport { directory, .. } => {
            let source = Source::open(Path::new(directory.as_str()))?;
            let manifest = if let Some(entry) = &entry {
                for asset in &catalog.assets {
                    let mut input = source.read(asset)?;
                    safetensors::verify(
                        &mut input,
                        &asset.path,
                        asset.bytes,
                        &asset.sha256,
                        None,
                        deadline,
                    )?;
                }
                read_verified(entry, catalog, &expected, deadline, true)?
            } else {
                import(
                    pipeline.as_ref().expect("import initializes the store"),
                    &source,
                    catalog,
                    &expected,
                    deadline,
                )?;
                expected
            };
            model_reply(summary(&manifest, true), Some(manifest))
        }
        Command::ModelConvert { .. } => {
            let entry = entry.ok_or_else(|| Failure::new(ErrorCode::NotFound, "original bundle is missing; use resut model import with the pinned local snapshot"))?;
            let manifest = if entry.private_child("converted")?.is_some() {
                read_verified(&entry, catalog, &expected, deadline, true)?
            } else {
                convert(&entry, catalog, expected, deadline)?
            };
            model_reply(summary(&manifest, true), Some(manifest))
        }
        Command::ModelRemove { .. } => {
            if let Some(pipeline) = &pipeline
                && entry.is_some()
            {
                deadline.check()?;
                pipeline.rename(REVISION, PENDING_REMOVE)?;
                pipeline.discard(PENDING_REMOVE)?;
            }
            model_reply(summary(&expected, false), None)
        }
        _ => unreachable!("command admission validates the model operation"),
    };
    drop(store_lock);
    Ok(IpcResponse {
        ipc_revision: Revision1::V1,
        reply,
    })
}

fn model_reply(model: ModelSummary, manifest: Option<ModelManifest>) -> Reply {
    Reply::Model { model, manifest }
}

fn summary(manifest: &ModelManifest, imported: bool) -> ModelSummary {
    let mut bytes = 0;
    if imported {
        bytes += manifest
            .files
            .iter()
            .map(|file| file.size_bytes.get())
            .sum::<u64>();
        if let Some(conversion) = &manifest.conversion {
            bytes += conversion
                .files
                .iter()
                .map(|file| file.size_bytes.get())
                .sum::<u64>();
        }
    }
    ModelSummary {
        model: manifest.model.clone(),
        revision: manifest.revision.clone(),
        state: if manifest.conversion.is_some() {
            ModelState::Available
        } else {
            ModelState::Absent
        },
        store_bytes: Count::new(bytes).expect("catalog and converted bytes fit the contract"),
        referenced: false,
    }
}

fn import(
    pipeline: &Directory,
    source: &Source,
    catalog: &Catalog,
    expected: &ModelManifest,
    deadline: Deadline,
) -> Result<()> {
    // Preflight all descriptors and lengths before copying any weights.
    let mut inputs = Vec::with_capacity(catalog.assets.len());
    for asset in &catalog.assets {
        let input = source.read(asset)?;
        safetensors::require_size(&input, &asset.path, asset.bytes)?;
        inputs.push(input);
    }

    publish(pipeline, PENDING_IMPORT, REVISION, deadline, |stage| {
        let original = stage.ensure_private_child("original")?;
        for (asset, mut input) in catalog.assets.iter().zip(inputs) {
            let (parent, output) = original.create_asset(&asset.path)?;
            safetensors::import(&mut input, &output, asset, catalog, deadline)?;
            parent.seal(&output, &asset.path)?;
        }
        write_manifest(stage, expected)
    })
}

fn convert(
    entry: &Directory,
    catalog: &Catalog,
    mut manifest: ModelManifest,
    deadline: Deadline,
) -> Result<ModelManifest> {
    validate_original_manifest(entry, &manifest)?;
    let original = original_dir(entry)?;

    publish(entry, PENDING_CONVERSION, "converted", deadline, |stage| {
        let mut files = Vec::new();
        for asset in &catalog.assets {
            let mut input = original.read(&asset.path)?;
            if asset.has_active_tensors() {
                let (parent, output) = stage.create_asset(&asset.path)?;
                let (size, hash) = safetensors::convert(&mut input, &output, asset, deadline)?;
                parent.seal(&output, &asset.path)?;
                files.push(asset.converted_file(size, hash));
            } else {
                safetensors::verify(
                    &mut input,
                    &asset.path,
                    asset.bytes,
                    &asset.sha256,
                    None,
                    deadline,
                )?;
            }
        }
        manifest.conversion = Some(conversion(files));
        write_manifest(stage, &manifest)
    })?;
    Ok(manifest)
}

fn conversion(files: Vec<resut_contracts::ModelFile>) -> Conversion {
    Conversion {
        format: Identifier::new(FORMAT.into()).unwrap(),
        revision: Positive::new(1).unwrap(),
        files,
        quantization: Quantization::None {},
    }
}

fn publish(
    parent: &Directory,
    temporary: &str,
    final_name: &str,
    deadline: Deadline,
    fill: impl FnOnce(&Directory) -> Result<()>,
) -> Result<()> {
    let stage = parent.ensure_private_child(temporary)?;
    let result = fill(&stage).and_then(|()| {
        stage.sync()?;
        deadline.check()?;
        parent.rename(temporary, final_name)
    });
    if result.is_err() {
        // If cleanup is itself interrupted, the next mutation reclaims the stage.
        let _ = parent.discard(temporary);
    }
    result
}

fn read_verified(
    entry: &Directory,
    catalog: &Catalog,
    expected: &ModelManifest,
    deadline: Deadline,
    verify_bytes: bool,
) -> Result<ModelManifest> {
    validate_original_manifest(entry, expected)?;
    let original = original_dir(entry)?;
    for asset in catalog.assets.iter().filter(|_| verify_bytes) {
        let mut input = original.read(&asset.path)?;
        safetensors::verify(
            &mut input,
            &asset.path,
            asset.bytes,
            &asset.sha256,
            None,
            deadline,
        )?;
    }

    if entry.private_child("converted")?.is_none() {
        return Ok(expected.clone());
    }
    let manifest = read_manifest(entry, "converted/manifest.json")?;
    let saved = manifest
        .conversion
        .as_ref()
        .ok_or_else(|| Failure::integrity("converted/manifest.json", "missing conversion"))?;
    let assets: Vec<_> = catalog
        .assets
        .iter()
        .filter(|asset| asset.has_active_tensors())
        .collect();
    if assets.len() != saved.files.len() {
        return Err(Failure::integrity(
            "converted/manifest.json",
            "incorrect number of converted shards",
        ));
    }
    let mut expected_files = Vec::with_capacity(assets.len());
    for (asset, file) in assets.into_iter().zip(&saved.files) {
        let size = file.size_bytes.get();
        if size == 0 || size > asset.bytes + 1024 * 1024 {
            return Err(Failure::integrity(
                "converted/manifest.json",
                format!("unexpected size for {}", asset.path),
            ));
        }
        let expected_file = asset.converted_file(size, file.sha256.clone());
        if file != &expected_file {
            return Err(Failure::integrity(
                "converted/manifest.json",
                format!("incorrect metadata for {}", asset.path),
            ));
        }
        let mut input = entry.read(expected_file.path.as_str())?;
        if verify_bytes {
            safetensors::verify(
                &mut input,
                expected_file.path.as_str(),
                size,
                &file.sha256,
                Some(asset),
                deadline,
            )?;
        } else {
            safetensors::require_size(&input, expected_file.path.as_str(), size)?;
        }
        expected_files.push(expected_file);
    }
    let mut full_expected = expected.clone();
    full_expected.conversion = Some(conversion(expected_files));
    if manifest != full_expected {
        return Err(Failure::integrity(
            "converted/manifest.json",
            "conversion format, source revision or settings mismatch",
        ));
    }
    Ok(manifest)
}

fn original_dir(entry: &Directory) -> Result<Directory> {
    entry
        .private_child("original")?
        .ok_or_else(|| Failure::integrity("original", "committed originals directory is missing"))
}

fn validate_original_manifest(entry: &Directory, expected: &ModelManifest) -> Result<()> {
    if read_manifest(entry, MANIFEST)? != *expected {
        return Err(Failure::integrity(
            MANIFEST,
            "original manifest does not match the pinned asset catalog",
        ));
    }
    Ok(())
}

fn read_manifest(directory: &Directory, path: &str) -> Result<ModelManifest> {
    const MAX_BYTES: u64 = resut_contracts::framing::RESPONSE_BYTES as u64;
    let mut bytes = Vec::new();
    directory
        .read(path)?
        .take(MAX_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| asset_error(path, error))?;
    if bytes.len() as u64 > MAX_BYTES {
        return Err(Failure::integrity(path, "manifest exceeds the 1 MiB limit"));
    }
    let value: serde_json::Value =
        decode_object(&bytes).map_err(|error| Failure::integrity(path, error))?;
    if let Some(revision) = value
        .get("manifest_revision")
        .and_then(serde_json::Value::as_u64)
        && revision > Revision1::V1.get()
    {
        return Err(Failure::new(
            ErrorCode::IncompatibleVersion,
            format!("{path}: unsupported model manifest revision {revision}"),
        )
        .at(path));
    }
    decode_object_value(&value).map_err(|error| Failure::integrity(path, error))
}

fn write_manifest(stage: &Directory, manifest: &ModelManifest) -> Result<()> {
    let mut file = stage.create(MANIFEST)?;
    serde_json::to_writer(&mut file, manifest)
        .map_err(|error| Failure::io("write model manifest", std::io::Error::from(error)))?;
    file.write_all(b"\n")
        .map_err(|error| Failure::io("write model manifest", error))?;
    stage.seal(&file, MANIFEST)
}

#[cfg(test)]
mod tests;

/// Holds a shared lease against mutations for a daemon epoch. Inspection reads
/// metadata; load verification and use of the immutable files share the lease.
pub struct ReadLease {
    catalog: Catalog,
    entry: Option<Directory>,
    _lock: std::fs::File,
}

impl ReadLease {
    pub fn open(root: &Path) -> Result<Self> {
        let root = Directory::absolute(root, true)?.expect("create opens model root");
        root.require_private()?;
        let lock = root.shared_lock()?;
        let entry = if let Some(models) = root.private_child("models")?
            && let Some(pipeline) = models.private_child(PIPELINE_DIR)?
        {
            pipeline.private_child(REVISION)?
        } else {
            None
        };
        Ok(Self {
            catalog: Catalog::pinned(),
            entry,
            _lock: lock,
        })
    }

    pub fn inspect(&self, verify_bytes: bool) -> Result<(ModelSummary, ModelManifest)> {
        let expected = self.catalog.manifest();
        let manifest = match &self.entry {
            Some(entry) => read_verified(
                entry,
                &self.catalog,
                &expected,
                Deadline::start(),
                verify_bytes,
            )?,
            None => expected,
        };
        Ok((summary(&manifest, self.entry.is_some()), manifest))
    }
}
