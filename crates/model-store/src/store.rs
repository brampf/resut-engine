use std::{
    fs::File,
    io::{self, Read, Write},
    path::Path,
};

use resut_contracts::{
    Command, ComponentRole, Conversion, Count, ErrorCode, Identifier, IpcResponse, ModelManifest,
    ModelState, ModelSummary, Page, Positive, Quantization, QuantizedBits, Reply, Revision1,
    json::{decode_object, decode_object_value},
};

use crate::{
    Failure, Result, affine,
    catalog::{BUNDLES, Bundle, Catalog, FORMAT},
    files::{Deadline, Directory, Source, asset_error, clone_unavailable},
    safetensors,
    verification::{self, Cache},
};

const MANIFEST: &str = "manifest.json";
const PENDING_IMPORT: &str = "pending-import";
const PENDING_CONVERSION: &str = "pending-conversion";
const PENDING_REMOVE: &str = "pending-remove";

pub(crate) fn execute(
    root: &Path,
    catalogs: &[Catalog],
    command: Command,
    cache: Option<&Cache<'_>>,
) -> Result<IpcResponse> {
    execute_with_packer(root, catalogs, command, cache, None)
}

pub(crate) fn execute_with_packer(
    root: &Path,
    catalogs: &[Catalog],
    command: Command,
    cache: Option<&Cache<'_>>,
    packer: Option<(QuantizedBits, affine::Packer)>,
) -> Result<IpcResponse> {
    let deadline = Deadline::start();
    let (model, revision) = match &command {
        Command::ModelList { page } => {
            return list(root, catalogs, page, deadline, cache).map(response);
        }
        Command::ModelInspect { model, revision }
        | Command::ModelImport {
            model, revision, ..
        }
        | Command::ModelConvert { model, revision }
        | Command::ModelRemove { model, revision } => (model, revision),
        _ => {
            return Err(Failure::new(
                ErrorCode::UnsupportedCapability,
                "expected an offline model command",
            ));
        }
    };

    let catalog = catalogs
        .iter()
        .find(|catalog| {
            catalog.bundle.model == model.as_str() && catalog.bundle.revision == revision.as_str()
        })
        .ok_or_else(|| {
            Failure::new(
                ErrorCode::UnsupportedCapability,
                "model and revision are not a pinned bundle; use resut model list",
            )
        })?;
    let bundle = catalog.bundle;
    let create = matches!(command, Command::ModelImport { .. });
    let mutate = !matches!(command, Command::ModelInspect { .. });
    let mut _store_lock = None;
    let mut pipeline = None;
    if let Some(root) = Directory::absolute(root, create)? {
        root.require_private()?;
        _store_lock = Some(root.lock(deadline, mutate)?);
        if create {
            pipeline = Some(
                root.ensure_private_child("models")?
                    .ensure_private_child(bundle.pipeline)?,
            );
        } else if let Some(models) = root.private_child("models")? {
            pipeline = models.private_child(bundle.pipeline)?;
        }
    }

    let mut entry = None;
    if let Some(pipeline) = &pipeline {
        if mutate {
            pipeline.discard(PENDING_IMPORT)?;
            pipeline.discard(PENDING_REMOVE)?;
        }
        entry = pipeline.private_child(bundle.revision)?;
        if let Some(entry) = &entry
            && mutate
        {
            entry.discard(PENDING_CONVERSION)?;
        }
    }

    let expected = catalog.manifest();
    let reply = match command {
        Command::ModelInspect { .. } => {
            let (model, manifest) =
                inspect_offline(entry.as_ref(), catalog, expected, deadline, cache)?;
            model_reply(model, Some(manifest))
        }
        Command::ModelImport { directory, .. } => {
            let source = Source::open(Path::new(directory.as_str()), bundle)?;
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
                let manifest = read_verified(&entry, catalog, &expected, deadline, true)?;
                let requested_format = packer.map_or(FORMAT, |(bits, _)| affine::format(bits));
                let installed = manifest.conversion.as_ref().expect("verified conversion");
                if installed.format.as_str() != requested_format {
                    return Err(Failure::new(
                        ErrorCode::UnsupportedCapability,
                        "entry already has a different conversion mode; select a separate store root",
                    ));
                }
                manifest
            } else {
                convert(&entry, catalog, expected, deadline, packer)?
            };
            model_reply(summary(&manifest, true), Some(manifest))
        }
        Command::ModelRemove { .. } => {
            if let Some(pipeline) = &pipeline
                && entry.is_some()
            {
                deadline.check()?;
                pipeline.rename(bundle.revision, PENDING_REMOVE)?;
                pipeline.discard(PENDING_REMOVE)?;
            }
            model_reply(summary(&expected, false), None)
        }
        _ => unreachable!("command admission validates the model operation"),
    };
    Ok(response(reply))
}

fn response(reply: Reply) -> IpcResponse {
    IpcResponse {
        ipc_revision: Revision1::V1,
        reply,
    }
}

fn list(
    root: &Path,
    catalogs: &[Catalog],
    page: &Page,
    deadline: Deadline,
    cache: Option<&Cache<'_>>,
) -> Result<Reply> {
    let invalid_page = || {
        Failure::new(
            ErrorCode::InvalidInput,
            "model list requires a limit from 1 to 100 and a cursor issued by this store",
        )
    };
    if page.limit.get() > 100 {
        return Err(invalid_page());
    }
    let start = match &page.cursor {
        None => 0,
        Some(cursor) => catalogs
            .iter()
            .take(catalogs.len().saturating_sub(1))
            .position(|catalog| catalog.bundle.pipeline == cursor.as_str())
            .map(|index| index + 1)
            .ok_or_else(invalid_page)?,
    };
    let end = (start + page.limit.get() as usize).min(catalogs.len());
    let mut _store_lock = None;
    let mut models_dir = None;
    if let Some(root) = Directory::absolute(root, false)? {
        root.require_private()?;
        _store_lock = Some(root.lock(deadline, false)?);
        models_dir = root.private_child("models")?;
    }
    let mut models = Vec::with_capacity(end - start);
    for catalog in &catalogs[start..end] {
        let entry = open_entry(models_dir.as_ref(), catalog.bundle)?;
        let (model, _) =
            inspect_offline(entry.as_ref(), catalog, catalog.manifest(), deadline, cache)?;
        models.push(model);
    }
    let next_cursor = (end < catalogs.len())
        .then(|| Identifier::new(catalogs[end - 1].bundle.pipeline.into()).unwrap());
    Ok(Reply::Models {
        models,
        next_cursor,
    })
}

fn open_entry(models: Option<&Directory>, bundle: &Bundle) -> Result<Option<Directory>> {
    if let Some(models) = models
        && let Some(pipeline) = models.private_child(bundle.pipeline)?
    {
        return pipeline.private_child(bundle.revision);
    }
    Ok(None)
}

fn inspect_offline(
    entry: Option<&Directory>,
    catalog: &Catalog,
    expected: ModelManifest,
    deadline: Deadline,
    cache: Option<&Cache<'_>>,
) -> Result<(ModelSummary, ModelManifest)> {
    if let Some(entry) = entry
        && let Some(cache) = cache
        && let Some(mut receipt) = cache.open(catalog.bundle.pipeline)
    {
        let current = read_verified(entry, catalog, &expected, deadline, false)?;
        let before = verification::fingerprint(entry, &current)?;
        if !cache.rehash && verification::matches(&mut receipt, &before) {
            return Ok((summary(&current, true), current));
        }

        // An explicitly retried verification must supersede the old receipt
        // even when hashing fails.
        let _ = receipt.set_len(0);
        let verified = read_verified(entry, catalog, &expected, deadline, true)?;
        let after = verification::fingerprint(entry, &verified)?;
        if before != after {
            return Err(Failure::integrity(
                MANIFEST,
                "store changed during verification",
            ));
        }
        verification::record(&mut receipt, &after);
        return Ok((summary(&verified, true), verified));
    }
    inspect(entry, catalog, expected, deadline, true)
}

fn inspect(
    entry: Option<&Directory>,
    catalog: &Catalog,
    expected: ModelManifest,
    deadline: Deadline,
    verify_bytes: bool,
) -> Result<(ModelSummary, ModelManifest)> {
    let manifest = match entry {
        Some(entry) => read_verified(entry, catalog, &expected, deadline, verify_bytes)?,
        None => expected,
    };
    Ok((summary(&manifest, entry.is_some()), manifest))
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

    publish(
        pipeline,
        PENDING_IMPORT,
        catalog.bundle.revision,
        deadline,
        |stage| {
            let original = stage.ensure_private_child("original")?;
            for (asset, mut input) in catalog.assets.iter().zip(inputs) {
                let (parent, name) = original.asset_parent(&asset.path)?;
                stage_original(
                    &parent,
                    name,
                    &mut input,
                    asset,
                    catalog,
                    deadline,
                    Directory::clone_asset,
                )?;
            }
            write_manifest(stage, expected)
        },
    )
}

fn stage_original(
    parent: &Directory,
    name: &str,
    input: &mut File,
    asset: &crate::catalog::Asset,
    catalog: &Catalog,
    deadline: Deadline,
    clone: impl FnOnce(&Directory, &File, &str) -> io::Result<File>,
) -> Result<()> {
    let output = match clone(parent, input, name) {
        Ok(mut cloned) => {
            safetensors::require_size(&cloned, &asset.path, asset.bytes)?;
            safetensors::import(&mut cloned, io::sink(), asset, catalog, deadline)?;
            cloned
        }
        Err(error) if clone_unavailable(&error) => {
            let output = parent.create(name)?;
            safetensors::import(input, &output, asset, catalog, deadline)?;
            output
        }
        Err(error) => return Err(Failure::io(&format!("clone {}", asset.path), error)),
    };
    parent.seal(&output, &asset.path)
}

fn convert(
    entry: &Directory,
    catalog: &Catalog,
    mut manifest: ModelManifest,
    deadline: Deadline,
    packer: Option<(QuantizedBits, affine::Packer)>,
) -> Result<ModelManifest> {
    validate_original_manifest(entry, &manifest)?;
    let original = original_dir(entry)?;

    publish(entry, PENDING_CONVERSION, "converted", deadline, |stage| {
        let mut files = Vec::new();
        for asset in &catalog.assets {
            let mut input = original.read(&asset.path)?;
            if asset.has_active_tensors() {
                let (parent, output) = stage.create_asset(&asset.path)?;
                let (size, hash) = safetensors::convert(
                    &mut input,
                    &output,
                    asset,
                    deadline,
                    packer.map(|(bits, pack)| (catalog.bundle, bits, pack)),
                )?;
                parent.seal(&output, &asset.path)?;
                let layout =
                    packer.and_then(|(bits, _)| affine::layout(bits, catalog.bundle, asset));
                files.push(layout.as_ref().unwrap_or(asset).converted_file(size, hash));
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
        manifest.conversion = Some(conversion(catalog, files, packer.map(|(bits, _)| bits)));
        write_manifest(stage, &manifest)
    })?;
    Ok(manifest)
}

fn conversion(
    catalog: &Catalog,
    files: Vec<resut_contracts::ModelFile>,
    packed: Option<QuantizedBits>,
) -> Conversion {
    Conversion {
        format: Identifier::new(packed.map_or(FORMAT, affine::format).into()).unwrap(),
        revision: Positive::new(if packed.is_some() {
            affine::REVISION
        } else {
            catalog.bundle.conversion_revision
        })
        .unwrap(),
        files,
        quantization: if let Some(bits) = packed {
            affine::manifest(bits, catalog)
        } else {
            Quantization::None {}
        },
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
    let packed = match saved.format.as_str() {
        FORMAT => None,
        "mlx-affine-q8" => Some(QuantizedBits::Int8),
        "mlx-affine-q4" => Some(QuantizedBits::Int4),
        _ => {
            return Err(Failure::integrity(
                "converted/manifest.json",
                "unknown conversion format",
            ));
        }
    };
    let mut verified_conversion = conversion(catalog, Vec::new(), packed);
    if saved.revision != verified_conversion.revision {
        return Err(Failure::integrity(
            "converted/manifest.json",
            "conversion revision mismatch",
        ));
    }
    if saved.quantization != verified_conversion.quantization {
        return Err(Failure::integrity(
            "converted/manifest.json",
            "quantization recipe or source hash mismatch",
        ));
    }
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
    verified_conversion.files.reserve(assets.len());
    for (asset, file) in assets.into_iter().zip(&saved.files) {
        let size = file.size_bytes.get();
        if size == 0 || size > asset.bytes + 1024 * 1024 {
            return Err(Failure::integrity(
                "converted/manifest.json",
                format!("unexpected size for {}", asset.path),
            ));
        }
        let layout = if let Some(bits) = packed {
            affine::layout(bits, catalog.bundle, asset)
        } else {
            None
        };
        let converted = layout.as_ref().unwrap_or(asset);
        let expected_file = converted.converted_file(size, file.sha256.clone());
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
                Some(converted),
                deadline,
            )?;
        } else {
            safetensors::require_size(&input, expected_file.path.as_str(), size)?;
        }
        verified_conversion.files.push(expected_file);
    }
    let mut full_expected = expected.clone();
    full_expected.conversion = Some(verified_conversion);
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

/// Open the BF16 encoder shards in a caller-verified Klein conversion.
/// Returns None for a private writable conversion, which uses buffered reads.
/// The caller must protect mapped weights from store mutation while in use.
pub fn open_klein_text_weights(root: &Path) -> Result<Option<Vec<safetensors::Bf16Shard>>> {
    let missing = || Failure::new(ErrorCode::NotFound, "Klein conversion is missing");
    let root = Directory::absolute(root, false)?.ok_or_else(missing)?;
    root.require_private()?;
    let models = root.private_child("models")?;
    let entry = open_entry(models.as_ref(), &crate::catalog::FLUX)?.ok_or_else(missing)?;
    let converted = entry.private_child("converted")?.ok_or_else(missing)?;
    let catalog = Catalog::pinned(&crate::catalog::FLUX);
    let mut shards = Vec::new();
    for asset in catalog
        .assets
        .iter()
        .filter(|asset| asset.role == ComponentRole::TextEncoder && !asset.tensors.is_empty())
    {
        let Some(shard) = safetensors::Bf16Shard::open(converted.read(&asset.path)?, asset)? else {
            return Ok(None);
        };
        shards.push(shard);
    }
    Ok(Some(shards))
}

/// Holds a shared lease against mutations for a daemon epoch. Inspection reads
/// metadata; load verification and use of the immutable files share the lease.
pub struct ReadLease {
    entries: Vec<(Catalog, Option<Directory>)>,
    _lock: std::fs::File,
}

impl ReadLease {
    pub fn open(root: &Path) -> Result<Self> {
        let root = Directory::absolute(root, true)?.expect("create opens model root");
        root.require_private()?;
        let lock = root.shared_lock()?;
        let models = root.private_child("models")?;
        let entries = BUNDLES
            .iter()
            .map(|&bundle| {
                Ok((
                    Catalog::pinned(bundle),
                    open_entry(models.as_ref(), bundle)?,
                ))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            entries,
            _lock: lock,
        })
    }

    pub fn inspect(
        &self,
        model: &str,
        revision: &str,
        verify_bytes: bool,
    ) -> Result<(ModelSummary, ModelManifest)> {
        let (catalog, entry) = self
            .entries
            .iter()
            .find(|(catalog, _)| {
                catalog.bundle.model == model && catalog.bundle.revision == revision
            })
            .ok_or_else(|| {
                Failure::new(
                    ErrorCode::UnsupportedCapability,
                    "model and revision are not a pinned bundle",
                )
            })?;
        inspect(
            entry.as_ref(),
            catalog,
            catalog.manifest(),
            Deadline::start(),
            verify_bytes,
        )
    }
}
