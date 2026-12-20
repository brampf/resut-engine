use std::{
    fs::File,
    io::{self, Read, Write},
    path::Path,
};

use resut_contracts::{
    Command, ComponentRole, Conversion, Count, DType, ErrorCode, Identifier, InstalledPrecision,
    IpcResponse, ModelManifest, ModelState, ModelSummary, Page, Positive, Profile, Quantization,
    QuantizedBits, Reply, Revision1,
    json::{decode_object, decode_object_value},
};

use crate::{
    Failure, Result, affine,
    catalog::{BUNDLES, Bundle, Catalog, FORMAT},
    files::{Deadline, Directory, Source, asset_error, clone_unavailable},
    progress::{self, Phase},
    safetensors,
    verification::{self, Cache},
};

const MANIFEST: &str = "manifest.json";
pub(crate) const PENDING_IMPORT: &str = "pending-import";
const PENDING_CONVERSION: &str = "pending-conversion";
pub(crate) const PENDING_REMOVE: &str = "pending-remove";

#[derive(Clone, Copy, Default)]
pub enum Removal {
    #[default]
    All,
    Originals,
    Precision(DType),
    Partial,
}

pub(crate) const VARIANTS: [&str; 4] = [
    "converted",
    "converted-bf16",
    "converted-q8",
    "converted-q4",
];

fn precision(packed: Option<QuantizedBits>) -> DType {
    match packed {
        None => DType::Bf16,
        Some(QuantizedBits::Int8) => DType::U8,
        Some(QuantizedBits::Int4) => DType::U4,
    }
}

fn packed(format: &str) -> Option<Option<QuantizedBits>> {
    match format {
        FORMAT => Some(None),
        "mlx-affine-q8" => Some(Some(QuantizedBits::Int8)),
        "mlx-affine-q4" => Some(Some(QuantizedBits::Int4)),
        _ => None,
    }
}

pub(crate) fn conversion_dir(
    entry: &Directory,
    wanted: Option<QuantizedBits>,
) -> Result<Option<&'static str>> {
    for name in VARIANTS {
        if entry.private_child(name)?.is_some() {
            let path = format!("{name}/manifest.json");
            let manifest = read_manifest(entry, &path)?;
            let found = manifest
                .conversion
                .as_ref()
                .and_then(|conversion| packed(conversion.format.as_str()))
                .ok_or_else(|| Failure::integrity(&path, "missing or unknown conversion format"))?;
            if found == wanted {
                return Ok(Some(name));
            }
        }
    }
    Ok(None)
}

pub(crate) fn downloads(
    root: &Directory,
    bundle: &Bundle,
    create: bool,
) -> Result<Option<Directory>> {
    if create {
        Ok(Some(
            root.ensure_private_child("downloads")?
                .ensure_private_child(bundle.pipeline)?,
        ))
    } else if let Some(downloads) = root.private_child("downloads")? {
        downloads.private_child(bundle.pipeline)
    } else {
        Ok(None)
    }
}

fn partial_bytes(root: Option<&Directory>, bundle: &Bundle) -> Result<u64> {
    let Some(root) = root else { return Ok(0) };
    let mut bytes = match downloads(root, bundle, false)? {
        Some(stage) => stage.bytes()?,
        None => 0,
    };
    if let Some(models) = root.private_child("models")?
        && let Some(pipeline) = models.private_child(bundle.pipeline)?
    {
        for name in [PENDING_IMPORT, PENDING_REMOVE] {
            if let Some(stage) = pipeline.private_child(name)? {
                bytes += stage.bytes()?;
            }
        }
        if let Some(entry) = pipeline.private_child(bundle.revision)? {
            for name in [PENDING_IMPORT, PENDING_CONVERSION, PENDING_REMOVE] {
                if let Some(stage) = entry.private_child(name)? {
                    bytes += stage.bytes()?;
                }
            }
        }
    }
    Ok(bytes)
}

pub(crate) fn execute(
    root: &Path,
    catalogs: &[Catalog],
    command: Command,
    cache: Option<&Cache<'_>>,
) -> Result<IpcResponse> {
    execute_with_packer(root, catalogs, command, cache, None, Removal::All)
}

pub(crate) fn execute_with_packer(
    root: &Path,
    catalogs: &[Catalog],
    command: Command,
    cache: Option<&Cache<'_>>,
    packer: Option<(QuantizedBits, affine::Packer)>,
    removal: Removal,
) -> Result<IpcResponse> {
    let deadline = Deadline::start();
    if let Some(cache) = cache {
        cache.check_roots()?;
    }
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
    if let Some((bits, _)) = packer {
        bundle.require_precision(precision(Some(bits)))?;
    }
    if let Removal::Precision(precision) = removal {
        bundle.require_precision(precision)?;
    }
    let create = matches!(command, Command::ModelImport { .. }) || packer.is_some();
    let mutate = !matches!(command, Command::ModelInspect { .. });
    let mut _store_lock = None;
    let mut _download_lock = None;
    let mut pipeline = None;
    let root = Directory::absolute(root, create)?;
    if let Some(root) = &root {
        root.require_private()?;
        if matches!(command, Command::ModelRemove { .. })
            && matches!(removal, Removal::All | Removal::Partial)
            && let Some(stage) = downloads(root, bundle, true)?
        {
            _download_lock = Some((stage.lock(deadline, true)?, stage));
        }
        _store_lock = Some(root.lock(deadline, mutate)?);
        if let Some((_, stage)) = &_download_lock {
            stage.clear_assets()?;
        }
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
            entry.discard(PENDING_IMPORT)?;
            entry.discard(PENDING_CONVERSION)?;
            entry.discard(PENDING_REMOVE)?;
        }
    }

    let expected = catalog.manifest();
    let inspecting = matches!(command, Command::ModelInspect { .. });
    let mut reply = match command {
        Command::ModelInspect { .. } => {
            let (model, manifest) =
                inspect_offline(entry.as_ref(), catalog, expected, deadline, cache, true)?;
            model_reply(model, Some(manifest))
        }
        Command::ModelImport { directory, .. } => {
            let inputs = Source::open(Path::new(directory.as_str()), bundle)
                .and_then(|source| {
                    catalog
                        .assets
                        .iter()
                        .map(|asset| source.read(asset))
                        .collect()
                })
                .map_err(|mut error| {
                    if bundle.pipeline == crate::QWEN_IMAGE.pipeline {
                        error.message.push_str(". ");
                        error.message.push_str(&bundle.import_help());
                    }
                    error
                })?;
            let pipeline = pipeline.as_ref().expect("import initializes the store");
            import_inputs(
                pipeline,
                entry.as_ref(),
                inputs,
                catalog,
                &expected,
                deadline,
            )?;
            entry = pipeline.private_child(bundle.revision)?;
            let (model, manifest) = inspect(entry.as_ref(), catalog, expected, deadline, false)?;
            model_reply(model, Some(manifest))
        }
        Command::ModelConvert { .. } => {
            let bits = packer.map(|(bits, _)| bits);
            let existing = entry
                .as_ref()
                .map(|dir| conversion_dir(dir, bits))
                .transpose()?
                .flatten();
            let original = entry
                .as_ref()
                .map(|dir| dir.private_child("original"))
                .transpose()?
                .flatten();
            let name = if let Some(name) = existing {
                let current = entry.as_ref().unwrap();
                verify_originals(current, catalog, &expected, deadline, true)?;
                read_conversion(current, catalog, &expected, deadline, true, name)?;
                name
            } else if bits.is_none() && original.is_none() {
                let (model, manifest) =
                    inspect_offline(entry.as_ref(), catalog, expected, deadline, cache, true)?;
                if model.cache_bytes.is_none_or(|n| n.get() == 0) {
                    return Err(originals_missing(bundle));
                }
                return Ok(response(model_reply(model, Some(manifest))));
            } else {
                let mut inputs = if let Some(original) = original {
                    catalog
                        .assets
                        .iter()
                        .map(|asset| original.read(asset.original_path()))
                        .collect::<Result<Vec<_>>>()?
                } else {
                    crate::hub::Snapshot::verified(
                        cache.ok_or_else(|| originals_missing(bundle))?,
                        catalog,
                        deadline,
                    )?
                    .files
                };
                if let Some(current) = &entry {
                    let name = if current.private_child("converted")?.is_none() {
                        "converted"
                    } else {
                        match bits {
                            None => "converted-bf16",
                            Some(QuantizedBits::Int8) => "converted-q8",
                            Some(QuantizedBits::Int4) => "converted-q4",
                        }
                    };
                    convert(
                        current,
                        catalog,
                        expected.clone(),
                        deadline,
                        packer,
                        name,
                        inputs,
                    )?;
                    name
                } else {
                    // Publish runtime assets and the first packed conversion together.
                    let pipeline = pipeline
                        .as_ref()
                        .expect("packed conversion initializes store");
                    publish(
                        pipeline,
                        PENDING_IMPORT,
                        bundle.revision,
                        deadline,
                        |stage| {
                            write_manifest(stage, &expected)?;
                            let runtime = stage.ensure_private_child("runtime")?;
                            for asset in catalog.runtime_assets() {
                                let index = catalog
                                    .assets
                                    .iter()
                                    .position(|a| a.path == asset.path)
                                    .unwrap();
                                let (parent, name) = runtime.asset_parent(&asset.path)?;
                                use std::io::Seek;
                                stage_original(
                                    &parent,
                                    name,
                                    &mut inputs[index],
                                    asset,
                                    catalog,
                                    deadline,
                                    Directory::clone_asset,
                                )?;
                                inputs[index]
                                    .rewind()
                                    .map_err(|e| asset_error(&asset.path, e))?;
                            }
                            convert(
                                stage,
                                catalog,
                                expected.clone(),
                                deadline,
                                packer,
                                "converted",
                                inputs,
                            )?;
                            Ok(())
                        },
                    )?;
                    entry = pipeline.private_child(bundle.revision)?;
                    "converted"
                }
            };
            let current = entry.as_ref().unwrap();
            let (model, _) = inspect(Some(current), catalog, expected, deadline, false)?;
            model_reply(
                model,
                Some(read_manifest(current, &format!("{name}/manifest.json"))?),
            )
        }
        Command::ModelRemove { .. } => {
            if let (Some(pipeline), Some(current)) = (&pipeline, &entry) {
                deadline.check()?;
                match removal {
                    Removal::Originals if current.private_child("original")?.is_some() => {
                        retain_runtime(current, catalog, deadline)?;
                        remove_child(current, "original")?;
                    }
                    Removal::Precision(precision) => {
                        let bits = match precision {
                            DType::Bf16 => None,
                            DType::U8 => Some(QuantizedBits::Int8),
                            DType::U4 => Some(QuantizedBits::Int4),
                            _ => {
                                return Err(Failure::new(
                                    ErrorCode::InvalidInput,
                                    "unsupported removal precision",
                                ));
                            }
                        };
                        if let Some(name) = conversion_dir(current, bits)? {
                            remove_child(current, name)?;
                        }
                    }
                    _ => {}
                }
                if matches!(removal, Removal::All)
                    || (matches!(removal, Removal::Originals | Removal::Precision(_))
                        && current.private_child("original")?.is_none()
                        && VARIANTS.iter().try_fold(true, |empty, name| {
                            Ok::<_, Failure>(empty && current.private_child(name)?.is_none())
                        })?)
                {
                    remove_child(pipeline, bundle.revision)?;
                    entry = None;
                }
            }
            let (model, manifest) = inspect(entry.as_ref(), catalog, expected, deadline, false)?;
            model_reply(model, entry.map(|_| manifest))
        }
        _ => unreachable!("command admission validates the model operation"),
    };
    if let Reply::Model { model, .. } = &mut reply {
        if !inspecting && let Some(cache) = cache {
            crate::hub::add_to_summary(model, catalog, cache, deadline, false)?;
        }
        model.partial_bytes = Some(Count::new(partial_bytes(root.as_ref(), bundle)?).unwrap());
    }
    Ok(response(reply))
}

fn response(reply: Reply) -> IpcResponse {
    IpcResponse {
        ipc_revision: Revision1::V1,
        reply,
    }
}

/// Page in registry order. Only non-final pipeline IDs can have been issued.
pub fn model_page<T>(
    page: &Page,
    entries: &[T],
    pipeline: impl Fn(&T) -> &str,
) -> Option<(std::ops::Range<usize>, Option<Identifier>)> {
    if page.limit.get() > 100 {
        return None;
    }
    let start = match &page.cursor {
        None => 0,
        Some(cursor) => {
            entries
                .iter()
                .take(entries.len().saturating_sub(1))
                .position(|entry| pipeline(entry) == cursor.as_str())?
                + 1
        }
    };
    let end = (start + page.limit.get() as usize).min(entries.len());
    let next =
        (end < entries.len()).then(|| Identifier::new(pipeline(&entries[end - 1]).into()).unwrap());
    Some((start..end, next))
}

fn list(
    root: &Path,
    catalogs: &[Catalog],
    page: &Page,
    deadline: Deadline,
    cache: Option<&Cache<'_>>,
) -> Result<Reply> {
    let (range, next_cursor) = model_page(page, catalogs, |catalog| catalog.bundle.pipeline)
        .ok_or_else(|| {
            Failure::new(
                ErrorCode::InvalidInput,
                "model list requires a limit from 1 to 100 and a cursor issued by this store",
            )
        })?;
    let mut _store_lock = None;
    let mut models_dir = None;
    let root = Directory::absolute(root, false)?;
    if let Some(root) = &root {
        root.require_private()?;
        _store_lock = Some(root.lock(deadline, false)?);
        models_dir = root.private_child("models")?;
    }
    let mut models = Vec::with_capacity(range.len());
    for catalog in &catalogs[range] {
        let entry = open_entry(models_dir.as_ref(), catalog.bundle)?;
        let (mut model, _) = inspect_offline(
            entry.as_ref(),
            catalog,
            catalog.manifest(),
            deadline,
            cache,
            false,
        )?;
        model.partial_bytes =
            Some(Count::new(partial_bytes(root.as_ref(), catalog.bundle)?).unwrap());
        models.push(model);
    }
    Ok(Reply::Models {
        models,
        next_cursor,
    })
}

pub(crate) fn open_entry(models: Option<&Directory>, bundle: &Bundle) -> Result<Option<Directory>> {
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
    inspecting: bool,
) -> Result<(ModelSummary, ModelManifest)> {
    let (mut summary, manifest) = inspect_store(entry, catalog, expected, deadline, cache)?;
    if let Some(cache) = cache {
        crate::hub::add_to_summary(&mut summary, catalog, cache, deadline, inspecting)?;
    }
    Ok((summary, manifest))
}

fn inspect_store(
    entry: Option<&Directory>,
    catalog: &Catalog,
    expected: ModelManifest,
    deadline: Deadline,
    cache: Option<&Cache<'_>>,
) -> Result<(ModelSummary, ModelManifest)> {
    let Some(entry) = entry else {
        return inspect(None, catalog, expected, deadline, true);
    };
    let snapshot = |rehash| {
        let current = inspect(Some(entry), catalog, expected.clone(), deadline, rehash)?;
        let fingerprint = verification::fingerprint(entry, catalog, &current.1)?;
        Ok((current, fingerprint))
    };
    let mut receipt = cache.and_then(|cache| cache.open(catalog.bundle.pipeline));
    let (current, before) = snapshot(false)?;
    if let Some(receipt) = &mut receipt {
        if cache.is_some_and(|cache| !cache.rehash) && verification::matches(receipt, &before) {
            return Ok(current);
        }
        // An attempted verification supersedes the old receipt even if hashing fails.
        let _ = receipt.set_len(0);
    }
    let (verified, after) = verification::hash_stable(before, snapshot)?;
    if let Some(receipt) = &mut receipt {
        verification::record(receipt, &after);
    }
    Ok(verified)
}

fn inspect(
    entry: Option<&Directory>,
    catalog: &Catalog,
    expected: ModelManifest,
    deadline: Deadline,
    verify_bytes: bool,
) -> Result<(ModelSummary, ModelManifest)> {
    let mut installed = Vec::new();
    let mut primary = None;
    let mut original_bytes = 0;
    let mut runtime_bytes = 0;
    if let Some(entry) = entry {
        original_bytes = verify_originals(entry, catalog, &expected, deadline, verify_bytes)?;
        if let Some(runtime) = entry.private_child("runtime")? {
            runtime_bytes = runtime.bytes()?;
        }
        for name in VARIANTS {
            if entry.private_child(name)?.is_none() {
                continue;
            }
            let manifest =
                read_conversion(entry, catalog, &expected, deadline, verify_bytes, name)?;
            let conversion = manifest.conversion.as_ref().unwrap();
            let bits = packed(conversion.format.as_str()).unwrap();
            let precision = precision(bits);
            if installed
                .iter()
                .any(|variant: &InstalledPrecision| variant.precision == precision)
            {
                return Err(Failure::integrity(name, "duplicate installed precision"));
            }
            let bytes = conversion
                .files
                .iter()
                .map(|file| file.size_bytes.get())
                .sum();
            installed.push(InstalledPrecision {
                source: Some(resut_contracts::ModelSource::EngineStore),
                precision,
                profile: if bits.is_some() {
                    Profile::Optimized
                } else {
                    Profile::Reference
                },
                state: ModelState::Available,
                store_bytes: Count::new(bytes).unwrap(),
                admissible_max_square: None,
            });
            if primary.is_none() {
                primary = Some(manifest);
            }
        }
    }
    let store_bytes = original_bytes
        + runtime_bytes
        + installed
            .iter()
            .map(|variant| variant.store_bytes.get())
            .sum::<u64>();
    Ok((
        ModelSummary {
            license: (catalog.bundle.pipeline == crate::QWEN_IMAGE.pipeline)
                .then(|| Box::new(expected.license.clone())),
            cache_bytes: Some(Count::new(0).unwrap()),
            model: expected.model.clone(),
            revision: expected.revision.clone(),
            state: if installed.is_empty() {
                ModelState::Absent
            } else {
                ModelState::Available
            },
            store_bytes: Count::new(store_bytes).unwrap(),
            referenced: false,
            installed_precisions: Some(installed),
            original_bytes: Some(Count::new(original_bytes).unwrap()),
            partial_bytes: None,
        },
        primary.unwrap_or(expected),
    ))
}

fn model_reply(model: ModelSummary, manifest: Option<ModelManifest>) -> Reply {
    Reply::Model { model, manifest }
}

fn originals_missing(bundle: &Bundle) -> Failure {
    Failure::new(
        ErrorCode::NotFound,
        if bundle.local_only {
            format!("Originals are missing. {}", bundle.import_help())
        } else {
            "originals are missing; download the pinned originals again".into()
        },
    )
    .resource("originals_required")
}

fn remove_child(parent: &Directory, name: &str) -> Result<()> {
    parent.rename(name, PENDING_REMOVE)?;
    parent.discard(PENDING_REMOVE)
}

fn retain_runtime(entry: &Directory, catalog: &Catalog, deadline: Deadline) -> Result<()> {
    if entry.private_child("runtime")?.is_some() {
        return verify_runtime(entry, catalog, deadline, true);
    }
    let original = original_dir(entry)?;
    publish(entry, PENDING_CONVERSION, "runtime", deadline, |stage| {
        for asset in catalog.runtime_assets() {
            let mut input = original.read(asset.original_path())?;
            let (parent, name) = stage.asset_parent(&asset.path)?;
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
        Ok(())
    })
}

fn import_inputs(
    pipeline: &Directory,
    entry: Option<&Directory>,
    inputs: Vec<File>,
    catalog: &Catalog,
    expected: &ModelManifest,
    deadline: Deadline,
) -> Result<()> {
    for (asset, input) in catalog.assets.iter().zip(&inputs) {
        safetensors::require_size(input, &asset.path, asset.bytes)?;
    }

    if let Some(entry) = entry {
        validate_original_manifest(entry, expected)?;
        if entry.private_child("original")?.is_some() {
            for (asset, mut input) in catalog.assets.iter().zip(inputs) {
                progress::begin(Phase::Rehash, &asset.path, asset.bytes);
                safetensors::verify(
                    &mut input,
                    &asset.path,
                    asset.bytes,
                    &asset.sha256,
                    None,
                    deadline,
                )?;
            }
            return verify_originals(entry, catalog, expected, deadline, true).map(|_| ());
        }
    }

    let fill = |original: &Directory| {
        for (asset, mut input) in catalog.assets.iter().zip(inputs) {
            let (parent, name) = original.asset_parent(asset.original_path())?;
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
        Ok(())
    };
    if let Some(entry) = entry {
        entry.discard(PENDING_IMPORT)?;
        publish(entry, PENDING_IMPORT, "original", deadline, fill)?;
        entry.discard("runtime")
    } else {
        publish(
            pipeline,
            PENDING_IMPORT,
            catalog.bundle.revision,
            deadline,
            |stage| {
                fill(&stage.ensure_private_child("original")?)?;
                write_manifest(stage, expected)
            },
        )
    }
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
    deadline.check()?;
    progress::begin(Phase::Import, &asset.path, asset.bytes);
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
        Err(error) => {
            return Err(Failure::io(&format!("clone {}", asset.path), error).at(&asset.path));
        }
    };
    parent.seal(&output, &asset.path)
}

fn convert(
    entry: &Directory,
    catalog: &Catalog,
    mut manifest: ModelManifest,
    deadline: Deadline,
    packer: Option<(QuantizedBits, affine::Packer)>,
    name: &str,
    inputs: Vec<File>,
) -> Result<ModelManifest> {
    validate_original_manifest(entry, &manifest)?;

    publish(entry, PENDING_CONVERSION, name, deadline, |stage| {
        let mut files = Vec::new();
        for (asset, mut input) in catalog.assets.iter().zip(inputs) {
            progress::begin(Phase::Convert, &asset.path, asset.bytes);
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
                files.push(
                    layout
                        .as_ref()
                        .unwrap_or(asset)
                        .converted_file(name, size, hash),
                );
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

pub(crate) fn verify_originals(
    entry: &Directory,
    catalog: &Catalog,
    expected: &ModelManifest,
    deadline: Deadline,
    verify_bytes: bool,
) -> Result<u64> {
    validate_original_manifest(entry, expected)?;
    if let Some(original) = entry.private_child("original")? {
        for asset in &catalog.assets {
            let mut input = original.read(asset.original_path())?;
            safetensors::require_size(&input, &asset.path, asset.bytes)?;
            if verify_bytes {
                progress::begin(Phase::Rehash, &asset.path, asset.bytes);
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
        Ok(catalog.assets.iter().map(|asset| asset.bytes).sum())
    } else {
        verify_runtime(entry, catalog, deadline, verify_bytes)?;
        Ok(0)
    }
}

fn verify_runtime(
    entry: &Directory,
    catalog: &Catalog,
    deadline: Deadline,
    verify_bytes: bool,
) -> Result<()> {
    let runtime = entry.private_child("runtime")?.ok_or_else(|| {
        Failure::integrity("original", "committed originals directory is missing")
    })?;
    for asset in catalog.runtime_assets() {
        let mut input = runtime.read(&asset.path)?;
        safetensors::require_size(&input, &asset.path, asset.bytes)?;
        if verify_bytes {
            progress::begin(Phase::Rehash, &asset.path, asset.bytes);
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
    Ok(())
}

fn read_conversion(
    entry: &Directory,
    catalog: &Catalog,
    expected: &ModelManifest,
    deadline: Deadline,
    verify_bytes: bool,
    name: &str,
) -> Result<ModelManifest> {
    let manifest_path = format!("{name}/manifest.json");
    let manifest = read_manifest(entry, &manifest_path)?;
    let saved = manifest
        .conversion
        .as_ref()
        .ok_or_else(|| Failure::integrity(&manifest_path, "missing conversion"))?;
    let packed = packed(saved.format.as_str())
        .ok_or_else(|| Failure::integrity(&manifest_path, "unknown conversion format"))?;
    catalog.bundle.require_precision(precision(packed))?;
    if name != "converted"
        && name
            != match packed {
                None => "converted-bf16",
                Some(QuantizedBits::Int8) => "converted-q8",
                Some(QuantizedBits::Int4) => "converted-q4",
            }
    {
        return Err(Failure::integrity(
            &manifest_path,
            "conversion directory does not match precision",
        ));
    }
    let mut verified_conversion = conversion(catalog, Vec::new(), packed);
    if saved.revision != verified_conversion.revision {
        return Err(Failure::integrity(
            &manifest_path,
            "conversion revision mismatch",
        ));
    }
    if saved.quantization != verified_conversion.quantization {
        return Err(Failure::integrity(
            &manifest_path,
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
            &manifest_path,
            "incorrect number of converted shards",
        ));
    }
    verified_conversion.files.reserve(assets.len());
    for (asset, file) in assets.into_iter().zip(&saved.files) {
        let size = file.size_bytes.get();
        if size == 0 || size > asset.bytes + 1024 * 1024 {
            return Err(Failure::integrity(
                &manifest_path,
                format!("unexpected size for {}", asset.path),
            ));
        }
        let layout = if let Some(bits) = packed {
            affine::layout(bits, catalog.bundle, asset)
        } else {
            None
        };
        let converted = layout.as_ref().unwrap_or(asset);
        let expected_file = converted.converted_file(name, size, file.sha256.clone());
        if file != &expected_file {
            return Err(Failure::integrity(
                &manifest_path,
                format!("incorrect metadata for {}", asset.path),
            ));
        }
        let mut input = entry.read(expected_file.path.as_str())?;
        if verify_bytes {
            progress::begin(Phase::Rehash, expected_file.path.as_str(), size);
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
            &manifest_path,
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

pub(crate) fn read_manifest(directory: &Directory, path: &str) -> Result<ModelManifest> {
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

/// Open active shards of a dense BF16 component in a caller-verified conversion.
/// Returns None for a private writable conversion, which uses buffered reads.
/// The caller must protect mapped weights from store mutation while in use.
pub fn open_bf16_weights(
    component: ComponentRole,
    root: &Path,
    bundle: &'static Bundle,
    bits: Option<QuantizedBits>,
) -> Result<Option<Vec<safetensors::WeightShard>>> {
    bundle.require_precision(precision(bits))?;
    let missing = || Failure::new(ErrorCode::NotFound, "requested conversion is missing");
    let root = Directory::absolute(root, false)?.ok_or_else(missing)?;
    root.require_private()?;
    let models = root.private_child("models")?;
    let entry = open_entry(models.as_ref(), bundle)?.ok_or_else(missing)?;
    let name = conversion_dir(&entry, bits)?.ok_or_else(missing)?;
    let converted = entry.private_child(name)?.ok_or_else(missing)?;
    let catalog = Catalog::pinned(bundle);
    let mut shards = Vec::new();
    for asset in catalog
        .assets
        .iter()
        .filter(|asset| asset.role == component && asset.has_active_tensors())
    {
        let Some(shard) = safetensors::WeightShard::open(converted.read(&asset.path)?, asset)?
        else {
            return Ok(None);
        };
        shards.push(shard);
    }
    Ok(Some(shards))
}

/// Resolve the assets of a caller-verified conversion under a store lease.
pub fn runtime_paths(
    root: &Path,
    bundle: &Bundle,
    bits: Option<QuantizedBits>,
) -> Result<(std::path::PathBuf, std::path::PathBuf)> {
    bundle.require_precision(precision(bits))?;
    let missing = || Failure::new(ErrorCode::NotFound, "requested conversion is missing");
    let path = bundle.entry_path(root);
    let entry = Directory::absolute(&path, false)?.ok_or_else(missing)?;
    entry.require_private()?;
    let conversion = conversion_dir(&entry, bits)?.ok_or_else(missing)?;
    let tokenizer = if entry.private_child("original")?.is_some() {
        "original"
    } else {
        "runtime"
    };
    Ok((
        path.join(conversion),
        path.join(tokenizer).join(bundle.tokenizer),
    ))
}

/// Holds a shared lease against mutations for a daemon epoch. Inspection reads
/// metadata; load verification and use of the immutable files share the lease.
pub struct ReadLease {
    entries: Vec<(Catalog, Option<Directory>)>,
    root: Directory,
    _lock: std::fs::File,
    hub: Option<std::path::PathBuf>,
    receipts: std::path::PathBuf,
    path: std::path::PathBuf,
}

impl ReadLease {
    pub fn open(root: &Path) -> Result<Self> {
        Self::with_cache(root, root, None)
    }

    pub fn configured(root: &Path, receipts: &Path) -> Result<Self> {
        Self::with_cache(root, receipts, crate::download::cache_root())
    }

    fn with_cache(root: &Path, receipts: &Path, hub: Option<std::path::PathBuf>) -> Result<Self> {
        Cache {
            root: receipts,
            store: root,
            hub: hub.as_deref(),
            rehash: false,
        }
        .check_roots()?;
        let path = root.to_owned();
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
            root,
            _lock: lock,
            hub,
            receipts: receipts.into(),
            path,
        })
    }

    fn cache(&self) -> Cache<'_> {
        Cache {
            root: &self.receipts,
            store: &self.path,
            hub: self.hub.as_deref(),
            rehash: false,
        }
    }

    pub fn cache_info(
        &self,
        model: &str,
        revision: &str,
        verify: bool,
        previous: Option<crate::CacheInfo>,
    ) -> Result<crate::CacheInfo> {
        let (catalog, _) = self.entry(model, revision)?;
        let snapshot = crate::hub::Snapshot::verify(
            &self.cache(),
            catalog,
            Deadline::start(),
            verify,
            previous,
        )?;
        Ok(crate::CacheInfo::new(&snapshot, catalog))
    }

    fn entry(&self, model: &str, revision: &str) -> Result<&(Catalog, Option<Directory>)> {
        self.entries
            .iter()
            .find(|(catalog, _)| {
                catalog.bundle.model == model && catalog.bundle.revision == revision
            })
            .ok_or_else(|| {
                Failure::new(
                    ErrorCode::UnsupportedCapability,
                    "model and revision are not a pinned bundle",
                )
            })
    }

    pub fn inspect(
        &self,
        model: &str,
        revision: &str,
        verify_bytes: bool,
    ) -> Result<(ModelSummary, ModelManifest)> {
        let (catalog, entry) = self.entry(model, revision)?;
        let (mut summary, manifest) = inspect(
            entry.as_ref(),
            catalog,
            catalog.manifest(),
            Deadline::start(),
            verify_bytes,
        )?;
        summary.partial_bytes = Some(self.partial_bytes(model, revision)?);
        Ok((summary, manifest))
    }

    pub fn partial_bytes(&self, model: &str, revision: &str) -> Result<Count> {
        let (catalog, _) = self.entry(model, revision)?;
        Ok(Count::new(partial_bytes(Some(&self.root), catalog.bundle)?).unwrap())
    }

    /// Verify only the pinned tokenizer for prompt admission. No weight file
    /// is opened or hashed by this check.
    pub fn tokenizer_bytes(&self, bundle: &Bundle) -> Result<Vec<u8>> {
        use sha2::{Digest, Sha256};
        let (catalog, entry) = self.entry(bundle.model, bundle.revision)?;

        let asset = catalog
            .assets
            .iter()
            .find(|a| a.path == bundle.tokenizer)
            .ok_or_else(|| Failure::integrity(bundle.tokenizer, "no tokenizer pin"))?;
        let input = if let Some(entry) = entry {
            match entry.private_child("original")? {
                Some(original) => original,
                None => entry
                    .private_child("runtime")?
                    .ok_or_else(|| originals_missing(bundle))?,
            }
            .read(&asset.path)?
        } else {
            Source::cache(
                self.hub
                    .as_deref()
                    .ok_or_else(|| originals_missing(bundle))?,
                bundle,
            )?
            .read(asset)?
        };
        safetensors::require_size(&input, &asset.path, asset.bytes)?;
        let mut bytes = Vec::with_capacity(asset.bytes as usize);
        input
            .take(asset.bytes)
            .read_to_end(&mut bytes)
            .map_err(|e| asset_error(&asset.path, e))?;
        if safetensors::finish_hash(Sha256::new_with_prefix(&bytes)) != asset.sha256 {
            return Err(Failure::integrity(
                &asset.path,
                "tokenizer SHA-256 mismatch",
            ));
        }
        Ok(bytes)
    }

    pub fn verify_precision(
        &self,
        model: &str,
        revision: &str,
        bits: Option<QuantizedBits>,
    ) -> Result<Option<crate::CachedWeights>> {
        let (catalog, entry) = self.entry(model, revision)?;
        catalog.bundle.require_precision(precision(bits))?;
        if bits.is_none()
            && entry
                .as_ref()
                .map(|dir| conversion_dir(dir, None))
                .transpose()?
                .flatten()
                .is_none()
        {
            let snapshot =
                crate::hub::Snapshot::verified(&self.cache(), catalog, Deadline::start())?;
            return snapshot.weights(&self.root, catalog).map(Some);
        }
        let entry = entry
            .as_ref()
            .ok_or_else(|| originals_missing(catalog.bundle))?;
        let name = conversion_dir(entry, bits)?.ok_or_else(|| {
            Failure::new(ErrorCode::Unavailable, "requested conversion is missing")
        })?;
        let expected = catalog.manifest();
        let deadline = Deadline::start();
        verify_originals(entry, catalog, &expected, deadline, true)?;
        read_conversion(entry, catalog, &expected, deadline, true, name)?;
        Ok(None)
    }
}
