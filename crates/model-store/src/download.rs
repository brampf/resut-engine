use std::{
    env,
    fs::File,
    io::Seek,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    thread,
    time::Duration,
};

use resut_contracts::{DType, DownloadPlan, ErrorCode, GitHash, ModelId, PinnedModel, PlannedFile};

use crate::{
    Failure, Result, affine,
    catalog::{Asset, BUNDLES, Bundle, Catalog},
    files::{Deadline, Directory, Source},
    progress::{self, Phase},
    safetensors, store,
    volume::Volume,
};

pub struct Acquisition {
    catalog: Catalog,
    revision_defaulted: bool,
    precisions: Vec<DType>,
    cache_root: Option<PathBuf>,
}

impl Acquisition {
    pub fn parse(input: &str, precisions: Vec<DType>) -> Result<Self> {
        let (bundle, revision_defaulted) = resolve(input)?;
        Self::for_bundle(bundle, revision_defaulted, precisions)
    }

    fn for_bundle(
        bundle: &'static Bundle,
        revision_defaulted: bool,
        precisions: Vec<DType>,
    ) -> Result<Self> {
        if precisions.is_empty()
            || precisions
                .iter()
                .any(|precision| !matches!(precision, DType::Bf16 | DType::U8 | DType::U4))
        {
            return Err(Failure::new(
                ErrorCode::InvalidInput,
                "expected at least one supported precision",
            ));
        }
        for &precision in &precisions {
            bundle.require_precision(precision)?;
        }
        Ok(Self {
            catalog: Catalog::pinned(bundle),
            revision_defaulted,
            precisions,
            cache_root: cache_root(),
        })
    }

    pub fn plan(&self, root: &Path) -> Result<DownloadPlan> {
        self.prepare_local(root, false).map(|(plan, _)| plan)
    }

    fn prepare_local(
        &self,
        root: &Path,
        offline: bool,
    ) -> Result<(DownloadPlan, Vec<Option<File>>)> {
        let root_dir = Directory::absolute(root, false)?;
        if let Some(directory) = &root_dir {
            directory.require_private()?;
        }
        let stage = root_dir
            .as_ref()
            .map(|dir| store::downloads(dir, self.catalog.bundle, false))
            .transpose()?
            .flatten();
        let files = stage
            .as_ref()
            .map(|dir| dir.private_child("files"))
            .transpose()?
            .flatten();
        self.prepare(root, root_dir.as_ref(), files.as_ref(), offline)
    }

    pub fn stage(&self, root: &Path, offline: bool) -> Result<Staged<'_>> {
        self.stage_with(root, (!offline).then(|| Path::new("/usr/bin/curl")))
    }

    fn stage_with(&self, root: &Path, curl: Option<&Path>) -> Result<Staged<'_>> {
        let bundle = self.catalog.bundle;
        if bundle.local_only && curl.is_some() {
            return Err(Failure::new(
                ErrorCode::UnsupportedCapability,
                format!("Network download is disabled. A complete authorized local snapshot is required. {}", bundle.import_help()),
            ).at("/source"));
        }
        if self
            .cache_root
            .as_ref()
            .is_some_and(|cache| cache.is_absolute() && root.starts_with(cache))
        {
            return Err(Failure::new(
                ErrorCode::UnsafePath,
                "select an Engine store outside the read-only Hugging Face cache",
            ));
        }
        let offline = curl.is_none();
        // Check the whole offline bundle before creating any store or staging
        // paths. Hold the verified descriptors through publication.
        let prepared = offline
            .then(|| self.prepare_local(root, true))
            .transpose()?;
        let root_dir = Directory::absolute(root, true)?.expect("created store root");
        root_dir.require_private()?;
        let stage =
            store::downloads(&root_dir, self.catalog.bundle, true)?.expect("created staging");
        let lock = stage.lock(Deadline::start(), true)?;
        let files = stage.ensure_private_child("files")?;
        let (plan, sources) = match prepared {
            Some(prepared) => prepared,
            None => self.prepare(root, Some(&root_dir), Some(&files), false)?,
        };
        if plan.free_bytes < plan.required_free_bytes {
            return Err(Failure::new(
                ErrorCode::ResourceRefused,
                "insufficient disk space for the download and conversions",
            )
            .resource("disk_space"));
        }

        let mut inputs = Vec::new();
        for (index, (asset, source)) in self.catalog.assets.iter().zip(sources).enumerate() {
            if let Some(source) = source {
                inputs.push(source);
            } else {
                inputs.push(fetch(
                    &files,
                    &index.to_string(),
                    self.catalog.bundle,
                    asset,
                    curl.ok_or_else(|| download_required(bundle, &asset.path))?,
                )?);
            }
        }
        Ok(Staged {
            plan,
            root: root_dir,
            stage,
            _lock: lock,
            catalog: &self.catalog,
            inputs,
            offline,
        })
    }

    fn prepare(
        &self,
        root: &Path,
        root_dir: Option<&Directory>,
        files: Option<&Directory>,
        offline: bool,
    ) -> Result<(DownloadPlan, Vec<Option<File>>)> {
        let catalog = &self.catalog;
        let bundle = catalog.bundle;
        let models = root_dir
            .map(|dir| dir.private_child("models"))
            .transpose()?
            .flatten();
        let entry = store::open_entry(models.as_ref(), bundle)?;
        let volume = match root_dir {
            Some(root) => root.volume()?,
            None => store_volume(root)?,
        };
        let mut plan = DownloadPlan {
            supported: true,
            model: ModelId::new(bundle.model.into()).unwrap(),
            revision: GitHash::new(bundle.revision.into()).unwrap(),
            revision_defaulted: self.revision_defaulted,
            license: bundle.license.into(),
            precisions: self.precisions.clone(),
            files: Vec::new(),
            transfer_bytes: 0,
            cache_bytes: 0,
            staged_bytes: 0,
            original_bytes_needed: 0,
            conversion_bytes_needed: 0,
            free_bytes: volume.free_bytes,
            required_free_bytes: 0,
        };
        for &precision in &self.precisions {
            let bits = match precision {
                DType::Bf16 => None,
                DType::U8 => Some(resut_contracts::QuantizedBits::Int8),
                DType::U4 => Some(resut_contracts::QuantizedBits::Int4),
                _ => {
                    return Err(Failure::new(
                        ErrorCode::InvalidInput,
                        "unsupported download precision",
                    ));
                }
            };
            if let Some(entry) = &entry
                && store::conversion_dir(entry, bits)?.is_some()
            {
                continue;
            }
            plan.conversion_bytes_needed += catalog
                .assets
                .iter()
                .filter(|asset| asset.has_active_tensors())
                .map(|asset| {
                    let layout = bits.and_then(|bits| affine::layout(bits, bundle, asset));
                    let payload = layout
                        .as_ref()
                        .unwrap_or(asset)
                        .tensors
                        .values()
                        .filter(|spec| spec.active)
                        .map(|spec| {
                            let width = match spec.converted_dtype() {
                                DType::Bf16 => 2,
                                DType::F32 | DType::U32 => 4,
                                DType::I64 => 8,
                                _ => unreachable!("catalog tensor dtype"),
                            };
                            spec.tensor.shape.iter().map(|n| n.get()).product::<u64>() * width
                        })
                        .sum::<u64>();
                    // Reserve the maximum converted-header growth allowed by the store.
                    payload + 1024 * 1024
                })
                .sum::<u64>()
                + 1024 * 1024;
        }
        let needs_originals = plan.conversion_bytes_needed > 0
            && (offline
                || match &entry {
                    Some(entry) => {
                        store::verify_originals(
                            entry,
                            catalog,
                            &catalog.manifest(),
                            Deadline::start(),
                            false,
                        )? == 0
                    }
                    None => true,
                });
        let original = if offline && needs_originals {
            entry
                .as_ref()
                .map(|entry| entry.private_child("original"))
                .transpose()?
                .flatten()
        } else {
            None
        };
        let cache = self
            .cache_root
            .as_ref()
            .filter(|_| needs_originals)
            .map(|hub| Source::cache(hub, bundle));
        let mut sources = Vec::new();
        let mut copy_bytes = 0;
        let mut staging_released = 0;
        for (index, asset) in catalog.assets.iter().enumerate() {
            progress::check()?;
            let mut file = PlannedFile {
                file: asset.path.clone(),
                sha256: asset.sha256.clone(),
                size_bytes: asset.bytes,
                transfer_bytes: 0,
                cache_bytes: 0,
                staged_bytes: 0,
            };
            if needs_originals {
                if let Some(mut input) =
                    original.as_ref().and_then(|dir| dir.read(&asset.path).ok())
                    && matching(&mut input, asset)?
                {
                    if volume.copies_from(Some(&input))? {
                        copy_bytes += asset.bytes;
                    }
                    sources.push(Some(input));
                    plan.files.push(file);
                    continue;
                }
                let name = index.to_string();
                let staged = files.and_then(|dir| dir.read(&name).ok());
                let length = staged
                    .as_ref()
                    .and_then(|input| input.metadata().ok())
                    .map_or(0, |info| info.len());
                let mut source = if let Some(mut input) = staged.filter(|_| length == asset.bytes) {
                    matching(&mut input, asset)?.then_some(input)
                } else {
                    None
                };
                if source.is_some() {
                    file.staged_bytes = asset.bytes;
                } else if let Some(mut input) = cache.as_ref().and_then(|source| {
                    if bundle.local_only {
                        // Require the pinned snapshot, not loose blobs in the shared cache.
                        source.read(asset).ok()
                    } else {
                        source.read_cached(asset)
                    }
                }) && matching(&mut input, asset)?
                {
                    file.cache_bytes = asset.bytes;
                    source = Some(input);
                } else if offline {
                    return Err(download_required(bundle, &asset.path));
                } else if bundle.local_only {
                    // Report every expected file, but never promise a transfer.
                    // Reserve a full copy for a user-supplied source on another volume.
                    plan.supported = false;
                    copy_bytes += asset.bytes;
                } else {
                    file.staged_bytes = if length < asset.bytes { length } else { 0 };
                    file.transfer_bytes = asset.bytes - file.staged_bytes;
                }
                if (source.is_some() || !bundle.local_only)
                    && volume.copies_from(source.as_ref())?
                {
                    copy_bytes += asset.bytes;
                    if file.cache_bytes == 0 {
                        staging_released += asset.bytes;
                    }
                }
                sources.push(source);
                plan.original_bytes_needed += asset.bytes;
            }
            plan.transfer_bytes += file.transfer_bytes;
            plan.cache_bytes += file.cache_bytes;
            plan.staged_bytes += file.staged_bytes;
            plan.files.push(file);
        }
        plan.required_free_bytes = required_free_bytes(
            plan.transfer_bytes,
            if plan.original_bytes_needed == 0 {
                0
            } else {
                copy_bytes
            },
            staging_released,
            plan.conversion_bytes_needed,
        );
        Ok((plan, sources))
    }
}

pub struct Staged<'a> {
    plan: DownloadPlan,
    root: Directory,
    stage: Directory,
    _lock: File,
    catalog: &'a Catalog,
    inputs: Vec<File>,
    offline: bool,
}

impl Staged<'_> {
    /// Call under the CLI's stopped-daemon guard.
    pub fn publish(self) -> Result<DownloadPlan> {
        progress::check()?;
        if !self.inputs.is_empty() {
            let deadline = Deadline::start();
            let _store_lock = self.root.lock(deadline, true)?;
            let bundle = self.catalog.bundle;
            let pipeline = self
                .root
                .ensure_private_child("models")?
                .ensure_private_child(bundle.pipeline)?;
            pipeline.discard(store::PENDING_IMPORT)?;
            pipeline.discard(store::PENDING_REMOVE)?;
            let entry = pipeline.private_child(bundle.revision)?;
            store::import_inputs(
                &pipeline,
                entry.as_ref(),
                self.inputs,
                self.catalog,
                &self.catalog.manifest(),
                deadline,
                self.offline,
            )
            .map_err(|error| {
                if self.offline
                    && matches!(error.code, ErrorCode::IntegrityFailed | ErrorCode::NotFound)
                    && let Some(file) = &error.field
                    && self.catalog.assets.iter().any(|asset| &asset.path == file)
                {
                    download_required(bundle, file)
                } else {
                    error
                }
            })?;
        }
        self.stage.clear_assets()?;
        Ok(self.plan)
    }
}

fn download_required(bundle: &Bundle, file: &str) -> Failure {
    let mut message = format!("no verified local copy of {file}");
    if bundle.local_only {
        message.push_str(". ");
        message.push_str(&bundle.import_help());
    }
    Failure::new(ErrorCode::Unavailable, message)
        .resource("download_required")
        .at(file)
}

fn resolve(input: &str) -> Result<(&'static Bundle, bool)> {
    let invalid = || {
        Failure::new(
            ErrorCode::InvalidInput,
            "expected owner/name or an https://huggingface.co model URL",
        )
        .at("/source")
    };
    let (path, url) = if let Some(path) = input.strip_prefix("https://huggingface.co/") {
        let path = path
            .split(['?', '#'])
            .next()
            .expect("split yields one part");
        (path.strip_suffix('/').unwrap_or(path), true)
    } else {
        (input, false)
    };
    let components: Vec<_> = path.split('/').collect();
    if components.iter().any(|part| {
        part.is_empty()
            || matches!(*part, "." | "..")
            || !part
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
    }) {
        return Err(invalid());
    }
    let (repo, revision) = match components.as_slice() {
        [owner, model] => (format!("{owner}/{model}"), None),
        [owner, model, "tree", revision] if url => (format!("{owner}/{model}"), Some(*revision)),
        [owner, model, "blob" | "resolve", revision, _, ..] if url => {
            (format!("{owner}/{model}"), Some(*revision))
        }
        _ => return Err(invalid()),
    };
    let revision = revision.filter(|&revision| revision != "main");
    ModelId::new(repo.clone()).map_err(|_| invalid())?;
    if let Some(bundle) = BUNDLES
        .iter()
        .find(|bundle| bundle.model == repo && revision.is_none_or(|rev| rev == bundle.revision))
    {
        return Ok((bundle, revision.is_none()));
    }
    let mut error = Failure::new(
        ErrorCode::UnsupportedCapability,
        "repository or revision is outside the pinned model catalog",
    )
    .at("/source");
    error.supported = Some(
        BUNDLES
            .iter()
            .map(|bundle| PinnedModel {
                model: ModelId::new(bundle.model.into()).unwrap(),
                revision: GitHash::new(bundle.revision.into()).unwrap(),
            })
            .collect(),
    );
    Err(error)
}

pub(crate) fn cache_root() -> Option<PathBuf> {
    env::var_os("HF_HUB_CACHE")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            env::var_os("HF_HOME")
                .filter(|value| !value.is_empty())
                .map(|home| PathBuf::from(home).join("hub"))
        })
        .or_else(|| {
            env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache/huggingface/hub"))
        })
}

fn store_volume(root: &Path) -> Result<Volume> {
    for parent in root.ancestors() {
        if parent == Path::new("/") {
            let directory =
                File::open(parent).map_err(|error| Failure::io("open filesystem root", error))?;
            return Volume::read(&directory);
        }
        if let Some(directory) = Directory::absolute(parent, false)? {
            return directory.volume();
        }
    }
    unreachable!("an absolute store has a filesystem root")
}

fn required_free_bytes(transfer: u64, copy: u64, staging_released: u64, conversion: u64) -> u64 {
    let import_peak = transfer + copy;
    // Only copied staging blocks can be released before conversion. Cloned
    // staging blocks are still used by the committed originals.
    import_peak.max(import_peak - staging_released + conversion)
}

fn matching(input: &mut File, asset: &Asset) -> Result<bool> {
    if input
        .metadata()
        .map_or(true, |info| info.len() != asset.bytes)
    {
        return Ok(false);
    }
    progress::begin(Phase::Rehash, &asset.path, asset.bytes);
    match safetensors::verify(
        input,
        &asset.path,
        asset.bytes,
        &asset.sha256,
        None,
        Deadline::start(),
    ) {
        Ok(()) => {
            input
                .rewind()
                .map_err(|error| Failure::io("rewind verified model file", error))?;
            Ok(true)
        }
        Err(error)
            if matches!(
                error.code,
                ErrorCode::Cancelled | ErrorCode::DeadlineExceeded
            ) =>
        {
            Err(error)
        }
        Err(_) => Ok(false),
    }
}

fn fetch(
    files: &Directory,
    name: &str,
    bundle: &Bundle,
    asset: &Asset,
    curl: &Path,
) -> Result<File> {
    let url = format!(
        "https://huggingface.co/{}/resolve/{}/{}",
        bundle.model, bundle.revision, asset.path
    );
    let mut stalled_attempts = 0;
    let mut restarted = false;
    loop {
        progress::check()?;
        let output = files.append(name)?;
        let mut written = output
            .metadata()
            .map_err(|error| Failure::io("check partial size", error))?
            .len();
        if written >= asset.bytes {
            drop(output);
            let mut input = files.read(name)?;
            if matching(&mut input, asset)? {
                return Ok(input);
            }
            files.unlink(name)?;
            continue;
        }
        let monitor = output
            .try_clone()
            .map_err(|error| Failure::io("open partial monitor", error))?;
        let offset = written;
        let mut command = Command::new(curl);
        command
            .env_clear()
            .args([
                "--disable",
                "--fail",
                "--silent",
                "--location",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--max-redirs",
                "8",
                "--connect-timeout",
                "15",
                "--speed-time",
                "30",
                "--speed-limit",
                "1024",
                "--proxy",
                "",
                "--globoff",
                "--max-filesize",
            ])
            .arg(asset.bytes.to_string())
            .stdin(Stdio::null())
            .stdout(output)
            .stderr(Stdio::null());
        if offset != 0 {
            command.arg("--continue-at").arg(offset.to_string());
        }
        progress::begin(Phase::Download, &asset.path, asset.bytes);
        progress::advance(offset);
        let mut child = command
            .arg("--url")
            .arg(&url)
            .spawn()
            .map_err(|error| Failure::io("start system curl", error))?;
        let result = (|| {
            loop {
                progress::check()?;
                let count = monitor
                    .metadata()
                    .map_err(|error| Failure::io("check transfer size", error))?
                    .len();
                if count > asset.bytes {
                    return Err(Failure::integrity(
                        &asset.path,
                        "download exceeded pinned size",
                    ));
                }
                progress::advance(count.saturating_sub(written));
                written = count;
                if let Some(status) = child
                    .try_wait()
                    .map_err(|error| Failure::io("wait for curl", error))?
                {
                    return Ok(status);
                }
                thread::sleep(Duration::from_millis(50));
            }
        })();
        if result.is_err() {
            let _ = child.kill();
            let _ = child.wait();
        }
        let status = result?;
        progress::check()?;
        monitor
            .sync_all()
            .map_err(|error| Failure::io("sync transfer", error))?;
        let mut input = files.read(name)?;
        let length = input
            .metadata()
            .map_err(|error| Failure::io("check downloaded size", error))?
            .len();
        if length > asset.bytes {
            return Err(Failure::integrity(
                &asset.path,
                "download exceeded pinned size",
            ));
        }
        if length == asset.bytes {
            if matching(&mut input, asset)? {
                return Ok(input);
            }
            files.unlink(name)?;
            return Err(Failure::integrity(
                &asset.path,
                "download SHA-256 mismatch; retry from the beginning",
            ));
        }
        if status.success() {
            // A successful HTTP transfer must deliver the pinned remaining size.
            files.unlink(name)?;
            return Err(Failure::integrity(&asset.path, "download size mismatch"));
        }
        if matches!(status.code(), Some(33 | 36)) && offset > 0 && !restarted {
            files.unlink(name)?;
            // Restart from zero at most once if the server refuses a range.
            restarted = true;
        }
        stalled_attempts = if length > offset {
            0
        } else {
            stalled_attempts + 1
        };
        if stalled_attempts == 3 {
            return Err(Failure::new(
                ErrorCode::Unavailable,
                format!(
                    "download failed for {} (curl status {status}); retry to resume",
                    asset.path
                ),
            )
            .at(&asset.path)
            .resource("download_failed"));
        }
        thread::sleep(Duration::from_secs(1));
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::{
        fs,
        os::unix::fs::PermissionsExt,
        sync::atomic::{AtomicBool, Ordering},
        time::Instant,
    };

    use sha2::{Digest, Sha256};

    use super::*;
    use crate::catalog::FLUX;

    #[test]
    fn rejects_the_whole_acquisition_before_planning_unsupported_precisions() {
        for precision in [DType::U4, DType::U8] {
            let error =
                Acquisition::for_bundle(&crate::catalog::TEST, false, vec![DType::Bf16, precision])
                    .err()
                    .expect("unsupported precision");
            assert_eq!(error.code, ErrorCode::UnsupportedCapability);
            assert_eq!(error.field.as_deref(), Some("/precision"));
        }
    }

    fn stub(path: &Path, script: &str) {
        fs::write(path, format!("#!/bin/sh\n{script}\n")).unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
    }

    #[test]
    fn offline_install_rechecks_and_combines_local_sources_before_publishing() {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path().canonicalize().unwrap();
        let curl = base.join("curl-stub");
        let hub = base.join("hub");
        let acquisition = Acquisition {
            catalog: Catalog {
                bundle: &FLUX,
                assets: ["first", "second", "third"]
                    .map(|file| Asset {
                        path: file.into(),
                        role: resut_contracts::ComponentRole::Tokenizer,
                        bytes: file.len() as u64,
                        sha256: safetensors::finish_hash(Sha256::new_with_prefix(file)),
                        blob: file.into(),
                        xet: None,
                        tensors: Default::default(),
                    })
                    .into(),
            },
            revision_defaulted: true,
            precisions: vec![DType::Bf16],
            cache_root: Some(hub.clone()),
        };
        stub(
            &curl,
            r#"for arg do last=$arg; done; printf '%s' "${last##*/}""#,
        );
        let staged_only = base.join("staged-only");
        drop(acquisition.stage_with(&staged_only, Some(&curl)).unwrap());
        let plan = acquisition
            .stage(&staged_only, true)
            .unwrap()
            .publish()
            .unwrap();
        assert_eq!(
            (plan.staged_bytes, plan.cache_bytes, plan.transfer_bytes),
            (16, 0, 0)
        );

        let mixed = base.join("mixed");
        drop(acquisition.stage_with(&mixed, Some(&curl)).unwrap());
        let files = mixed.join("downloads").join(FLUX.pipeline).join("files");
        fs::remove_file(files.join("1")).unwrap();
        fs::remove_file(files.join("2")).unwrap();
        let blobs = hub.join(FLUX.cache_repository).join("blobs");
        fs::create_dir_all(&blobs).unwrap();
        fs::write(blobs.join("second"), b"second").unwrap();
        fs::write(blobs.join("third"), b"third").unwrap();
        assert_eq!(acquisition.plan(&mixed).unwrap().transfer_bytes, 0);

        fs::write(blobs.join("third"), b"wrong").unwrap();
        let assert_refused = |root: &Path| {
            let error = acquisition.stage(root, true).err().unwrap().structured();
            assert_eq!(error.code, ErrorCode::Unavailable);
            assert_eq!(
                error.context.resource.unwrap().as_str(),
                "download_required"
            );
            assert_eq!(error.context.field.unwrap().as_str(), "third");
        };
        assert_refused(&mixed);
        fs::remove_file(blobs.join("third")).unwrap();
        assert_refused(&mixed);
        assert!(!mixed.join("models").exists());
        assert_eq!(fs::read(files.join("0")).unwrap(), b"first");

        fs::write(blobs.join("third"), b"third").unwrap();
        let staged = acquisition.stage(&mixed, true).unwrap();
        fs::write(blobs.join("third"), b"wrong").unwrap();
        let error = staged.publish().unwrap_err().structured();
        assert_eq!(
            error.context.resource.unwrap().as_str(),
            "download_required"
        );
        assert_eq!(error.context.field.unwrap().as_str(), "third");
        assert!(!FLUX.entry_path(&mixed).exists());
        assert_eq!(fs::read(files.join("0")).unwrap(), b"first");

        fs::write(blobs.join("third"), b"third").unwrap();
        let plan = acquisition.stage(&mixed, true).unwrap().publish().unwrap();
        assert_eq!(
            (plan.staged_bytes, plan.cache_bytes, plan.transfer_bytes),
            (5, 11, 0)
        );
        let original = FLUX.entry_path(&mixed).join("original");
        let first = original.join("first");
        assert_eq!(fs::read(&first).unwrap(), b"first");
        fs::remove_file(original.join("second")).unwrap();
        fs::remove_file(original.join("third")).unwrap();
        fs::remove_file(blobs.join("third")).unwrap();
        let files = Directory::absolute(&mixed, false)
            .unwrap()
            .unwrap()
            .ensure_private_child("downloads")
            .unwrap()
            .ensure_private_child(FLUX.pipeline)
            .unwrap()
            .ensure_private_child("files")
            .unwrap();
        use std::io::Write;
        files.create("2").unwrap().write_all(b"third").unwrap();
        let plan = acquisition.stage(&mixed, true).unwrap().publish().unwrap();
        assert_eq!(
            (plan.staged_bytes, plan.cache_bytes, plan.transfer_bytes),
            (5, 6, 0)
        );
        assert_eq!(fs::read(first).unwrap(), b"first");
        assert_eq!(fs::read(original.join("second")).unwrap(), b"second");
        assert_eq!(fs::read(original.join("third")).unwrap(), b"third");
    }

    #[test]
    fn free_space_covers_the_import_and_conversion_peaks() {
        assert_eq!(required_free_bytes(0, 0, 0, 128), 128); // same-volume cache
        assert_eq!(required_free_bytes(16, 0, 0, 128), 144); // resumed, then cloned
        assert_eq!(required_free_bytes(0, 32, 0, 128), 160); // cross-volume cache
        assert_eq!(required_free_bytes(32, 32, 32, 16), 64); // copy peak
        assert_eq!(required_free_bytes(32, 32, 32, 128), 160); // conversion peak
    }

    pub(crate) fn assert_existing_precisions_need_no_originals(root: &Path, catalog: &Catalog) {
        let acquisition = Acquisition {
            catalog: Catalog {
                bundle: catalog.bundle,
                assets: catalog.assets.clone(),
            },
            revision_defaulted: true,
            precisions: vec![DType::Bf16, DType::U8, DType::U4],
            cache_root: None,
        };
        let plan = acquisition.plan(root).unwrap();
        let download = acquisition
            .stage_with(root, Some(&root.join("no-curl")))
            .unwrap()
            .publish()
            .unwrap();
        for result in [plan, download] {
            assert_eq!(result.transfer_bytes, 0);
            assert_eq!(result.original_bytes_needed, 0);
            assert_eq!(result.conversion_bytes_needed, 0);
            assert_eq!(result.required_free_bytes, 0);
        }
    }

    #[test]
    fn cancelled_transfer_resumes_and_publishes_only_verified_bytes() {
        static CANCELLED: AtomicBool = AtomicBool::new(false);
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path().canonicalize().unwrap();
        let root = base.join("store");
        let curl = base.join("curl-stub");
        let acquisition = Acquisition {
            catalog: Catalog {
                bundle: &FLUX,
                assets: vec![Asset {
                    path: "example".into(),
                    role: resut_contracts::ComponentRole::Tokenizer,
                    bytes: 6,
                    sha256: safetensors::finish_hash(Sha256::new_with_prefix(b"abcdef")),
                    blob: "unused".into(),
                    xet: None,
                    tensors: Default::default(),
                }],
            },
            revision_defaulted: true,
            precisions: vec![DType::Bf16],
            cache_root: Some(base.join("hub")),
        };
        let partial = root.join("downloads").join(FLUX.pipeline).join("files/0");
        stub(
            &curl,
            "test \"$1\" = --disable || exit 99; printf abc; exec /bin/sleep 30",
        );
        thread::scope(|scope| {
            scope.spawn(|| {
                let start = Instant::now();
                while !fs::metadata(&partial).is_ok_and(|file| file.len() == 3) {
                    assert!(start.elapsed() < Duration::from_secs(5));
                    thread::sleep(Duration::from_millis(10));
                }
                CANCELLED.store(true, Ordering::Relaxed);
            });
            let result = progress::observe(
                crate::Observer {
                    cancelled: &CANCELLED,
                    report: |_, _, _, _| {},
                },
                || acquisition.stage_with(&root, Some(&curl)),
            );
            assert_eq!(result.err().unwrap().code, ErrorCode::Cancelled);
        });
        let plan = acquisition.plan(&root).unwrap();
        assert_eq!((plan.staged_bytes, plan.transfer_bytes), (3, 3));
        assert_eq!(plan.required_free_bytes, plan.conversion_bytes_needed + 3);
        assert!(!root.join("models").exists());

        let resume = r#"
while [ "$#" -gt 1 ]; do
    if [ "$1" = --continue-at ] && [ "$2" = 3 ]; then
        printf '%s' REPLACE
        exit 0
    fi
    shift
done
exit 99
"#;
        stub(&curl, &resume.replace("REPLACE", "xyz"));
        assert_eq!(
            acquisition
                .stage_with(&root, Some(&curl))
                .err()
                .unwrap()
                .code,
            ErrorCode::IntegrityFailed
        );
        assert!(!root.join("models").exists());
        assert!(!partial.exists());

        fs::write(&partial, b"a").unwrap();
        fs::set_permissions(&partial, fs::Permissions::from_mode(0o600)).unwrap();
        // More than three attempts can fail as long as each appends data.
        stub(
            &curl,
            r#"
while [ "$#" -gt 1 ]; do
    case "$1" in
        --max-time) exit 99 ;;
        --continue-at)
            case "$2" in
                1) printf b ;;
                2) printf c ;;
                3) printf d ;;
                4) printf e ;;
                5) printf f; exit 0 ;;
                *) exit 99 ;;
            esac
            exit 18 ;;
    esac
    shift
done
exit 99
"#,
        );
        {
            let lease = crate::ReadLease::open(&root).unwrap();
            let staged = acquisition.stage_with(&root, Some(&curl)).unwrap();
            assert_eq!(
                lease
                    .partial_bytes(FLUX.model, FLUX.revision)
                    .unwrap()
                    .get(),
                6
            );
            let error = staged.publish().unwrap_err().structured();
            assert_eq!(error.context.resource.unwrap().as_str(), "store_in_use");
            assert!(!root.join("models").exists());
        }
        acquisition
            .stage_with(&root, Some(&curl))
            .unwrap()
            .publish()
            .unwrap();
        let entry = FLUX.entry_path(&root);
        assert_eq!(fs::read(entry.join("original/example")).unwrap(), b"abcdef");
        assert!(!partial.exists());
        let blob = base
            .join("hub")
            .join(FLUX.cache_repository)
            .join("blobs/unused");
        fs::create_dir_all(blob.parent().unwrap()).unwrap();
        fs::write(&blob, b"abcdef").unwrap();
        let second = base.join("second-store");
        let plan = acquisition.plan(&second).unwrap();
        assert_eq!((plan.cache_bytes, plan.transfer_bytes), (6, 0));
        let directory = Directory::absolute(&base, false).unwrap().unwrap();
        let cached = File::open(&blob).unwrap();
        let extra = match directory.clone_asset(&cached, "clone-probe") {
            Ok(_) => 0,
            Err(error) if crate::files::clone_unavailable(&error) => 6,
            Err(error) => panic!("clone probe failed: {error}"),
        };
        assert_eq!(
            plan.required_free_bytes,
            plan.conversion_bytes_needed + extra
        );
        acquisition
            .stage_with(&second, Some(&base.join("no-curl")))
            .unwrap()
            .publish()
            .unwrap();
        assert_eq!(fs::read(blob).unwrap(), b"abcdef");
    }
}

#[cfg(test)]
mod flux3_tests;
