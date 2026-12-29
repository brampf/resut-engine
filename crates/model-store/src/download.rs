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

    fn prepare_local(&self, root: &Path, offline: bool) -> Result<(DownloadPlan, bool)> {
        if self
            .cache_root
            .as_deref()
            .is_some_and(|hub| !hub.is_absolute() || root.starts_with(hub) || hub.starts_with(root))
        {
            return Err(Failure::new(
                ErrorCode::UnsafePath,
                "choose separate absolute Engine and Hugging Face cache roots",
            ));
        }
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

    pub fn acquire(&self, root: &Path, offline: bool) -> Result<DownloadPlan> {
        self.acquire_with(root, (!offline).then(|| Path::new("/usr/bin/curl")), |_| {
            Ok(())
        })
    }

    fn acquire_with(
        &self,
        root: &Path,
        curl: Option<&Path>,
        mut checkpoint: impl FnMut(Boundary) -> Result<()>,
    ) -> Result<DownloadPlan> {
        let bundle = self.catalog.bundle;
        if bundle.local_only && curl.is_some() {
            let help = bundle.import_help();
            return Err(Failure::new(
                ErrorCode::UnsupportedCapability,
                format!("Network download is disabled. A complete authorized local snapshot is required. {help}"),
            ).at("/source"));
        }
        let (mut plan, needed) = self.prepare_local(root, curl.is_none())?;
        // A stranded cross-volume copy may itself be consuming the space
        // needed for retry. Reclaim it before refusing a low-space download.
        if needed
            && plan.free_bytes < plan.required_free_bytes
            && let Some(hub) = &self.cache_root
            && let Some(blobs) =
                Directory::absolute(&hub.join(bundle.cache_repository).join("blobs"), false)?
            && let Some(locks) =
                Directory::absolute(&hub.join(".locks").join(bundle.cache_repository), false)?
        {
            for asset in &self.catalog.assets {
                let _lock = locks.hub_lock(&format!("{}.lock", asset.blob), Deadline::start())?;
                blobs.discard_abandoned_copy(asset)?;
            }
            plan.free_bytes = store_volume(root)?
                .free_bytes
                .min(blobs.volume()?.free_bytes);
        }
        if plan.free_bytes < plan.required_free_bytes {
            return Err(Failure::new(
                ErrorCode::ResourceRefused,
                "insufficient disk space for download and conversions",
            )
            .resource("disk_space"));
        }
        if !needed || bundle.local_only {
            return Ok(plan);
        }
        let hub = self.cache_root.as_deref().ok_or_else(|| {
            Failure::new(ErrorCode::UnsafePath, "configure an absolute HF_HUB_CACHE")
        })?;
        let root_dir = Directory::absolute(root, true)?.unwrap();
        root_dir.require_private()?;
        let stage = store::downloads(&root_dir, bundle, true)?.unwrap();
        let _lock = stage.lock(Deadline::start(), true)?;
        let files = stage.ensure_private_child("files")?;
        let directory = Directory::absolute(hub, true)?.unwrap();
        let locks = directory
            .hub_child(".locks")?
            .hub_child(bundle.cache_repository)?;
        let repo = directory.hub_child(bundle.cache_repository)?;
        let blobs = repo.hub_child("blobs")?;
        let snapshot = repo.hub_child("snapshots")?.hub_child(bundle.revision)?;
        for (index, asset) in self.catalog.assets.iter().enumerate() {
            let name = index.to_string();
            let _blob_lock = locks.hub_lock(&format!("{}.lock", asset.blob), Deadline::start())?;
            blobs.discard_abandoned_copy(asset)?;
            let source = Source::cache(hub, bundle)?;
            let conflict = || {
                Failure::integrity(
                    &asset.path,
                    "an existing shared cache entry conflicts with the pin. Repair it with your cache manager",
                )
            };
            if let Ok(mut file) = source.read(asset) {
                if !matching(&mut file, asset)? {
                    return Err(conflict());
                }
                continue;
            }
            match source.repository_blob(asset) {
                Ok(mut file) => {
                    if !matching(&mut file, asset)? {
                        return Err(conflict());
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    let staged = if let Some(mut file) = files.read(&name).ok()
                        && matching(&mut file, asset)?
                    {
                        file
                    } else {
                        fetch(
                            &files,
                            &name,
                            bundle,
                            asset,
                            curl.ok_or_else(|| download_required(bundle, &asset.path))?,
                        )?
                    };
                    staged
                        .sync_all()
                        .map_err(|e| Failure::io("sync verified staging", e))?;
                    checkpoint(Boundary::Verified)?;
                    progress::check()?;
                    blobs.publish_blob(&files, &name, asset, &self.catalog)?;
                }
                Err(_) => return Err(conflict()),
            }
            checkpoint(Boundary::Blob)?;
            progress::check()?;
            let target = format!(
                "{}blobs/{}",
                "../".repeat(2 + asset.path.matches('/').count()),
                asset.blob
            );
            if let Err(error) = snapshot.link_snapshot(&asset.path, &target) {
                // A dangling but correct link may now resolve, or another
                // publisher may have won. Accept only the exact pinned file.
                let Ok(mut file) = Source::cache(hub, bundle)?.read(asset) else {
                    return Err(error);
                };
                if !matching(&mut file, asset)? {
                    return Err(conflict());
                }
            }
            checkpoint(Boundary::Link)?;
        }
        let cache = crate::verification::Cache {
            root,
            store: root,
            hub: Some(hub),
            rehash: false,
        };
        crate::hub::Snapshot::verified(&cache, &self.catalog, Deadline::start())?;
        stage.clear_assets()?;
        Ok(plan)
    }

    fn prepare(
        &self,
        root: &Path,
        root_dir: Option<&Directory>,
        files: Option<&Directory>,
        offline: bool,
    ) -> Result<(DownloadPlan, bool)> {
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
        let has_original = entry
            .as_ref()
            .map(|e| e.private_child("original"))
            .transpose()?
            .flatten()
            .is_some();
        let mut needs_originals = false;
        let receipts = crate::verification::Cache {
            root,
            store: root,
            hub: self.cache_root.as_deref(),
            rehash: false,
        };
        let mut complete = false;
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
            if !has_original || bits.is_none() {
                if !needs_originals {
                    complete =
                        match crate::hub::Snapshot::verified(&receipts, catalog, Deadline::start())
                        {
                            Ok(_) => true,
                            Err(e)
                                if matches!(
                                    e.code,
                                    ErrorCode::Cancelled | ErrorCode::DeadlineExceeded
                                ) =>
                            {
                                return Err(e);
                            }
                            Err(_) => false,
                        };
                }
                needs_originals = !has_original || complete;
                if bits.is_none() && needs_originals {
                    continue;
                }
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
        if needs_originals && entry.is_none() && plan.conversion_bytes_needed > 0 {
            plan.conversion_bytes_needed +=
                catalog.runtime_assets().map(|a| a.bytes).sum::<u64>() + 1024 * 1024;
        }
        let cache = self
            .cache_root
            .as_deref()
            .filter(|_| needs_originals)
            .map(|hub| Source::cache(hub, bundle))
            .transpose()?;
        let mut publish = false;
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
                let present = if complete {
                    true
                } else if let Some(mut input) = cache.as_ref().and_then(|c| c.read(asset).ok()) {
                    matching(&mut input, asset)?
                } else {
                    false
                };
                if present {
                    file.cache_bytes = asset.bytes;
                } else if bundle.local_only {
                    if offline {
                        return Err(download_required(bundle, &asset.path));
                    }
                    plan.supported = false;
                    plan.original_bytes_needed += asset.bytes;
                } else {
                    publish = true;
                    let staged = files.and_then(|dir| dir.read(&index.to_string()).ok());
                    let length = staged
                        .as_ref()
                        .and_then(|f| f.metadata().ok())
                        .map_or(0, |m| m.len());
                    if let Some(mut blob) =
                        cache.as_ref().and_then(|c| c.repository_blob(asset).ok())
                        && matching(&mut blob, asset)?
                    {
                        file.cache_bytes = asset.bytes;
                    } else if let Some(mut input) = staged
                        && matching(&mut input, asset)?
                    {
                        file.staged_bytes = asset.bytes;
                    } else if offline {
                        return Err(download_required(bundle, &asset.path));
                    } else {
                        if length < asset.bytes {
                            file.staged_bytes = length;
                        }
                        file.transfer_bytes = asset.bytes - file.staged_bytes;
                    }
                    if file.cache_bytes == 0 {
                        plan.original_bytes_needed += asset.bytes;
                    }
                }
            }
            plan.transfer_bytes += file.transfer_bytes;
            plan.cache_bytes += file.cache_bytes;
            plan.staged_bytes += file.staged_bytes;
            plan.files.push(file);
        }
        plan.required_free_bytes = plan.conversion_bytes_needed + plan.transfer_bytes;
        if let Some(hub) = self.cache_root.as_deref().filter(|_| publish) {
            let target = store_volume(hub)?;
            if target.device != volume.device {
                plan.free_bytes = plan.free_bytes.min(target.free_bytes);
                plan.required_free_bytes = plan.required_free_bytes.max(plan.original_bytes_needed);
            }
        }
        Ok((plan, publish))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Boundary {
    Verified,
    Blob,
    Link,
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

    fn example(hub: &Path) -> Acquisition {
        let hash = safetensors::finish_hash(Sha256::new_with_prefix(b"abcdef"));
        Acquisition {
            catalog: Catalog {
                bundle: &FLUX,
                assets: vec![Asset {
                    path: "nested/example".into(),
                    role: resut_contracts::ComponentRole::Tokenizer,
                    bytes: 6,
                    blob: hash.as_str().into(),
                    sha256: hash,
                    xet: None,
                    tensors: Default::default(),
                }],
            },
            revision_defaulted: true,
            precisions: vec![DType::Bf16],
            cache_root: Some(hub.to_owned()),
        }
    }

    #[test]
    fn plan_distinguishes_reusable_cache_bytes_from_missing_and_staged_assets() {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path().canonicalize().unwrap();
        let root = base.join("store");
        let hub = base.join("hub");
        let mut request = example(&hub);
        let mut second = request.catalog.assets[0].clone();
        second.path = "nested/second".into();
        second.sha256 = safetensors::finish_hash(Sha256::new_with_prefix(b"second"));
        second.blob = second.sha256.as_str().into();
        request.catalog.assets.push(second);

        let empty = request.plan(&root).unwrap();
        assert_eq!((empty.cache_bytes, empty.original_bytes_needed), (0, 12));
        let repo = hub.join(FLUX.cache_repository);
        let blobs = repo.join("blobs");
        fs::create_dir_all(&blobs).unwrap();
        fs::write(blobs.join(&request.catalog.assets[0].blob), b"abcdef").unwrap();
        let partial = request.plan(&root).unwrap();
        assert_eq!((partial.cache_bytes, partial.original_bytes_needed), (6, 6));
        assert_eq!(partial.files[0].cache_bytes, partial.files[0].size_bytes);
        assert_eq!(partial.files[1].cache_bytes, 0);
        assert_eq!(partial.staged_bytes, 0);
        assert!(!repo.join("snapshots").exists());

        let snapshot = repo.join("snapshots").join(FLUX.revision);
        fs::create_dir_all(snapshot.join("nested")).unwrap();
        fs::write(snapshot.join("nested/example"), b"abcdef").unwrap();
        let incomplete = request.plan(&root).unwrap();
        assert_eq!(incomplete.files, partial.files);
        assert_eq!(incomplete.transfer_bytes, 6);
        assert!(!repo.join("refs").exists());
    }

    #[test]
    fn unlocked_cache_sweep_cannot_discard_resumable_engine_bytes() {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path().canonicalize().unwrap();
        let root = base.join("store");
        let hub = base.join("hub");
        let request = example(&hub);
        let asset = &request.catalog.assets[0];
        let curl = base.join("curl-stub");
        stub(&curl, "printf abcdef");
        let err = request
            .acquire_with(&root, Some(&curl), |at| {
                assert_eq!(at, Boundary::Verified);
                Err(Failure::new(
                    ErrorCode::Cancelled,
                    "stop before publication",
                ))
            })
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::Cancelled);
        let repo = hub.join(FLUX.cache_repository);
        let blobs = repo.join("blobs");
        let stray = blobs.join(format!("{}.other.incomplete", asset.blob));
        fs::write(&stray, b"interrupted").unwrap();
        sweep_unlocked(&hub);
        assert!(!stray.exists());
        let plan = request.acquire(&root, true).unwrap();
        assert_eq!((plan.staged_bytes, plan.transfer_bytes), (6, 0));
        assert_eq!(fs::read(blobs.join(&asset.blob)).unwrap(), b"abcdef");
        assert!(!repo.join("refs").exists());
    }

    fn sweep_unlocked(hub: &Path) {
        for entry in fs::read_dir(hub).unwrap() {
            let repo = entry.unwrap();
            if !repo.file_name().to_string_lossy().starts_with("models--") {
                continue;
            }
            for entry in fs::read_dir(repo.path().join("blobs")).unwrap() {
                let file = entry.unwrap();
                let name = file.file_name();
                let name = name.to_str().unwrap();
                if let Some((blob, _)) = name
                    .strip_suffix(".incomplete")
                    .and_then(|s| s.split_once('.'))
                {
                    let lock = hub
                        .join(".locks")
                        .join(repo.file_name())
                        .join(format!("{blob}.lock"));
                    let lock = File::options()
                        .create(true)
                        .truncate(false)
                        .write(true)
                        .open(lock)
                        .unwrap();
                    if lock.try_lock().is_ok() {
                        fs::remove_file(file.path()).unwrap();
                    }
                }
            }
        }
    }

    #[test]
    fn only_our_abandoned_copy_is_reclaimed_under_the_blob_lock() {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path().canonicalize().unwrap();
        let root = base.join("store");
        let hub = base.join("hub");
        let request = example(&hub);
        let asset = &request.catalog.assets[0];
        let blobs = hub.join(FLUX.cache_repository).join("blobs");
        fs::create_dir_all(&blobs).unwrap();
        let own = blobs.join(format!("{}.resutenginev1.incomplete", asset.blob));
        let other = blobs.join(format!("{}.other.incomplete", asset.blob));
        let unrelated = blobs.join("different.resutenginev1.incomplete");
        for file in [&own, &other, &unrelated] {
            fs::write(file, b"partial").unwrap();
            fs::set_permissions(file, fs::Permissions::from_mode(0o600)).unwrap();
        }
        let curl = base.join("curl-stub");
        stub(&curl, "printf abcdef");
        let locks = hub.join(".locks").join(FLUX.cache_repository);
        fs::create_dir_all(&locks).unwrap();
        let held = File::create(locks.join(format!("{}.lock", asset.blob))).unwrap();
        held.lock().unwrap();
        thread::scope(|s| {
            let retry = s.spawn(|| {
                request
                    .acquire_with(&root, Some(&curl), |_| Ok(()))
                    .unwrap()
            });
            thread::sleep(Duration::from_millis(100));
            assert!(own.exists());
            drop(held);
            retry.join().unwrap();
        });
        assert!(!own.exists());
        for file in [&other, &unrelated] {
            assert_eq!(fs::read(file).unwrap(), b"partial");
        }
        assert_eq!(fs::read(blobs.join(&asset.blob)).unwrap(), b"abcdef");
    }

    #[test]
    fn publication_is_no_replace_and_resumes_at_every_boundary() {
        for stop in [Boundary::Verified, Boundary::Blob, Boundary::Link] {
            let temp = tempfile::tempdir().unwrap();
            let base = temp.path().canonicalize().unwrap();
            let root = base.join("store");
            let hub = base.join("hub");
            let repo = hub.join(FLUX.cache_repository);
            let request = example(&hub);
            let asset = &request.catalog.assets[0];
            let blob = repo.join("blobs").join(&asset.blob);
            let link = repo.join("snapshots").join(FLUX.revision).join(&asset.path);
            let curl = base.join("curl-stub");
            stub(&curl, "printf abcdef");
            fs::create_dir_all(repo.join("refs")).unwrap();
            fs::write(repo.join("refs/main"), b"other").unwrap();
            let error = request
                .acquire_with(&root, Some(&curl), |at| {
                    if at == stop {
                        Err(Failure::new(ErrorCode::Cancelled, "interrupted"))
                    } else {
                        Ok(())
                    }
                })
                .unwrap_err();
            assert_eq!(error.code, ErrorCode::Cancelled);
            assert_eq!(blob.exists(), stop != Boundary::Verified);
            assert_eq!(link.is_symlink(), stop == Boundary::Link);
            if blob.exists() {
                assert_eq!(fs::read(&blob).unwrap(), b"abcdef");
            }
            let plan = request.acquire(&root, true).unwrap();
            assert_eq!(plan.transfer_bytes, 0);
            assert_eq!(plan.conversion_bytes_needed, 0);
            assert_eq!(
                fs::read_link(&link).unwrap(),
                PathBuf::from(format!("../../../blobs/{}", asset.blob))
            );
            assert_eq!(fs::read(&link).unwrap(), b"abcdef");
            assert_eq!(fs::read(repo.join("refs/main")).unwrap(), b"other");
            assert!(!root.join("models").exists());
            fs::write(&blob, b"wrong!").unwrap();
            assert!(
                request
                    .acquire_with(&root, Some(&curl), |_| Ok(()))
                    .is_err()
            );
            assert_eq!(fs::read(&blob).unwrap(), b"wrong!");
            fs::remove_file(&link).unwrap();
            fs::write(&link, b"foreign").unwrap();
            assert!(
                request
                    .acquire_with(&root, Some(&curl), |_| Ok(()))
                    .is_err()
            );
            assert_eq!(fs::read(&link).unwrap(), b"foreign");
        }
    }

    #[test]
    fn cross_volume_publication_checks_the_copy_and_never_replaces_a_blob() {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path().canonicalize().unwrap();
        let hub = base.join("hub");
        let catalog = example(&hub).catalog;
        let asset = &catalog.assets[0];
        let blobs = Directory::absolute(&hub, true).unwrap().unwrap();
        let stage = Directory::absolute(&base, false).unwrap().unwrap();
        let source = base.join("0");
        let target = hub.join(&asset.blob);
        let copy = || blobs.copy_blob(&stage, "0", asset, &catalog);
        use std::io::Write;
        stage.create("0").unwrap().write_all(b"wrong!").unwrap();
        assert_eq!(copy().unwrap_err().code, ErrorCode::IntegrityFailed);
        assert_eq!(fs::read_dir(&hub).unwrap().count(), 0);
        fs::write(&source, b"abcdef").unwrap();
        fs::write(&target, b"other").unwrap();
        assert!(copy().is_err());
        assert_eq!(fs::read(&target).unwrap(), b"other");
        assert_eq!(fs::read_dir(&hub).unwrap().count(), 1);
        fs::remove_file(&target).unwrap();
        copy().unwrap();
        assert!(!source.exists());
        assert_eq!(fs::read(target).unwrap(), b"abcdef");
    }

    #[test]
    fn simultaneous_downloaders_share_the_hub_lock_across_stores() {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path().canonicalize().unwrap();
        let hub = base.join("hub");
        let request = example(&hub);
        let lock = hub
            .join(".locks")
            .join(FLUX.cache_repository)
            .join(format!("{}.lock", request.catalog.assets[0].blob));
        fs::create_dir_all(lock.parent().unwrap()).unwrap();
        let held = File::create(&lock).unwrap();
        held.lock().unwrap();
        let curl = base.join("curl-stub");
        stub(&curl, r#"echo x >> "$0.calls"; printf abcdef"#);
        let calls = base.join("curl-stub.calls");
        thread::scope(|s| {
            let run = |dir: &str| {
                request
                    .acquire_with(&base.join(dir), Some(&curl), |_| Ok(()))
                    .unwrap()
            };
            let one = s.spawn(move || run("one"));
            let two = s.spawn(move || run("two"));
            thread::sleep(Duration::from_millis(150));
            assert!(!calls.exists());
            drop(held);
            one.join().unwrap();
            two.join().unwrap();
        });
        assert_eq!(fs::read(calls).unwrap(), b"x\n");
        assert!(lock.exists());
        assert_eq!(request.plan(&base.join("three")).unwrap().cache_bytes, 6);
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
            .acquire_with(root, Some(&root.join("no-curl")), |_| Ok(()))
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
                || acquisition.acquire_with(&root, Some(&curl), |_| Ok(())),
            );
            assert_eq!(result.err().unwrap().code, ErrorCode::Cancelled);
        });
        sweep_unlocked(&base.join("hub"));
        assert_eq!(fs::read(&partial).unwrap(), b"abc");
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
                .acquire_with(&root, Some(&curl), |_| Ok(()))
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
        let lease = crate::ReadLease::open(&root).unwrap();
        acquisition
            .acquire_with(&root, Some(&curl), |_| Ok(()))
            .unwrap();
        assert_eq!(
            lease
                .partial_bytes(FLUX.model, FLUX.revision)
                .unwrap()
                .get(),
            0
        );
        assert!(!partial.exists());
        assert!(!root.join("models").exists());
        let blob = base
            .join("hub")
            .join(FLUX.cache_repository)
            .join("blobs/unused");
        let second = base.join("second-store");
        let plan = acquisition
            .acquire_with(&second, Some(&base.join("no-curl")), |_| Ok(()))
            .unwrap();
        assert_eq!(
            (
                plan.cache_bytes,
                plan.transfer_bytes,
                plan.required_free_bytes
            ),
            (6, 0, 0)
        );
        assert_eq!(fs::read(blob).unwrap(), b"abcdef");
    }
}

#[cfg(test)]
mod flux3_tests;

#[cfg(test)]
mod qwen_tests;
