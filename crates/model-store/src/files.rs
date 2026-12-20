use std::{
    ffi::OsStr,
    fs::{File, Permissions, TryLockError},
    io,
    os::unix::fs::PermissionsExt,
    path::{Component, Path},
    time::{Duration, Instant},
};

use resut_contracts::ErrorCode;
use rustix::{
    fs::{self, AtFlags, Dir, FileType, Mode, OFlags},
    io::Errno,
    process::geteuid,
};

use crate::{
    Failure, Result,
    catalog::{Asset, Bundle},
};

const DIRECTORY_FLAGS: OFlags = OFlags::RDONLY
    .union(OFlags::DIRECTORY)
    .union(OFlags::NOFOLLOW)
    .union(OFlags::CLOEXEC);
const READ_FLAGS: OFlags = OFlags::RDONLY
    .union(OFlags::NOFOLLOW)
    .union(OFlags::CLOEXEC)
    .union(OFlags::NONBLOCK);

pub(crate) struct Directory(File);

impl Directory {
    fn open(parent: &File, name: impl rustix::path::Arg) -> io::Result<Self> {
        Ok(Self(
            fs::openat(parent, name, DIRECTORY_FLAGS, Mode::empty())?.into(),
        ))
    }

    fn ensure(parent: &File, name: impl rustix::path::Arg + Copy) -> io::Result<Self> {
        match fs::mkdirat(parent, name, Mode::from_bits_truncate(0o700)) {
            Ok(()) => parent.sync_all()?,
            Err(Errno::EXIST) => {}
            Err(error) => return Err(error.into()),
        }
        Self::open(parent, name)
    }

    pub fn absolute(path: &Path, create: bool) -> Result<Option<Self>> {
        if path
            .to_str()
            .and_then(|path| resut_contracts::AbsolutePath::new(path.into()).ok())
            .is_none()
            || path
                .components()
                .any(|component| component == Component::ParentDir)
        {
            return Err(Failure::new(
                ErrorCode::UnsafePath,
                "expected an absolute UTF-8 path without parent traversal",
            ));
        }

        let mut current = Self(
            fs::open("/", DIRECTORY_FLAGS, Mode::empty())
                .map_err(|error| Failure::io("open filesystem root", error))?
                .into(),
        );
        for component in path.components() {
            if let Component::Normal(name) = component {
                let next = match Self::open(&current.0, name) {
                    Err(error) if create && error.kind() == io::ErrorKind::NotFound => {
                        Self::ensure(&current.0, name)
                    }
                    result => result,
                };
                match next {
                    Ok(directory) => current = directory,
                    Err(error) if error.kind() == io::ErrorKind::NotFound && !create => {
                        return Ok(None);
                    }
                    Err(error) => return Err(Failure::io("open absolute directory", error)),
                }
            }
        }
        Ok(Some(current))
    }

    pub fn hub_child(&self, name: &str) -> Result<Self> {
        Self::ensure(&self.0, name).map_err(|e| Failure::io("open Hugging Face cache directory", e))
    }

    pub fn hub_lock(&self, name: &str, deadline: Deadline) -> Result<File> {
        let flags =
            OFlags::RDWR | OFlags::CREATE | OFlags::CLOEXEC | OFlags::NOFOLLOW | OFlags::NONBLOCK;
        loop {
            deadline.check()?;
            let file: File = fs::openat(&self.0, name, flags, Mode::from_bits_truncate(0o600))
                .map_err(|e| Failure::io("open Hub blob lock", e))?
                .into();
            check_file(&file, false).map_err(|e| Failure::io("check Hub lock", e))?;
            match file.try_lock() {
                Ok(()) => {
                    // Some clients unlink their lock. Never proceed on a detached inode.
                    let held = fs::fstat(&file).map_err(|e| Failure::io("check Hub lock", e))?;
                    match fs::statat(&self.0, name, AtFlags::SYMLINK_NOFOLLOW) {
                        Ok(current)
                            if held.st_dev == current.st_dev && held.st_ino == current.st_ino =>
                        {
                            return Ok(file);
                        }
                        Ok(_) | Err(Errno::NOENT) => continue,
                        Err(e) => return Err(Failure::io("resolve Hub lock", e)),
                    }
                }
                Err(TryLockError::WouldBlock) => std::thread::sleep(Duration::from_millis(50)),
                Err(TryLockError::Error(e)) => return Err(Failure::io("acquire Hub blob lock", e)),
            }
        }
    }

    // The per-blob Hub lock serializes publishers across Engine stores.
    // Use a single reserved token so retry never needs a wildcard cleanup.
    fn copy_name(asset: &Asset) -> String {
        format!("{}.resutenginev1.incomplete", asset.blob)
    }

    pub fn discard_abandoned_copy(&self, asset: &Asset) -> Result<()> {
        let name = Self::copy_name(asset);
        match self.regular(&name, true) {
            Ok(_) => self.unlink(&name),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(Failure::io("check abandoned Engine copy", e).at(&asset.path)),
        }
    }

    pub fn publish_blob(
        &self,
        stage: &Self,
        name: &str,
        asset: &Asset,
        catalog: &crate::catalog::Catalog,
    ) -> Result<()> {
        match fs::renameat_with(
            &stage.0,
            name,
            &self.0,
            asset.blob.as_str(),
            fs::RenameFlags::NOREPLACE,
        ) {
            Ok(()) => {
                self.sync()?;
                stage.sync()
            }
            Err(Errno::XDEV) => self.copy_blob(stage, name, asset, catalog),
            Err(e) => Err(Failure::io("publish Hub blob without replacement", e)),
        }
    }

    pub fn copy_blob(
        &self,
        stage: &Self,
        name: &str,
        asset: &Asset,
        catalog: &crate::catalog::Catalog,
    ) -> Result<()> {
        // Only our exclusively created file is eligible for cleanup.
        let temporary = Self::copy_name(asset);
        let out = self.create(&temporary)?;
        let result = (|| {
            let mut input = stage.read(name)?;
            let deadline = Deadline::start();
            crate::safetensors::import(&mut input, &out, asset, catalog, deadline)?;
            out.sync_all()
                .map_err(|e| Failure::io("sync Hub blob", e))?;
            deadline.check()?;
            self.rename(&temporary, &asset.blob)
        })();
        if result.is_err() {
            let _ = self.unlink(&temporary);
        }
        result?;
        stage.unlink(name)
    }

    pub fn link_snapshot(&self, path: &str, target: &str) -> Result<()> {
        let mut parts = path.split('/').peekable();
        let mut parent = self;
        let mut child;
        while let Some(part) = parts.next() {
            if parts.peek().is_none() {
                fs::symlinkat(target, &parent.0, part)
                    .map_err(|e| Failure::io("publish Hub link without replacement", e).at(path))?;
                return parent.sync();
            }
            child = parent.hub_child(part)?;
            parent = &child;
        }
        unreachable!("nonempty catalog path")
    }

    pub fn require_private(&self) -> Result<()> {
        let stat =
            fs::fstat(&self.0).map_err(|error| Failure::io("check store directory", error))?;
        if stat.st_uid != geteuid().as_raw() || stat.st_mode & 0o7777 != 0o700 {
            return Err(Failure::new(
                ErrorCode::UnsafePath,
                "store directories must be owned by the effective user with mode 0700",
            ));
        }
        Ok(())
    }

    pub fn private_child(&self, name: &str) -> Result<Option<Self>> {
        match Self::open(&self.0, name) {
            Ok(directory) => {
                directory.require_private()?;
                Ok(Some(directory))
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(Failure::io(&format!("open {name} directory"), error)),
        }
    }

    pub fn ensure_private_child(&self, name: &str) -> Result<Self> {
        let directory = Self::ensure(&self.0, name)
            .map_err(|error| Failure::io(&format!("create {name} directory"), error))?;
        directory.require_private()?;
        Ok(directory)
    }

    fn regular(&self, name: &str, managed: bool) -> io::Result<File> {
        let file: File = fs::openat(&self.0, name, READ_FLAGS, Mode::empty())?.into();
        check_file(&file, managed)?;
        Ok(file)
    }

    fn resolve<T>(
        &self,
        path: &str,
        managed: bool,
        action: impl FnOnce(&Self, &str) -> io::Result<T>,
    ) -> io::Result<T> {
        if let Some((parent, name)) = path.rsplit_once('/') {
            let mut directory = Self(self.0.try_clone()?);
            // Logical asset paths are restricted by the pinned catalog.
            for component in parent.split('/') {
                directory = Self::open(&directory.0, component)?;
                if managed {
                    directory.require_private().map_err(io::Error::other)?;
                }
            }
            action(&directory, name)
        } else {
            action(self, path)
        }
    }

    pub fn read(&self, path: &str) -> Result<File> {
        self.resolve(path, true, |parent, name| parent.regular(name, true))
            .map_err(|error| asset_error(path, error))
    }

    pub fn create(&self, name: &str) -> Result<File> {
        let flags =
            OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL | OFlags::NOFOLLOW | OFlags::CLOEXEC;
        let file = fs::openat(&self.0, name, flags, Mode::from_bits_truncate(0o600))
            .map_err(|error| Failure::io(&format!("create {name}"), error))?;
        Ok(file.into())
    }

    pub fn asset_parent<'a>(&self, path: &'a str) -> Result<(Self, &'a str)> {
        let mut directory = Self(
            self.0
                .try_clone()
                .map_err(|error| Failure::io("open staging directory", error))?,
        );
        let name = if let Some((parent, name)) = path.rsplit_once('/') {
            for component in parent.split('/') {
                directory = directory.ensure_private_child(component)?;
            }
            name
        } else {
            path
        };
        Ok((directory, name))
    }

    pub fn create_asset(&self, path: &str) -> Result<(Self, File)> {
        let (parent, name) = self.asset_parent(path)?;
        let file = parent.create(name)?;
        Ok((parent, file))
    }

    pub fn clone_asset(&self, input: &File, name: &str) -> io::Result<File> {
        clone_file(input, &self.0, name)?;
        self.regular(name, false)
    }

    /// Only this private, unlinked inode may back a mapping of shared weights.
    pub fn anonymous_clone(&self, input: &File) -> Result<Option<File>> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        loop {
            let name = format!(
                ".load-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            );
            match clone_file(input, &self.0, &name) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) if clone_unavailable(&e) => return Ok(None),
                Err(e) => return Err(Failure::io("isolate cache shard", e)),
            }
            let file = self.regular(&name, false);
            fs::unlinkat(&self.0, name.as_str(), AtFlags::empty())
                .map_err(|e| Failure::io("unlink private clone", e))?;
            return file
                .map(Some)
                .map_err(|e| Failure::io("open private clone", e));
        }
    }

    pub fn seal(&self, file: &File, path: &str) -> Result<()> {
        file.set_permissions(Permissions::from_mode(0o400))
            .and_then(|()| file.sync_all())
            .map_err(|error| Failure::io(&format!("seal {path}"), error))?;
        self.sync()
    }

    pub fn sync(&self) -> Result<()> {
        self.0
            .sync_all()
            .map_err(|error| Failure::io("sync store directory", error))
    }

    pub fn rename(&self, source: &str, destination: &str) -> Result<()> {
        // A no-replace rename also protects a destination created by a process
        // that does not honor the store lock.
        fs::renameat_with(
            &self.0,
            source,
            &self.0,
            destination,
            fs::RenameFlags::NOREPLACE,
        )
        .map_err(|error| Failure::io(&format!("publish {destination}"), error))?;
        self.sync()
    }

    pub fn discard(&self, name: &str) -> Result<()> {
        if let Some(directory) = self.private_child(name)? {
            directory.empty()?;
            fs::unlinkat(&self.0, name, AtFlags::REMOVEDIR)
                .map_err(|error| Failure::io(&format!("remove {name} directory"), error))?;
            self.sync()?;
        }
        Ok(())
    }

    pub fn bytes(&self) -> Result<u64> {
        let mut total = 0;
        for entry in
            Dir::read_from(&self.0).map_err(|error| Failure::io("read size directory", error))?
        {
            let entry = entry.map_err(|error| Failure::io("read size entry", error))?;
            let name = entry.file_name();
            if matches!(name.to_bytes(), b"." | b".." | b"store.lock") {
                continue;
            }
            let stat = match fs::statat(&self.0, name, AtFlags::SYMLINK_NOFOLLOW) {
                Ok(stat) => stat,
                Err(Errno::NOENT) => continue,
                Err(error) => return Err(Failure::io("read size metadata", error)),
            };
            match FileType::from_raw_mode(stat.st_mode) {
                FileType::RegularFile => total += stat.st_size.max(0) as u64,
                FileType::Directory => match Self::open(&self.0, name) {
                    Ok(child) => {
                        child.require_private()?;
                        total += child.bytes()?;
                    }
                    Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                    Err(error) => return Err(Failure::io("open size directory", error)),
                },
                _ => {}
            }
        }
        Ok(total)
    }

    pub fn volume(&self) -> Result<crate::volume::Volume> {
        crate::volume::Volume::read(&self.0)
    }

    pub fn append(&self, name: &str) -> Result<File> {
        let flags = OFlags::WRONLY
            | OFlags::APPEND
            | OFlags::CREATE
            | OFlags::NOFOLLOW
            | OFlags::CLOEXEC
            | OFlags::NONBLOCK;
        let file: File = fs::openat(&self.0, name, flags, Mode::from_bits_truncate(0o600))
            .map_err(|error| asset_error(name, error.into()))?
            .into();
        check_file(&file, true).map_err(|error| asset_error(name, error))?;
        Ok(file)
    }

    pub fn unlink(&self, name: &str) -> Result<()> {
        match fs::unlinkat(&self.0, name, AtFlags::empty()) {
            Ok(()) | Err(Errno::NOENT) => self.sync(),
            Err(error) => Err(asset_error(name, error.into())),
        }
    }

    pub fn clear_assets(&self) -> Result<()> {
        self.discard("files")
    }

    fn empty(&self) -> Result<()> {
        let entries = Dir::read_from(&self.0)
            .map_err(|error| Failure::io("read cleanup directory", error))?;
        for entry in entries {
            let entry = entry.map_err(|error| Failure::io("read cleanup entry", error))?;
            let name = entry.file_name();
            if matches!(name.to_bytes(), b"." | b"..") {
                continue;
            }
            let stat = fs::statat(&self.0, name, AtFlags::SYMLINK_NOFOLLOW)
                .map_err(|error| Failure::io("check cleanup entry", error))?;
            let flags = if FileType::from_raw_mode(stat.st_mode) == FileType::Directory {
                let child = Self::open(&self.0, name)
                    .map_err(|error| Failure::io("open cleanup directory", error))?;
                child.require_private()?;
                child.empty()?;
                AtFlags::REMOVEDIR
            } else {
                // Unlink only the entry itself, including a corrupt symlink.
                AtFlags::empty()
            };
            fs::unlinkat(&self.0, name, flags)
                .map_err(|error| Failure::io("remove cleanup entry", error))?;
        }
        self.sync()
    }

    pub fn cache_file(&self, name: &str) -> io::Result<File> {
        let flags =
            OFlags::RDWR | OFlags::CREATE | OFlags::NOFOLLOW | OFlags::CLOEXEC | OFlags::NONBLOCK;
        let file: File = fs::openat(&self.0, name, flags, Mode::from_bits_truncate(0o600))?.into();
        check_file(&file, true)?;
        file.try_lock().map_err(io::Error::from)?;
        Ok(file)
    }

    pub fn shared_lock(&self) -> Result<File> {
        let file = match self.regular("store.lock", true) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => self.open_lock()?,
            Err(error) => return Err(Failure::io("open shared store lock", error)),
        };
        file.try_lock_shared().map_err(|error| match error {
            TryLockError::WouldBlock => Failure::new(
                ErrorCode::Unavailable,
                "a model mutation is in progress; retry daemon startup",
            ),
            TryLockError::Error(error) => Failure::io("acquire shared store lock", error),
        })?;
        Ok(file)
    }

    fn open_lock(&self) -> Result<File> {
        let flags =
            OFlags::RDWR | OFlags::CREATE | OFlags::NOFOLLOW | OFlags::CLOEXEC | OFlags::NONBLOCK;
        let file: File = fs::openat(
            &self.0,
            "store.lock",
            flags,
            Mode::from_bits_truncate(0o600),
        )
        .map_err(|error| Failure::io("open store lock", error))?
        .into();
        check_file(&file, true).map_err(|error| Failure::io("check store lock", error))?;
        Ok(file)
    }

    pub fn lock(&self, deadline: Deadline, mutate: bool) -> Result<File> {
        let file = if mutate {
            self.open_lock()?
        } else {
            match self.regular("store.lock", true) {
                Ok(file) => file,
                Err(error) if error.kind() == io::ErrorKind::NotFound => self.open_lock()?,
                Err(error) => return Err(Failure::io("open shared store lock", error)),
            }
        };
        loop {
            deadline.check()?;
            let result = if mutate {
                file.try_lock()
            } else {
                file.try_lock_shared()
            };
            match result {
                Ok(()) => return Ok(file),
                Err(TryLockError::WouldBlock) => {
                    if mutate && file.try_lock_shared().is_ok() {
                        return Err(Failure::new(
                            ErrorCode::Unavailable,
                            "model store is leased for reading; stop the daemon or retry after inspection",
                        ).resource("store_in_use"));
                    }
                    std::thread::sleep(Duration::from_millis(50));
                }
                Err(TryLockError::Error(error)) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(TryLockError::Error(error)) => {
                    return Err(Failure::io("lock model store", error));
                }
            }
        }
    }
}

#[cfg(target_os = "macos")]
fn clone_file(input: &File, parent: &File, name: &str) -> io::Result<()> {
    fs::fclonefileat(input, parent, name, fs::CloneFlags::NOOWNERCOPY)?;
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn clone_file(_: &File, _: &File, _: &str) -> io::Result<()> {
    Err(Errno::NOTSUP.into())
}

pub(crate) fn clone_unavailable(error: &io::Error) -> bool {
    matches!(
        error.raw_os_error(),
        Some(code) if [Errno::XDEV, Errno::NOTSUP, Errno::NOSYS]
            .iter().any(|errno| errno.raw_os_error() == code)
    )
}

fn check_file(file: &File, managed: bool) -> io::Result<()> {
    let stat = fs::fstat(file)?;
    if FileType::from_raw_mode(stat.st_mode) != FileType::RegularFile {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "expected a regular file",
        ));
    }
    if managed
        && (stat.st_uid != geteuid().as_raw()
            || !matches!(stat.st_mode & 0o7777, 0o400 | 0o600)
            || stat.st_nlink != 1)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "expected a private, independently owned store file",
        ));
    }
    Ok(())
}

pub(crate) fn asset_error(path: &str, error: io::Error) -> Failure {
    match error.kind() {
        io::ErrorKind::NotFound => Failure::integrity(path, "required file is missing"),
        io::ErrorKind::UnexpectedEof => Failure::integrity(path, "unexpected end of file"),
        io::ErrorKind::InvalidData => Failure::integrity(path, error),
        _ => Failure::io(&format!("read {path}"), error).at(path),
    }
}

pub(crate) struct Source {
    directory: Option<Directory>,
    blobs: Option<Directory>,
    xet_blobs: Option<Directory>,
}

impl Source {
    pub fn open(path: &Path, bundle: &Bundle) -> Result<Self> {
        let cache = path.parent().and_then(Path::parent).filter(|repo| {
            path.parent().and_then(Path::file_name) == Some(OsStr::new("snapshots"))
                && repo
                    .file_name()
                    .and_then(OsStr::to_str)
                    .is_some_and(|name| name.starts_with("models--"))
        });
        if let Some(repo) = cache
            && (path.file_name() != Some(OsStr::new(bundle.revision))
                || repo.file_name() != Some(OsStr::new(bundle.cache_repository)))
        {
            return Err(Failure::integrity(
                "directory",
                "cache repository or snapshot revision does not match the pinned bundle",
            ));
        }
        let directory = Directory::absolute(path, false)?
            .ok_or_else(|| Failure::new(ErrorCode::NotFound, "import directory is missing; supply the pinned local snapshot or a complete flat copy"))?;
        let blobs = if let Some(repo) = cache {
            Directory::absolute(&repo.join("blobs"), false)?
        } else {
            None
        };
        let xet_blobs = if let Some(hub) = cache.and_then(Path::parent) {
            Directory::absolute(&hub.join("blobs"), false)?
        } else {
            None
        };
        Ok(Self {
            directory: Some(directory),
            blobs,
            xet_blobs,
        })
    }

    pub fn cache(hub: &Path, bundle: &Bundle) -> Result<Self> {
        let open = |path: &Path| Directory::absolute(path, false).ok().flatten();
        let repo = hub.join(bundle.cache_repository);
        // A missing snapshot is distinct from an inaccessible one. The
        // optional blob directories need not exist for a flat snapshot.
        Ok(Self {
            directory: Directory::absolute(&repo.join("snapshots").join(bundle.revision), false)?,
            blobs: open(&repo.join("blobs")),
            xet_blobs: open(&hub.join("blobs")),
        })
    }

    pub fn read(&self, asset: &Asset) -> Result<File> {
        self.directory
            .as_ref()
            .ok_or_else(|| Failure::new(ErrorCode::NotFound, "cache snapshot is missing"))?
            .resolve(&asset.path, false, |directory, name| {
                let result = directory.regular(name, false);

                if !is_symlink_error(&result) || (self.blobs.is_none() && self.xet_blobs.is_none())
                {
                    return result;
                }

                // Match HF's symlink spelling, then open the pinned blob by name
                // under our held descriptor. Never follow the link itself.
                let prefix = format!(
                    "{}blobs/",
                    "../".repeat(2 + asset.path.matches('/').count())
                );
                let target = fs::readlinkat(&directory.0, name, Vec::new())?;
                let expected = format!("{prefix}{}", asset.blob);
                let shared = format!("../{prefix}{}", asset.blob);
                if let Some(blobs) = &self.xet_blobs {
                    if target.to_bytes() == shared.as_bytes() {
                        return blobs.regular(&asset.blob, false);
                    }
                    if let Some(xet) = &asset.xet {
                        let xet = xet.as_str();
                        let path = format!("{}/{xet}", &xet[..2]);
                        if target.to_bytes() == format!("../{prefix}{path}").as_bytes() {
                            return blobs.resolve(&path, false, |directory, name| {
                                directory.regular(name, false)
                            });
                        }
                    }
                }
                if target.to_bytes() != expected.as_bytes() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "snapshot link points to a different blob",
                    ));
                }
                self.repository_blob(asset)
            })
            .map_err(|error| asset_error(&asset.path, error))
    }

    pub(crate) fn repository_blob(&self, asset: &Asset) -> io::Result<File> {
        let blobs = self.blobs.as_ref().ok_or(io::ErrorKind::NotFound)?;
        let blob = blobs.regular(&asset.blob, false);
        if !is_symlink_error(&blob) {
            return blob;
        }
        let xet = asset
            .xet
            .as_ref()
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "unexpected link for a Git blob")
            })?
            .as_str();
        let xet_path = format!("{}/{xet}", &xet[..2]);
        let expected = format!("../../blobs/{xet_path}");
        let target = fs::readlinkat(&blobs.0, &asset.blob, Vec::new())?;
        if target.to_bytes() != expected.as_bytes() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "blob link points to a different Xet object",
            ));
        }
        let xet_blobs = self.xet_blobs.as_ref().ok_or(io::ErrorKind::NotFound)?;
        xet_blobs.resolve(&xet_path, false, |directory, name| {
            directory.regular(name, false)
        })
    }
}

fn is_symlink_error(result: &io::Result<File>) -> bool {
    result.as_ref().err().and_then(io::Error::raw_os_error) == Some(Errno::LOOP.raw_os_error())
}

#[derive(Clone, Copy)]
pub(crate) struct Deadline(Instant);

impl Deadline {
    pub fn start() -> Self {
        Self(Instant::now() + Duration::from_secs(30 * 60))
    }

    pub fn check(self) -> Result<()> {
        crate::progress::check()?;
        if Instant::now() >= self.0 {
            return Err(Failure::new(
                ErrorCode::DeadlineExceeded,
                "model operation exceeded 30 minutes",
            ));
        }
        Ok(())
    }
}
