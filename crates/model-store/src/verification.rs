use std::{
    fs::File,
    io::{Read, Seek, Write},
    os::unix::{ffi::OsStrExt, fs::MetadataExt},
    path::Path,
};

use resut_contracts::ModelManifest;
use sha2::{Digest, Sha256};

use crate::{
    Failure, Result,
    files::{Directory, asset_error},
};

pub(crate) struct Cache<'a> {
    pub root: &'a Path,
    pub store: &'a Path,
    pub rehash: bool,
}

impl Cache<'_> {
    pub fn open(&self, pipeline: &str) -> Option<File> {
        let root = Directory::absolute(self.root, true).ok()??;
        root.require_private().ok()?;
        let cache = root.ensure_private_child("model-verification").ok()?;
        let store: String = Sha256::digest(self.store.as_os_str().as_bytes())
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        cache.cache_file(&format!("v1-{pipeline}-{store}")).ok()
    }
}

pub(crate) fn matches(file: &mut File, fingerprint: &[u8; 32]) -> bool {
    let mut previous = [0; 32];
    file.metadata().is_ok_and(|metadata| metadata.len() == 32)
        && file.read_exact(&mut previous).is_ok()
        && &previous == fingerprint
}

pub(crate) fn record(file: &mut File, fingerprint: &[u8; 32]) {
    // All readers take the same exclusive lock. An interrupted or unreadable
    // record causes another verification, and the store is never written here.
    let _ = file
        .rewind()
        .and_then(|()| file.set_len(0))
        .and_then(|()| file.write_all(fingerprint));
}

pub(crate) fn fingerprint(entry: &Directory, manifest: &ModelManifest) -> Result<[u8; 32]> {
    let mut hash = Sha256::new();
    let metadata =
        serde_json::to_vec(manifest).map_err(|error| Failure::integrity("manifest.json", error))?;
    hash.update(metadata);
    for path in std::iter::once("manifest.json")
        .chain(manifest.files.iter().map(|file| file.path.as_str()))
        .chain(manifest.conversion.iter().flat_map(|conversion| {
            std::iter::once("converted/manifest.json")
                .chain(conversion.files.iter().map(|file| file.path.as_str()))
        }))
    {
        let metadata = entry
            .read(path)?
            .metadata()
            .map_err(|error| asset_error(path, error))?;
        for component in [
            metadata.dev(),
            metadata.ino(),
            metadata.size(),
            metadata.mtime() as u64,
            metadata.mtime_nsec() as u64,
            metadata.ctime() as u64,
            metadata.ctime_nsec() as u64,
            u64::from(metadata.mode()),
        ] {
            hash.update(component.to_le_bytes());
        }
    }
    Ok(hash.finalize().into())
}
