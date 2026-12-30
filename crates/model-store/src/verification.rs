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
    catalog::Catalog,
    files::{Directory, asset_error},
};

pub(crate) struct Cache<'a> {
    pub root: &'a Path,
    pub store: &'a Path,
    pub rehash: bool,
    pub hub: Option<&'a Path>,
}

impl Cache<'_> {
    pub fn check_roots(&self) -> Result<()> {
        if let Some(hub) = self.hub
            && [self.root, self.store]
                .iter()
                .any(|root| root.starts_with(hub) || hub.starts_with(root))
        {
            return Err(Failure::new(
                resut_contracts::ErrorCode::UnsafePath,
                "Engine data and model roots must be separate from the shared Hugging Face cache",
            ));
        }
        Ok(())
    }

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

pub(crate) fn hash_stable<T>(
    before: [u8; 32],
    mut snapshot: impl FnMut(bool) -> Result<(T, [u8; 32])>,
) -> Result<(T, [u8; 32])> {
    let first = snapshot(true)?;
    if first.1 == before {
        return Ok(first);
    }
    // APFS can update a file's ctime after a clone sibling is deleted.
    let (_, fresh) = snapshot(false)?;
    let second = snapshot(true)?;
    if second.1 != fresh {
        return Err(Failure::integrity(
            "manifest.json",
            "store changed during verification",
        ));
    }
    Ok(second)
}

pub(crate) fn fingerprint(
    entry: &Directory,
    catalog: &Catalog,
    manifest: &ModelManifest,
) -> Result<[u8; 32]> {
    let mut hash = Sha256::new();
    let metadata =
        serde_json::to_vec(manifest).map_err(|error| Failure::integrity("manifest.json", error))?;
    hash.update(metadata);
    let mut paths = vec!["manifest.json".to_owned()];
    let bf16 = crate::store::conversion_dir(entry, resut_contracts::DType::Bf16)?;
    if entry.private_child("original")?.is_some() {
        paths.extend(
            manifest
                .files
                .iter()
                .map(|file| file.path.as_str().to_owned()),
        );
    } else if bf16.is_some() {
        paths.extend(
            catalog
                .runtime_assets()
                .map(|asset| format!("runtime/{}", asset.path)),
        );
    }
    if let Some(name) = bf16 {
        let path = format!("{name}/manifest.json");
        let manifest = crate::store::read_manifest(entry, &path)?;
        paths.push(path);
        paths.extend(manifest.conversion.iter().flat_map(|conversion| {
            conversion
                .files
                .iter()
                .map(|file| file.path.as_str().to_owned())
        }));
    }
    for path in &paths {
        hash.update(path);
        let metadata = entry
            .read(path)?
            .metadata()
            .map_err(|error| asset_error(path, error))?;
        hash.update(identity(&metadata));
    }
    Ok(hash.finalize().into())
}

pub(crate) type Identity = [u8; 64];

pub(crate) fn identity(metadata: &std::fs::Metadata) -> Identity {
    let components = [
        metadata.dev(),
        metadata.ino(),
        metadata.size(),
        metadata.mtime() as u64,
        metadata.mtime_nsec() as u64,
        metadata.ctime() as u64,
        metadata.ctime_nsec() as u64,
        u64::from(metadata.mode()),
    ];
    let mut bytes = [0; 64];
    for (chunk, component) in bytes.as_chunks_mut::<8>().0.iter_mut().zip(components) {
        chunk.copy_from_slice(&component.to_le_bytes());
    }
    bytes
}

pub(crate) fn file_identity(file: &File, path: &str) -> Result<Identity> {
    Ok(identity(
        &file.metadata().map_err(|e| asset_error(path, e))?,
    ))
}

pub(crate) fn shared_change(path: &str) -> Failure {
    Failure::integrity(path, "shared file changed while loading")
}

/// Keep the full receipt identity. A ctime-only mismatch gets one hash of
/// the descriptor supplying the weights, bounded by the new source identity.
pub(crate) fn refresh_shared_identity(
    source: &File,
    path: &str,
    expected: Identity,
    rehash: impl FnOnce() -> Result<()>,
) -> Result<Identity> {
    let current = file_identity(source, path)?;
    if current == expected {
        return Ok(current);
    }
    // The fingerprint encodes ctime seconds and nanoseconds at bytes 40..56.
    if current[..40] != expected[..40] || current[56..] != expected[56..] {
        return Err(shared_change(path));
    }
    rehash()?;
    if file_identity(source, path)? != current {
        return Err(shared_change(path));
    }
    Ok(current)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn shared_identity_fast_path_and_second_change() {
        use crate::{files::Deadline, safetensors};
        let mut file = tempfile::tempfile().unwrap();
        let path = "shard";
        let bytes = b"pinned bytes";
        file.write_all(bytes).unwrap();
        let expected = file_identity(&file, path).unwrap();
        assert_eq!(
            refresh_shared_identity(&file, path, expected, || panic!(
                "unchanged shard was hashed"
            ))
            .unwrap(),
            expected,
        );

        // Inject a stale ctime, then change mode inside the rehash fence.
        let mut stale = expected;
        stale[40] ^= 1;
        let hash = safetensors::finish_hash(Sha256::new_with_prefix(bytes));
        let error = refresh_shared_identity(&file, path, stale, || {
            file.set_permissions(std::fs::Permissions::from_mode(0o400))
                .unwrap();
            safetensors::rehash_shared(&file, path, bytes.len() as u64, &hash, Deadline::start())
        })
        .unwrap_err();
        assert_eq!(error.code, resut_contracts::ErrorCode::IntegrityFailed);
        assert!(error.message.contains("shared file changed"));
    }

    #[test]
    fn retries_with_a_fresh_fingerprint_and_refuses_a_second_change() {
        for last in [3, 4] {
            let mut snapshots = [(true, 2), (false, 3), (true, last)].into_iter();
            let result = hash_stable([1; 32], |rehash| {
                let (expected, fingerprint) = snapshots.next().unwrap();
                assert_eq!(rehash, expected);
                Ok((fingerprint, [fingerprint; 32]))
            });
            assert!(snapshots.next().is_none());
            if last == 3 {
                assert_eq!(result.unwrap(), (3, [3; 32]));
            } else {
                let error = result.unwrap_err().structured();
                assert_eq!(error.code, resut_contracts::ErrorCode::IntegrityFailed);
                assert!(
                    error
                        .message
                        .as_str()
                        .contains("store changed during verification")
                );
            }
        }
    }
}
