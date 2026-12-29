// Each test binary uses only the helpers for its own cache operations.
#![allow(dead_code)]

use std::{
    env, fs,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
};

use resut_model_store::{Bundle, CacheInfo, CachedWeights, ReadLease};

pub fn private_root(repo: &Path) -> tempfile::TempDir {
    let build = repo.join("build");
    fs::create_dir_all(&build).unwrap();
    tempfile::Builder::new()
        .prefix("model-cache-")
        .permissions(fs::Permissions::from_mode(0o700))
        .tempdir_in(build.canonicalize().unwrap())
        .unwrap()
}

pub fn require<T, E: std::fmt::Display>(bundle: &Bundle, result: Result<T, E>) -> T {
    result.unwrap_or_else(|error| {
        panic!(
            "Hugging Face cache for {} at {}: {error}",
            bundle.model, bundle.revision
        )
    })
}

pub fn verify(store: &Path, receipts: &Path, bundle: &Bundle) -> CacheInfo {
    let lease = require(bundle, ReadLease::configured(store, receipts));
    require(
        bundle,
        lease.cache_info(bundle.model, bundle.revision, true, None),
    )
}

pub fn weights(store: &Path, bundle: &Bundle) -> CachedWeights {
    let lease = require(
        bundle,
        ReadLease::configured(store, &store.join("receipts")),
    );
    require(
        bundle,
        lease.verify_precision(bundle.model, bundle.revision, None),
    )
    .unwrap_or_else(|| {
        panic!(
            "expected cache weights for {} at {}",
            bundle.model, bundle.revision
        )
    })
}

// Tests that need filenames use the verified snapshot's pinned paths.
// Keep the Hub root precedence in sync with model-store's cache_root.
pub fn snapshot(bundle: &Bundle) -> PathBuf {
    let nonempty = |name| env::var_os(name).filter(|value| !value.is_empty());
    let hub = nonempty("HF_HUB_CACHE")
        .map(PathBuf::from)
        .or_else(|| nonempty("HF_HOME").map(|home| PathBuf::from(home).join("hub")))
        .or_else(|| {
            env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache/huggingface/hub"))
        })
        .unwrap_or_else(|| {
            panic!(
                "no Hugging Face cache configured for {} at {}",
                bundle.model, bundle.revision
            )
        });
    hub.join(format!("models--{}", bundle.model.replace('/', "--")))
        .join("snapshots")
        .join(bundle.revision)
}
