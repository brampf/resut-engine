//! Offline verification of Resut Engine release metadata and one selected archive.
#![forbid(unsafe_code)]

use std::{
    fmt,
    fs::File,
    io::{Read, Seek},
    path::Path,
};

use base64::{Engine as _, engine::general_purpose::STANDARD};
use ed25519_dalek::{Signature, VerifyingKey};
use resut_contracts::{
    BuildVariant, Feature, ReleaseArchive, ReleaseKey, ReleaseManifest, ReleasePurpose,
    RevisionRange, json::decode_object,
};
use rustix::fs::{Mode, OFlags, open};
use semver::Version;
use sha2::{Digest, Sha256};

pub const REPOSITORY: &str = "brampf/resut-engine";
pub const PRODUCT: &str = "resut-engine";
pub const TARGET: &str = "aarch64-apple-darwin";
pub const METADATA_LIMIT: usize = 64 * 1024;
const MAX_VALIDITY_SECONDS: u64 = 30 * 24 * 60 * 60;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HighWater {
    pub version: Version,
    pub sequence: u64,
}

/// All inputs come from the verifier's environment or its existing local policy.
pub struct Policy<'a> {
    pub purpose: ReleasePurpose,
    pub now_unix: u64,
    pub platform: &'a str,
    pub architecture: &'a str,
    pub os: Version,
    pub variant: BuildVariant,
    pub version_min: Version,
    pub version_before: Version,
    pub cli: RevisionRange,
    pub ipc: RevisionRange,
    pub discovery: RevisionRange,
    pub allow_prerelease: bool,
    pub high_water: Option<HighWater>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rejection {
    MissingSignature,
    InvalidSignature,
    InvalidKey,
    InvalidManifest,
    WrongPurpose,
    WrongRepository,
    WrongProduct,
    UnsupportedPlatform,
    UnsupportedOs,
    IncompatibleVersion,
    IncompatibleCli,
    IncompatibleIpc,
    IncompatibleDiscovery,
    WrongVariant,
    PrereleaseDisabled,
    Downgrade,
    Replay,
    Stale,
    WrongFilename,
    ArchiveIo,
    SizeMismatch,
    DigestMismatch,
}

impl fmt::Display for Rejection {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for Rejection {}

/// The caller may use the same open archive handle, positioned at zero.
/// Keep the archive in private staging to protect its bytes through extraction.
#[derive(Debug)]
pub struct VerifiedArchive {
    pub manifest: ReleaseManifest,
    pub archive: ReleaseArchive,
    pub file: File,
}

pub fn variant_name(variant: BuildVariant) -> &'static str {
    match variant {
        BuildVariant::Minimal => "minimal",
        BuildVariant::Standard => "standard",
        BuildVariant::Observable => "observable",
        BuildVariant::Research => "research",
    }
}

pub fn archive_filename(version: &str, variant: BuildVariant) -> String {
    format!(
        "{PRODUCT}-{version}-macos-arm64-{}.tar.gz",
        variant_name(variant)
    )
}

pub fn collector_features(variant: BuildVariant) -> &'static [Feature] {
    use Feature::{Diagnostics, Profiling, Telemetry};
    match variant {
        BuildVariant::Minimal => &[],
        BuildVariant::Standard => &[Telemetry],
        BuildVariant::Observable => &[Telemetry, Profiling],
        BuildVariant::Research => &[Telemetry, Profiling, Diagnostics],
    }
}

pub fn includes_mcp(variant: BuildVariant) -> bool {
    matches!(variant, BuildVariant::Observable | BuildVariant::Research)
}

pub fn parse_version(text: &str) -> Option<Version> {
    Version::parse(text)
        .ok()
        .filter(|version| version.build.is_empty())
}

fn authenticate(
    wire: &[u8],
    signature: Option<&[u8]>,
    pin: &[u8],
    purpose: ReleasePurpose,
) -> Result<(ReleaseManifest, ReleaseKey), Rejection> {
    let signature = signature.ok_or(Rejection::MissingSignature)?;
    let signature = Signature::from_slice(signature).map_err(|_| Rejection::InvalidSignature)?;
    if wire.len() > METADATA_LIMIT {
        return Err(Rejection::InvalidManifest);
    }
    if pin.len() > METADATA_LIMIT {
        return Err(Rejection::InvalidKey);
    }
    let pin: ReleaseKey = decode_object(pin).map_err(|_| Rejection::InvalidKey)?;
    let raw: [u8; 32] = STANDARD
        .decode(pin.public_key_base64.as_str())
        .ok()
        .and_then(|bytes| bytes.try_into().ok())
        .filter(|raw| STANDARD.encode(raw) == pin.public_key_base64.as_str())
        .ok_or(Rejection::InvalidKey)?;
    if pin.purpose != purpose
        || (purpose == ReleasePurpose::Release && fixture_key(&raw))
        || pin.valid_until_unix.get() <= pin.valid_from_unix.get()
    {
        return Err(Rejection::InvalidKey);
    }
    let key = VerifyingKey::from_bytes(&raw).map_err(|_| Rejection::InvalidKey)?;
    key.verify_strict(wire, &signature)
        .map_err(|_| Rejection::InvalidSignature)?;
    let manifest: ReleaseManifest = decode_object(wire).map_err(|_| Rejection::InvalidManifest)?;
    if manifest.key_id != pin.key_id {
        return Err(Rejection::InvalidKey);
    }
    if manifest.purpose != purpose {
        return Err(Rejection::WrongPurpose);
    }
    Ok((manifest, pin))
}

fn fixture_key(raw: &[u8; 32]) -> bool {
    // These public keys have intentionally public private counterparts.
    matches!(
        STANDARD.encode(raw).as_str(),
        "/uU10uhrNKpcsNFycx08VzddVm6ZRSep/gKNWxV41nY="
            | "hp4iK3aah6M9sBswsc1zwwCi5Je6wr4bd1WMMOKRO8g="
    )
}

fn select<'a>(
    manifest: &'a ReleaseManifest,
    pin: &ReleaseKey,
    policy: &Policy<'_>,
) -> Result<&'a ReleaseArchive, Rejection> {
    if manifest.repository.as_str() != REPOSITORY {
        return Err(Rejection::WrongRepository);
    }
    if manifest.product.as_str() != PRODUCT {
        return Err(Rejection::WrongProduct);
    }
    if manifest.platform.as_str() != "macos"
        || manifest.architecture.as_str() != "arm64"
        || manifest.platform.as_str() != policy.platform
        || manifest.architecture.as_str() != policy.architecture
    {
        return Err(Rejection::UnsupportedPlatform);
    }
    let min_os = parse_version(manifest.minimum_os.as_str())
        .filter(|version| version.pre.is_empty())
        .ok_or(Rejection::InvalidManifest)?;
    if policy.os < min_os {
        return Err(Rejection::UnsupportedOs);
    }
    let version = parse_version(manifest.version.as_str()).ok_or(Rejection::InvalidManifest)?;
    if manifest.tag.as_str() != format!("v{version}")
        || manifest.prerelease == version.pre.is_empty()
    {
        return Err(Rejection::InvalidManifest);
    }
    if manifest.prerelease && !policy.allow_prerelease {
        return Err(Rejection::PrereleaseDisabled);
    }
    if version < policy.version_min || version >= policy.version_before {
        return Err(Rejection::IncompatibleVersion);
    }
    if policy.cli.select(&[manifest.cli_revision]).is_none() {
        return Err(Rejection::IncompatibleCli);
    }
    if policy.ipc.select(&[manifest.ipc_revision]).is_none() {
        return Err(Rejection::IncompatibleIpc);
    }
    if policy
        .discovery
        .select(&[manifest.discovery_revision])
        .is_none()
    {
        return Err(Rejection::IncompatibleDiscovery);
    }
    let issued = manifest.issued_unix.get();
    let expires = manifest.expires_unix.get();
    let sequence = manifest.sequence.get();
    if issued < pin.valid_from_unix.get()
        || expires > pin.valid_until_unix.get()
        || sequence < pin.first_sequence.get()
    {
        return Err(Rejection::InvalidKey);
    }
    if !(issued..expires).contains(&policy.now_unix) || expires - issued > MAX_VALIDITY_SECONDS {
        return Err(Rejection::Stale);
    }
    if let Some(previous) = &policy.high_water {
        if version < previous.version {
            return Err(Rejection::Downgrade);
        }
        if sequence <= previous.sequence || version == previous.version {
            return Err(Rejection::Replay);
        }
    }

    let mut variants = Vec::new();
    if policy.purpose == ReleasePurpose::Release && manifest.archives.len() != 4 {
        return Err(Rejection::InvalidManifest);
    }
    let mut selected = None;
    for archive in &manifest.archives {
        let build = &archive.cli_build;
        let variant = build.variant;
        if variants.contains(&variant)
            || archive.filename.as_str() != archive_filename(manifest.version.as_str(), variant)
            || build.engine_version != manifest.version
            || build.git_commit != manifest.commit
            || build.target.as_str() != TARGET
            || build.profile.as_str() != "release"
            || build.dirty
            || build.features != collector_features(variant)
            || archive.mcp_sha256.is_some() != includes_mcp(variant)
        {
            return Err(Rejection::InvalidManifest);
        }
        variants.push(variant);
        if variant == policy.variant {
            selected = Some(archive);
        }
    }
    selected.ok_or(Rejection::WrongVariant)
}

/// Authenticates exact manifest bytes, applies local policy, and hashes the
/// selected archive. No extraction, execution, or local state mutation occurs.
pub fn verify(
    wire: &[u8],
    signature: Option<&[u8]>,
    pin: &[u8],
    policy: &Policy<'_>,
    path: &Path,
) -> Result<VerifiedArchive, Rejection> {
    let (manifest, pin) = authenticate(wire, signature, pin, policy.purpose)?;
    let archive = select(&manifest, &pin, policy)?.clone();
    if path.file_name().and_then(|name| name.to_str()) != Some(archive.filename.as_str()) {
        return Err(Rejection::WrongFilename);
    }
    let mut file = File::from(
        open(
            path,
            OFlags::RDONLY | OFlags::CLOEXEC | OFlags::NOFOLLOW | OFlags::NONBLOCK,
            Mode::empty(),
        )
        .map_err(|_| Rejection::ArchiveIo)?,
    );
    let metadata = file.metadata().map_err(|_| Rejection::ArchiveIo)?;
    if !metadata.is_file() {
        return Err(Rejection::ArchiveIo);
    }
    if metadata.len() != archive.size.get() {
        return Err(Rejection::SizeMismatch);
    }
    let mut digest = Sha256::new();
    let limit = archive.size.get() + 1;
    let mut body = (&mut file).take(limit);
    let mut buffer = vec![0; 64 * 1024];
    loop {
        let count = body.read(&mut buffer).map_err(|_| Rejection::ArchiveIo)?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    if limit - body.limit() != archive.size.get() {
        return Err(Rejection::SizeMismatch);
    }
    let hex: String = digest
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    if hex != archive.sha256.as_str() {
        return Err(Rejection::DigestMismatch);
    }
    file.rewind().map_err(|_| Rejection::ArchiveIo)?;
    Ok(VerifiedArchive {
        manifest,
        archive,
        file,
    })
}
