use serde::{Deserialize, Deserializer, Serialize};

use crate::{
    BuildIdentity, Count, GitHash, Identifier, InterfaceRevision, ModelId, Positive,
    ReleasePublicKey, Revision1, SemVer, Sha256,
};

/// Release metadata is authenticated as exact wire bytes before policy evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ReleaseManifest {
    pub manifest_revision: Revision1,
    pub purpose: ReleasePurpose,
    pub key_id: Identifier,
    pub repository: ModelId,
    pub product: Identifier,
    pub version: SemVer,
    pub tag: Identifier,
    pub commit: GitHash,
    pub platform: Identifier,
    pub architecture: Identifier,
    pub minimum_os: SemVer,
    pub cli_revision: InterfaceRevision,
    pub ipc_revision: InterfaceRevision,
    pub discovery_revision: InterfaceRevision,
    pub prerelease: bool,
    pub sequence: Positive,
    pub issued_unix: Count,
    pub expires_unix: Positive,
    #[cfg_attr(any(test, feature = "schema"), schemars(length(min = 1, max = 4)))]
    #[serde(deserialize_with = "archive_list")]
    pub archives: Vec<ReleaseArchive>,
}

fn archive_list<'de, D: Deserializer<'de>>(input: D) -> Result<Vec<ReleaseArchive>, D::Error> {
    let archives = Vec::<ReleaseArchive>::deserialize(input)?;
    if !(1..=4).contains(&archives.len()) {
        return Err(serde::de::Error::custom(
            "expected one to four release archives",
        ));
    }
    Ok(archives)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ReleasePurpose {
    Release,
    Fixture,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ReleaseArchive {
    pub filename: Identifier,
    pub size: Positive,
    pub sha256: Sha256,
    pub cli_build: BuildIdentity,
    pub daemon_sha256: Sha256,
    pub mcp_sha256: Option<Sha256>,
}

/// A local pin with an issuance window and sequence floor, provisioned
/// independently of the offered release assets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ReleaseKey {
    pub key_revision: Revision1,
    pub purpose: ReleasePurpose,
    pub key_id: Identifier,
    pub public_key_base64: ReleasePublicKey,
    pub valid_from_unix: Count,
    pub valid_until_unix: Positive,
    pub first_sequence: Positive,
}
