use std::{fs, io::Read, path::Path};

use resut_contracts::{BuildVariant, ReleasePurpose, RevisionRange};
use resut_release::{HighWater, Policy, Rejection, verify};
use semver::Version;
use serde::Deserialize;

#[derive(Deserialize)]
struct Case {
    label: String,
    expected: String,
    pin: String,
    manifest: String,
    signature: Option<String>,
    archive: String,
    now_unix: u64,
    production: bool,
    policy: LocalPolicy,
}

#[derive(Deserialize)]
struct LocalPolicy {
    variant: BuildVariant,
    version_min: String,
    version_before: String,
    cli: RevisionRange,
    ipc: RevisionRange,
    discovery: RevisionRange,
    allow_prerelease: bool,
    high_water: Option<Installed>,
}

#[derive(Deserialize)]
struct Installed {
    version: String,
    sequence: u64,
}

#[test]
fn signed_fixture_cases_have_the_documented_outcomes() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../schemas/fixtures/release");
    let cases: Vec<Case> =
        serde_json::from_slice(&fs::read(dir.join("cases.json")).unwrap()).unwrap();
    let mut labels = std::collections::BTreeSet::new();
    for case in cases {
        assert!(labels.insert(case.label.clone()), "duplicate fixture label");
        let signature = case.signature.map(|name| fs::read(dir.join(name)).unwrap());
        let policy = Policy {
            purpose: if case.production {
                ReleasePurpose::Release
            } else {
                ReleasePurpose::Fixture
            },
            now_unix: case.now_unix,
            platform: "macos",
            architecture: "arm64",
            os: Version::new(27, 0, 0),
            variant: case.policy.variant,
            version_min: case.policy.version_min.parse().unwrap(),
            version_before: case.policy.version_before.parse().unwrap(),
            cli: case.policy.cli,
            ipc: case.policy.ipc,
            discovery: case.policy.discovery,
            allow_prerelease: case.policy.allow_prerelease,
            high_water: case.policy.high_water.map(|previous| HighWater {
                version: previous.version.parse().unwrap(),
                sequence: previous.sequence,
            }),
        };
        let manifest = fs::read(dir.join(case.manifest)).unwrap();
        let pin = fs::read(dir.join(case.pin)).unwrap();
        let archive = dir.join(case.archive);
        let result = verify(&manifest, signature.as_deref(), &pin, &policy, &archive);
        match result {
            Ok(mut verified) => {
                assert_eq!(case.expected, "ok", "{}", case.label);
                let mut magic = [0; 2];
                verified.file.read_exact(&mut magic).unwrap();
                assert_eq!(magic, [0x1f, 0x8b], "returned archive rewound");
                assert_eq!(
                    verify(
                        &manifest,
                        signature.as_deref(),
                        &pin,
                        &policy,
                        &archive.with_extension("other")
                    )
                    .unwrap_err(),
                    Rejection::WrongFilename
                );
                let mut changed = manifest.clone();
                changed.extend(b"\n");
                assert_eq!(
                    verify(&changed, signature.as_deref(), &pin, &policy, &archive).unwrap_err(),
                    Rejection::InvalidSignature
                );
            }
            Err(error) => assert_eq!(error.to_string(), case.expected, "{}", case.label),
        }
    }
}
