#![forbid(unsafe_code)]

use std::{
    error::Error,
    fs::File,
    io::{self, Read},
    path::Path,
    process::{Command, ExitCode},
    time::{SystemTime, UNIX_EPOCH},
};

use resut_contracts::{
    BuildVariant, Positive, ReleasePurpose, RevisionRange, SemVer, json::decode_object,
};
use resut_release::{HighWater, METADATA_LIMIT, Policy, parse_version, verify};
use semver::Version;
use serde::{Deserialize, Serialize};

const USAGE: &str = "resut-release verify PIN MANIFEST SIGNATURE ARCHIVE POLICY \
                    [--fixture [--at UNIX_SECONDS [--os VERSION]]]";

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct LocalPolicy {
    variant: BuildVariant,
    version_min: SemVer,
    version_before: SemVer,
    cli: RevisionRange,
    ipc: RevisionRange,
    discovery: RevisionRange,
    allow_prerelease: bool,
    #[serde(deserialize_with = "Deserialize::deserialize")]
    high_water: Option<Installed>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Installed {
    version: SemVer,
    sequence: Positive,
}

fn read(path: &str, limit: usize) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)?
        .take(limit as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > limit {
        return Err(io::Error::other("metadata exceeds byte limit"));
    }
    Ok(bytes)
}

fn macos_version() -> Result<Version, Box<dyn Error>> {
    let output = Command::new("/usr/bin/sw_vers")
        .arg("-productVersion")
        .output()?;
    if !output.status.success() {
        return Err("cannot read macOS version".into());
    }
    let text = std::str::from_utf8(&output.stdout)?.trim();
    let version = match text.split('.').count() {
        1 => format!("{text}.0.0").parse()?,
        2 => format!("{text}.0").parse()?,
        3 => text.parse()?,
        _ => return Err("invalid macOS version".into()),
    };
    Ok(version)
}

fn run(args: &[String]) -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    if matches!(args.as_slice(), ["--help"] | ["-h"]) {
        println!("{USAGE}");
        return Ok(());
    }
    let [
        "verify",
        pin,
        manifest,
        signature,
        archive,
        policy,
        options @ ..,
    ] = args.as_slice()
    else {
        return Err(USAGE.into());
    };
    let (purpose, at, fixture_os) = match options {
        [] => (ReleasePurpose::Release, None, None),
        ["--fixture"] => (ReleasePurpose::Fixture, None, None),
        ["--fixture", "--at", seconds] => (ReleasePurpose::Fixture, Some(seconds.parse()?), None),
        ["--fixture", "--at", seconds, "--os", os] => (
            ReleasePurpose::Fixture,
            Some(seconds.parse()?),
            Some(os.parse()?),
        ),
        _ => return Err(USAGE.into()),
    };
    let now_unix = at.unwrap_or(SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs());
    let signature = match read(signature, 64) {
        Ok(bytes) => Some(bytes),
        Err(error) if error.kind() == io::ErrorKind::NotFound => None,
        Err(error) => return Err(error.into()),
    };
    let local: LocalPolicy = decode_object(&read(policy, METADATA_LIMIT)?)?;
    let version =
        |version: &SemVer| parse_version(version.as_str()).ok_or("invalid policy version");
    let high_water = match local.high_water {
        Some(installed) => Some(HighWater {
            version: version(&installed.version)?,
            sequence: installed.sequence.get(),
        }),
        None => None,
    };
    let os = match fixture_os {
        Some(version) => version,
        None if cfg!(target_os = "macos") => macos_version()?,
        None => Version::new(0, 0, 0),
    };
    let verified = verify(
        &read(manifest, METADATA_LIMIT)?,
        signature.as_deref(),
        &read(pin, METADATA_LIMIT)?,
        &Policy {
            purpose,
            now_unix,
            platform: std::env::consts::OS,
            architecture: if cfg!(target_arch = "aarch64") {
                "arm64"
            } else {
                std::env::consts::ARCH
            },
            os,
            variant: local.variant,
            version_min: version(&local.version_min)?,
            version_before: version(&local.version_before)?,
            cli: local.cli,
            ipc: local.ipc,
            discovery: local.discovery,
            allow_prerelease: local.allow_prerelease,
            high_water,
        },
        Path::new(archive),
    )?;
    serde_json::to_writer(
        io::stdout().lock(),
        &serde_json::json!({"manifest": verified.manifest, "archive": verified.archive}),
    )?;
    println!();
    Ok(())
}

fn main() -> ExitCode {
    match run(&std::env::args().skip(1).collect::<Vec<_>>()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("resut-release: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn release_mode_rejects_an_os_override() {
        let args = ["verify", "-", "-", "-", "-", "-", "--os", "27.0.0"].map(String::from);
        assert_eq!(run(&args).unwrap_err().to_string(), USAGE);
    }

    #[test]
    fn local_policy_requires_an_explicit_checkpoint() {
        let mut policy = serde_json::json!({
            "variant": "standard",
            "version_min": "0.1.0",
            "version_before": "0.2.0",
            "cli": {"min": 1, "max": 1},
            "ipc": {"min": 1, "max": 1},
            "discovery": {"min": 1, "max": 1},
            "allow_prerelease": false
        });
        assert!(decode_object::<LocalPolicy>(&serde_json::to_vec(&policy).unwrap()).is_err());
        policy["high_water"] = serde_json::Value::Null;
        assert!(decode_object::<LocalPolicy>(&serde_json::to_vec(&policy).unwrap()).is_ok());
    }
}
