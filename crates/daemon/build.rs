use sha2::{Digest, Sha256};
use std::{env, fs, process::Command};

fn output(program: &str, args: &[&str]) -> String {
    let output = Command::new(program).args(args).output().unwrap();
    assert!(output.status.success(), "{program} {args:?}");
    String::from_utf8(output.stdout).unwrap().trim().to_owned()
}

fn main() {
    // Metadata also changes when tracked source or an untracked input changes.
    for path in [
        "../../.git/HEAD",
        "../../.git/refs",
        "../../.git/index",
        "../../Cargo.lock",
        "../contracts",
        "../flux",
        "../model-mlx",
        "../model-store",
        "../resut",
        "../z-image",
        "src",
        "Cargo.toml",
        "build.rs",
    ] {
        println!("cargo:rerun-if-changed={path}");
    }
    let lock_hash = Sha256::digest(fs::read("../../Cargo.lock").unwrap())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    let status = output("git", &["--no-optional-locks", "status", "--porcelain"]);
    for (key, value) in [
        ("COMMIT", output("git", &["rev-parse", "HEAD"])),
        ("DIRTY", (!status.is_empty()).to_string()),
        ("LOCK", lock_hash),
        (
            "COMPILER",
            output(&env::var("RUSTC").unwrap(), &["--version"]),
        ),
        ("TARGET", env::var("TARGET").unwrap()),
        ("PROFILE", env::var("PROFILE").unwrap()),
        (
            "FLAGS",
            env::var("CARGO_ENCODED_RUSTFLAGS")
                .unwrap_or_default()
                .split('\x1f')
                .map(|flag| {
                    if let Some((_, mapped)) = flag
                        .strip_prefix("--remap-path-prefix=")
                        .and_then(|value| value.rsplit_once('='))
                    {
                        format!("--remap-path-prefix=<build-input>={mapped}")
                    } else {
                        flag.to_owned()
                    }
                })
                .collect::<Vec<_>>()
                .join("\t"),
        ),
    ] {
        println!("cargo:rustc-env=RESUT_BUILD_{key}={value}");
    }
}
