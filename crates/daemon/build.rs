use sha2::{Digest, Sha256};
use std::{
    env, fs,
    process::{self, Command},
};

fn output(program: &str, args: &[&str]) -> String {
    let output = Command::new(program).args(args).output().unwrap();
    assert!(output.status.success(), "{program} {args:?}");
    String::from_utf8(output.stdout).unwrap().trim().to_owned()
}

fn main() {
    // An unpacked archive may be inside an unrelated Git checkout.
    let workspace_is_checkout = Command::new("git")
        .args(["-C", "../..", "rev-parse", "--show-prefix"])
        .output()
        .is_ok_and(|output| output.status.success() && output.stdout == b"\n");
    if !workspace_is_checkout {
        eprintln!(
            "Resut Engine requires a Git clone of the source; GitHub's generated source archives cannot be built."
        );
        process::exit(1);
    }

    // Resolve Git's files for both ordinary checkouts and linked worktrees.
    for name in ["HEAD", "refs", "index", "packed-refs"] {
        let path = output(
            "git",
            &["rev-parse", "--path-format=absolute", "--git-path", name],
        );
        println!("cargo:rerun-if-changed={path}");
    }
    for path in [
        "../../Cargo.lock",
        "../contracts",
        "../flux",
        "../flux3",
        "../qwen-image",
        "../model-mlx",
        "../model-mapped",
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
