use std::{fs, path::Path};

fn scan(path: &Path) {
    if path.is_dir() {
        for entry in fs::read_dir(path).unwrap() {
            scan(&entry.unwrap().path());
        }
    } else if path.extension().and_then(|ext| ext.to_str()) == Some("rs") {
        let source = fs::read_to_string(path).unwrap().to_ascii_lowercase();
        for forbidden in [
            "flux",
            "klein",
            "qwen",
            "z-image",
            "zimage",
            "resut_flux",
            "rotary",
            "bfloat16",
            "swiglu",
            "denoiser",
            "packed_latent",
            "rgb",
            "pixel",
        ] {
            assert!(
                !source.contains(forbidden),
                "{} contains {forbidden}",
                path.display()
            );
        }
    }
}

#[test]
fn shared_crates_do_not_own_model_math_or_image_representation() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    // The existing public generation/evidence contract carries request fields and
    // image metadata. The catalog belongs to the model-specific store.
    for name in ["contracts", "resut"] {
        let crate_dir = crates.join(name);
        scan(&crate_dir.join("src"));
        let manifest = fs::read_to_string(crate_dir.join("Cargo.toml")).unwrap();
        for forbidden in ["resut-flux", "mlx-rs", "mlx-sys", "tokenizers"] {
            assert!(
                !manifest.contains(forbidden),
                "{name} depends on {forbidden}"
            );
        }
    }
}

#[test]
fn daemon_transport_and_jobs_do_not_own_model_math() {
    // The backend assembly module maps the chosen typed service into the
    // worker. The rest of the daemon uses shared requests, progress and jobs.
    let daemon = Path::new(env!("CARGO_MANIFEST_DIR")).join("../daemon/src");
    for name in [
        "client.rs",
        "local.rs",
        "wire.rs",
        "lib.rs",
        "runtime/mod.rs",
        "runtime/jobs.rs",
        "runtime/store.rs",
        "runtime/host.rs",
        "runtime/sqlite.rs",
    ] {
        scan(&daemon.join(name));
    }
}
