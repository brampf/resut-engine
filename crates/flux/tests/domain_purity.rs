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
            "resut_z_image",
            "resut_model_mlx",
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
        for forbidden in [
            "resut-flux",
            "resut-z-image",
            "resut-model-mlx",
            "mlx-rs",
            "mlx-sys",
            "tokenizers",
        ] {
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
        "runtime/admission.rs",
        "runtime/jobs.rs",
        "runtime/store.rs",
        "runtime/host.rs",
        "runtime/sqlite.rs",
    ] {
        scan(&daemon.join(name));
    }
}

#[test]
fn model_profiles_share_blocks_without_depending_on_each_other() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    for profile in ["flux", "flux3", "z-image", "qwen-image"] {
        let manifest = fs::read_to_string(crates.join(profile).join("Cargo.toml")).unwrap();
        let parsed: toml::Value = toml::from_str(&manifest).unwrap();
        let dependencies = parsed["dependencies"].as_table().unwrap();
        assert!(
            dependencies.contains_key("resut-model-mlx"),
            "{profile} must use shared MLX code"
        );
        for other in ["flux", "flux3", "z-image", "qwen-image"] {
            if other != profile {
                assert!(
                    !dependencies.contains_key(&format!("resut-{other}")),
                    "{profile} depends on {other}"
                );
            }
        }
    }

    let daemon = crates.join("daemon");
    let daemon_manifest = fs::read_to_string(daemon.join("Cargo.toml")).unwrap();
    assert!(!daemon_manifest.contains("mlx-rs"));
    let assembly = fs::read_to_string(daemon.join("src/runtime/backend.rs")).unwrap();
    for forbidden in [
        "bfloat16",
        "rotary",
        "denoiser",
        "packed_latent",
        "rgb",
        "pixel",
    ] {
        assert!(
            !assembly.contains(forbidden),
            "backend assembly contains {forbidden}"
        );
    }

    let support = crates.join("model-mlx");
    let manifest = fs::read_to_string(support.join("Cargo.toml")).unwrap();
    for forbidden in ["resut-flux", "resut-z-image", "resut-model-store"] {
        assert!(
            !manifest.contains(forbidden),
            "shared model code depends on {forbidden}"
        );
    }
    let ops = fs::read_to_string(support.join("src/ops.rs"))
        .unwrap()
        .to_ascii_lowercase();
    for forbidden in ["flux", "klein", "qwen", "z-image", "zimage", "rgb", "pixel"] {
        assert!(
            !ops.contains(forbidden),
            "neutral MLX operations contain {forbidden}"
        );
    }
}
