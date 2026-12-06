use std::{fs, path::Path};

fn scan(dir: &Path) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            scan(&path);
        } else if path.extension().and_then(|ext| ext.to_str()) == Some("rs") {
            let source = fs::read_to_string(&path).unwrap().to_ascii_lowercase();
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
