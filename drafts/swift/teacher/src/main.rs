use mlx_rs::{Array, Device, Dtype, with_device};
use resut_model_mlx::{Result, invalid, ops, qwen3, vae};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    io::Read,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
};

const ASSETS: &[u8] =
    include_bytes!("../../../../swift/Sources/ResutEngine/Assets/flux-assets.json");
fn hex(data: &[u8]) -> String {
    data.iter().map(|b| format!("{b:02x}")).collect()
}
// MLX loads lazily by name. Give it only paths in a private directory
// retained until after evaluation. Never reopen the shared cache path.
fn isolate(root: &Path, name: &str, source: &Path) -> Result<PathBuf> {
    let dst = root.join(name);
    let parent = dst.parent().ok_or("missing parent")?;
    fs::create_dir_all(parent)?;
    let input = fs::File::open(source)?;
    rustix::fs::fclonefileat(
        &input,
        fs::File::open(parent)?,
        dst.file_name().ok_or("missing name")?,
        rustix::fs::CloneFlags::NOOWNERCOPY,
    )?;
    Ok(dst)
}
fn hash(path: &Path) -> Result<String> {
    let mut file = fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0; 8 << 20];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex(&h.finalize()))
}

#[path = "../../../../crates/flux/src/denoiser.rs"]
mod denoiser;
#[cfg(not(test))]
#[path = "../../../../crates/z-image/src/denoiser.rs"]
mod z_image;
mod wide {
    include!(concat!(env!("OUT_DIR"), "/wide.rs"));
}

fn integers(x: &Array) -> Result<Vec<i64>> {
    if x.dtype() != Dtype::Int64 {
        return Err(invalid("expected int64"));
    }
    Ok(x.contiguous()?.as_slice::<i64>().to_vec())
}
fn positions(x: &Array) -> Result<Vec<[i32; 4]>> {
    let values = integers(x)?;
    let (rows, tail) = values.as_chunks::<4>();
    if !tail.is_empty() {
        return Err(invalid("invalid positions"));
    }
    rows.iter()
        .map(|&[a, b, c, d]| Ok([a.try_into()?, b.try_into()?, c.try_into()?, d.try_into()?]))
        .collect()
}
fn load(
    private: &Path,
    component: &str,
    assets: &[u8],
    roles: &str,
    z: bool,
    fp: bool,
    original: bool,
) -> Result<ops::Weights> {
    let root = env::var("RESUT_SNAPSHOT")?;
    let pins: Value = serde_json::from_slice(assets)?;
    let files: Vec<_> = pins["assets"]
        .as_array()
        .ok_or("missing assets")?
        .iter()
        .filter_map(|a| a["path"].as_str())
        .filter(|p| p.starts_with(component) && p.ends_with(".safetensors"))
        .collect();
    let files = files.as_slice();
    for &file in files {
        let path = isolate(private, file, &Path::new(&root).join(file))?;
        let pin = pins["assets"]
            .as_array()
            .and_then(|a| a.iter().find(|p| p["path"] == file))
            .ok_or("missing asset")?;
        if hash(&path)? != pin["sha256"] {
            return Err(invalid("wrong snapshot asset"));
        }
    }
    let narrow = z && component == "transformer/";
    let w = ops::Weights::load(
        private,
        files,
        roles,
        if narrow {
            Dtype::Float32
        } else {
            Dtype::Bfloat16
        },
    )?;
    if narrow && original {
        return Ok(w);
    }
    let w = if narrow {
        let mut tensors = std::collections::HashMap::new();
        for line in roles.lines().skip(1) {
            let col: Vec<_> = line.split('\t').collect();
            if col[0].starts_with(component) && col[4] == "active" {
                let value = w.get(col[1])?.as_dtype(Dtype::Bfloat16)?;
                value.eval()?;
                tensors.insert(col[1].to_owned(), value);
            }
        }
        drop(w);
        ops::Weights::from_named_arrays(tensors)
    } else {
        w
    };
    if fp { w.widen_bf16(|| Ok(())) } else { Ok(w) }
}
#[cfg(not(test))]
mod trajectory;
#[cfg(not(test))]
use resut_qwen_image::{ConditioningInput, Geometry};
#[cfg(not(test))]
#[allow(dead_code)]
mod qwen_wide {
    use resut_qwen_image::service;
    const ROLES: &str =
        include_str!("../../../../docs/specs/qwen-image-2.1-turbo-tensor-roles.tsv");
    include!("../../../../crates/qwen-image/src/denoiser.rs");
    include!(concat!(env!("OUT_DIR"), "/step.rs"));
}
#[cfg(not(test))]
mod qwen;
fn run() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    #[cfg(not(test))]
    if args.first().is_some_and(|s| s == "qwen" || s == "control") {
        return qwen::run(&args[1..]);
    }
    let [case, stage, mode] = args.as_slice() else {
        return Err(invalid("expected case stage rust|mlx32"));
    };
    let fp = match mode.as_str() {
        "rust" => false,
        "mlx32" => true,
        "rounded" | "original" if stage == "trajectory" => true,
        _ => return Err(invalid("unknown precision")),
    };
    let z = env::var("RESUT_TEACHER_MODEL").as_deref() == Ok("z-image-turbo");
    let spec: &[u8] = if z {
        include_bytes!("../../../../tests/fixtures/reference/z-image-turbo.json")
    } else {
        include_bytes!("../../../../tests/fixtures/reference/flux2-klein-4b.json")
    };
    let assets: &[u8] = if z {
        include_bytes!("../../../../swift/Sources/ResutEngine/Assets/z-image-assets.json")
    } else {
        ASSETS
    };
    let roles = if z {
        include_str!("../../../../docs/specs/z-image-turbo-tensor-roles.tsv")
    } else {
        include_str!("../../../../docs/specs/flux2-klein-4b-tensor-roles.tsv")
    };
    let fixtures: Value = serde_json::from_slice(spec)?;
    let f = &fixtures["cases"][case];
    let path = Path::new(&env::var("RESUT_REFERENCE")?).join(
        f["reference_tensor_file"]
            .as_str()
            .ok_or("missing capture")?,
    );
    let manifest = fs::read("build/teacher/manifest.json")?;
    let producers: Value = serde_json::from_slice(&manifest)?;
    if producers["rust"] != hash(&env::current_exe()?)? {
        return Err(invalid("wrong Rust teacher binary"));
    }
    let private = tempfile::Builder::new()
        .permissions(fs::Permissions::from_mode(0o700))
        .tempdir_in("build")?;
    let path = isolate(private.path(), "capture.safetensors", &path)?;
    let capture = hash(&path)?;
    if capture != f["reference_tensor_file_sha256"] {
        return Err(invalid("wrong capture digest"));
    }
    let tensors = with_device(Device::cpu(), || Array::load_safetensors(path))?;
    #[cfg(not(test))]
    if z && stage == "trajectory" {
        let dir = Path::new("build/sw4/control").join(case).join(mode);
        fs::create_dir_all(&dir)?;
        return trajectory::run(
            &dir,
            |k| tensors.get(k).ok_or_else(|| invalid(k)),
            |component| {
                load(
                    private.path(),
                    component,
                    assets,
                    roles,
                    true,
                    fp,
                    mode == "original",
                )
            },
            fp,
        );
    }
    let input = |key: &str| -> Result<&Array> {
        let name = fixtures["teacher_forced"][stage]["inputs"][key]
            .as_str()
            .ok_or("missing input")?;
        tensors.get(name).ok_or_else(|| invalid(name))
    };
    let dtype = if fp || (z && stage.starts_with("scheduler_")) {
        Dtype::Float32
    } else {
        Dtype::Bfloat16
    };
    let real = |key: &str| -> Result<Array> {
        let x = input(key)?;
        if z && stage.starts_with("scheduler_") && x.dtype() == Dtype::Float32 {
            return Ok(x.clone());
        }
        if x.dtype() != Dtype::Bfloat16 {
            return Err(invalid(key));
        }
        Ok(if fp { x.as_dtype(dtype)? } else { x.clone() })
    };
    let y = if stage.starts_with("scheduler_") {
        let i = fixtures["teacher_forced"][stage]["step_index"]
            .as_u64()
            .ok_or("missing step")? as usize;
        let sigmas = input("sigmas")?.contiguous()?;
        let pair = sigmas
            .as_slice::<f32>()
            .get(i..=i + 1)
            .ok_or("missing sigmas")?;
        let delta = pair[1] - pair[0];
        let x = real("sample")?;
        let v = real("velocity")?;
        if fp || z {
            x.add(v.multiply(Array::from_f32(delta))?)?
        } else {
            ops::euler(&x, &v, delta)?
        }
    } else {
        let component = match stage.as_str() {
            "text_encoder" => "text_encoder/",
            "vae_decode" => "vae/",
            _ => "transformer/",
        };
        let w = load(private.path(), component, assets, roles, z, fp, false)?;
        macro_rules! predict {
            ($m:ident) => {
                $m::predict(
                    &w,
                    $m::DenoiserInput {
                        latent: &real("hidden_states")?,
                        conditioning: &real("encoder_hidden_states")?,
                        time: &real("model_time")?,
                        image_positions: &positions(input("img_ids")?)?,
                        text_positions: &positions(input("txt_ids")?)?,
                    },
                )?
            };
        }
        match stage.as_str() {
            "text_encoder" => {
                let ids = integers(input("input_ids")?)?
                    .into_iter()
                    .map(u32::try_from)
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                if z {
                    let mask = input("attention_mask")?.as_slice::<bool>();
                    let encoded = qwen3::encode(&w, &ids, mask, &[34])?;
                    let valid: Vec<_> =
                        (0..mask.iter().take_while(|&&v| v).count() as i32).collect();
                    encoded[0]
                        .squeeze_axes(&[0])?
                        .take_axis(Array::from_slice(&valid, &[valid.len() as i32]), 0)?
                } else {
                    let mask: Vec<_> = integers(input("attention_mask")?)?
                        .into_iter()
                        .map(|v| v == 1)
                        .collect();
                    mlx_rs::ops::concatenate(&qwen3::encode(&w, &ids, &mask, &[8, 17, 26])?, -1)?
                }
            }
            "vae_decode" => vae::decode(
                &w,
                &real("latent")?,
                if z { None } else { Some("post_quant_conv") },
            )?,
            #[cfg(not(test))]
            _ if z => z_image::predict(
                &w,
                z_image::DenoiserInput {
                    latent: &real("hidden_states")?,
                    conditioning: &real("encoder_hidden_states")?,
                    time: input("model_time")?,
                },
            )?,
            _ if fp => predict!(wide),
            _ => predict!(denoiser),
        }
    };
    if y.dtype() != dtype || serde_json::to_value(y.shape())? != f["stages"][stage]["shape"] {
        return Err(invalid("unexpected result shape or dtype"));
    }
    let data = y.as_dtype(Dtype::Float32)?.contiguous()?;
    data.eval()?;
    let dir = Path::new(if z {
        "build/teacher/z-image-turbo"
    } else {
        "build/teacher"
    })
    .join(case)
    .join(stage);
    fs::create_dir_all(&dir)?;
    let bytes: Vec<_> = data
        .as_slice::<f32>()
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    let receipt = serde_json::json!({"case":case,"stage":stage,"mode":mode,
        "build":hex(&Sha256::digest(&manifest)), "run":env::var("RESUT_TEACHER_RUN")?, "snapshot":hex(&Sha256::digest(assets)),
        "capture":capture,"fixture":hex(&Sha256::digest(spec)),"data":hex(&Sha256::digest(&bytes))});
    fs::write(dir.join(format!("{mode}.f32")), bytes)?;
    fs::write(
        dir.join(format!("{mode}.json")),
        serde_json::to_vec(&receipt)?,
    )?;
    Ok(())
}
fn main() -> Result<()> {
    #[cfg(not(test))]
    if env::args().nth(1).as_deref() == Some("lease-check") {
        let tmp = tempfile::tempdir_in("build")?;
        let relative = Path::new("build").join(tmp.path().file_name().ok_or("temporary root")?);
        let (store, _lease) = qwen::lease(&relative)?;
        if !store.is_absolute() {
            return Err(invalid("relative store"));
        }
        return Ok(());
    }
    if env::args().nth(1).as_deref() == Some("noise") {
        return with_device(Device::cpu(), || {
            let key = mlx_rs::random::key(42)?;
            let x = mlx_rs::random::normal::<f32>(&[32768], None, None, &key)?;
            x.eval()?;
            let data: Vec<_> = x
                .as_slice::<f32>()
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect();
            fs::write("build/z-noise.bin", data)?;
            Ok(())
        });
    }
    with_device(Device::gpu(), run)
}

#[test]
fn isolated_input_survives_alias_replacement_and_truncation() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = dir.path().join("source");
    let alias = dir.path().join("alias");
    fs::write(&source, b"authenticated")?;
    std::os::unix::fs::symlink(&source, &alias)?;
    let private = isolate(dir.path(), "private/input", &alias)?;
    let expected = hash(&private)?;
    fs::remove_file(&alias)?;
    fs::write(&alias, b"replacement")?;
    fs::write(source, b"")?;
    assert_eq!(hash(&private)?, expected);
    assert_eq!(fs::read(private)?, b"authenticated");
    Ok(())
}
