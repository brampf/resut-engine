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

const ASSETS: &[u8] = include_bytes!("../../../../crates/model-store/src/flux-assets.json");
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
fn run() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [case, stage, mode] = args.as_slice() else {
        return Err(invalid("expected case stage rust|mlx32"));
    };
    let fp = match mode.as_str() {
        "rust" => false,
        "mlx32" => true,
        _ => return Err(invalid("unknown precision")),
    };
    let spec = include_bytes!("../../../../tests/fixtures/reference/flux2-klein-4b.json");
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
    let input = |key: &str| -> Result<&Array> {
        let name = fixtures["teacher_forced"][stage]["inputs"][key]
            .as_str()
            .ok_or("missing input")?;
        tensors.get(name).ok_or_else(|| invalid(name))
    };
    let dtype = if fp { Dtype::Float32 } else { Dtype::Bfloat16 };
    let real = |key: &str| -> Result<Array> {
        let x = input(key)?;
        if x.dtype() != Dtype::Bfloat16 {
            return Err(invalid(key));
        }
        Ok(if fp { x.as_dtype(dtype)? } else { x.clone() })
    };
    let y = if matches!(
        stage.as_str(),
        "scheduler_00" | "scheduler_02" | "scheduler_03"
    ) {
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
        if fp {
            x.add(v.multiply(Array::from_f32(delta))?)?
        } else {
            ops::euler(&x, &v, delta)?
        }
    } else {
        let files: &[&str] = match stage.as_str() {
            "text_encoder" => &[
                "text_encoder/model-00001-of-00002.safetensors",
                "text_encoder/model-00002-of-00002.safetensors",
            ],
            "vae_decode" => &["vae/diffusion_pytorch_model.safetensors"],
            "denoiser_00" | "denoiser_02" | "denoiser_03" => {
                &["transformer/diffusion_pytorch_model.safetensors"]
            }
            _ => return Err(invalid("unknown stage")),
        };
        let root = env::var("RESUT_SNAPSHOT")?;
        let pins: Value = serde_json::from_slice(ASSETS)?;
        for &file in files {
            let path = isolate(private.path(), file, &Path::new(&root).join(file))?;
            let pin = pins["assets"]
                .as_array()
                .and_then(|a| a.iter().find(|p| p["path"] == file))
                .ok_or("missing asset")?;
            if hash(&path)? != pin["sha256"] {
                return Err(invalid("wrong snapshot asset"));
            }
        }
        let w = ops::Weights::load(
            private.path(),
            files,
            include_str!("../../../../docs/specs/flux2-klein-4b-tensor-roles.tsv"),
            Dtype::Bfloat16,
        )?;
        let w = if fp { w.widen_bf16(|| Ok(()))? } else { w };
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
                let mask: Vec<_> = integers(input("attention_mask")?)?
                    .into_iter()
                    .map(|v| v == 1)
                    .collect();
                mlx_rs::ops::concatenate(&qwen3::encode(&w, &ids, &mask, &[8, 17, 26])?, -1)?
            }
            "vae_decode" => vae::decode(&w, &real("latent")?, Some("post_quant_conv"))?,
            _ if fp => predict!(wide),
            _ => predict!(denoiser),
        }
    };
    if y.dtype() != dtype || serde_json::to_value(y.shape())? != f["stages"][stage]["shape"] {
        return Err(invalid("unexpected result shape or dtype"));
    }
    let data = y.as_dtype(Dtype::Float32)?.contiguous()?;
    data.eval()?;
    let dir = Path::new("build/teacher").join(case).join(stage);
    fs::create_dir_all(&dir)?;
    let bytes: Vec<_> = data
        .as_slice::<f32>()
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    let receipt = serde_json::json!({"case":case,"stage":stage,"mode":mode,
        "build":hex(&Sha256::digest(&manifest)), "run":env::var("RESUT_TEACHER_RUN")?, "snapshot":hex(&Sha256::digest(ASSETS)),
        "capture":capture,"fixture":hex(&Sha256::digest(spec)),"data":hex(&Sha256::digest(&bytes))});
    fs::write(dir.join(format!("{mode}.f32")), bytes)?;
    fs::write(
        dir.join(format!("{mode}.json")),
        serde_json::to_vec(&receipt)?,
    )?;
    Ok(())
}
fn main() -> Result<()> {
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
