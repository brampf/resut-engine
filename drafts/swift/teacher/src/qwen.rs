// Isolated BF16 controls on the recorded teacher inputs, using the shipping Rust pipeline.
use super::*;
use resut_model_store::{QWEN_IMAGE, QWEN_IMAGE_TURBO, ReadLease};
use resut_qwen_image::{Geometry, Schedule, service, turbo};
pub fn run(args: &[String]) -> Result<()> {
    let [model, case, group, mode] = args else {
        return Err("expected model case group".into());
    };
    if !matches!(
        case.as_str(),
        "pear" | "boat" | "pitcher" | "repairs" | "native"
    ) || !matches!(mode.as_str(), "mlx32" | "rust")
    {
        return Err("invalid control case or precision".into());
    }
    let wide = mode == "mlx32";
    let fast = model == QWEN_IMAGE_TURBO.pipeline;
    let b = if fast { &QWEN_IMAGE_TURBO } else { &QWEN_IMAGE };
    if model != b.pipeline || !["text", "denoiser", "decoder"].contains(&group.as_str()) {
        return Err("invalid control".into());
    }
    let reference = PathBuf::from(env::var("RESUT_REFERENCE")?).join(model);
    let meta = fs::read(reference.join("fixtures.json"))?;
    let fixture: Value = serde_json::from_slice(&meta)?;
    let row = &fixture["cases"][case];
    let input = &row["inputs"];
    let g = Geometry::new(
        serde_json::from_value(input["width"].clone())?,
        serde_json::from_value(input["height"].clone())?,
    )?;
    let work = tempfile::tempdir_in("build")?;
    let file = isolate(
        work.path(),
        "data.safetensors",
        &reference
            .join("bf16")
            .join(case)
            .join("tensors.safetensors"),
    )?;
    let capture = hash(&file)?;
    if capture != row["reference_tensor_file_sha256"] {
        return Err("capture mismatch".into());
    }
    let data = with_device(Device::cpu(), || Array::load_safetensors(file))?;
    let out = Path::new("build/sw5").join(model);
    let store = out.join("store");
    let lease = ReadLease::configured(&store, &out.join("receipts"))?;
    let cache = Some(
        lease
            .verify_weights(b.model, b.revision)?
            .ok_or("missing Qwen weights")?,
    );
    let weights = if wide && group != "decoder" {
        use resut_contracts::ComponentRole;
        let role = if group == "text" {
            ComponentRole::TextEncoder
        } else {
            ComponentRole::Transformer
        };
        Some(resut_model_mapped::load_direct(
            cache.as_ref().ok_or("missing weights")?.shards(role),
            || Ok(()),
        )?)
    } else {
        None
    };
    let p = if fast {
        turbo::service::load(cache, &store, || Ok(()))?
    } else {
        service::load(cache, &store, || Ok(()))?
    };
    let prompt = p.tokenize(input["prompt"].as_str().ok_or("prompt")?)?;
    let out = out.join(case);
    fs::create_dir_all(&out)?;
    let binary = hash(&env::current_exe()?)?;
    let save = |name: &str, x: Array| -> Result<()> {
        let y = x.as_dtype(Dtype::Float32)?.contiguous()?;
        y.eval()?;
        let bytes: Vec<u8> = y
            .as_slice::<f32>()
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let name = format!("{name}.{mode}");
        let receipt = serde_json::json!({"model":model,"revision":b.revision,"case":case,"stage":name,"capture":capture,"fixture":hex(&Sha256::digest(&meta)),"binary":binary,"data":hex(&Sha256::digest(&bytes))});
        fs::write(out.join(format!("{name}.bin")), bytes)?;
        fs::write(
            out.join(format!("{name}.json")),
            serde_json::to_vec(&receipt)?,
        )?;
        Ok(())
    };
    if let Some(weights) = weights {
        if group == "text" {
            let ids: Vec<_> = prompt.token_ids().iter().map(|&x| x as u32).collect();
            let positions: Vec<_> = (0..ids.len() as i32).map(|p| [p]).collect();
            let w = weights.widen_bf16(|| Ok(()))?;
            let x = qwen3::encode_positioned_chunked(
                &w,
                &ids,
                &vec![true; ids.len()],
                &[35],
                qwen3::Rotary {
                    positions: &positions,
                    base: 5_000_000.,
                    prefix: "model.language_model",
                },
                512,
                || Ok(()),
            )?;
            return save("text_encoder", x[0].split_at_indices(&[14], 1)?.remove(1));
        }
        let fp = |key: &str| data[key].as_dtype(Dtype::Float32);
        let d = crate::qwen_wide::BlockwiseDenoiser::prepare(
            &weights,
            &fp("text_encoder")?,
            &prompt.joint_positions(g),
            32,
        )?;
        let s = if fast {
            Schedule::turbo()
        } else {
            Schedule::new(g)
        };
        for i in 0..s.timesteps.len() {
            let key = format!("denoiser_input_{i:02}");
            if !data.contains_key(&key) {
                continue;
            }
            let time = data[&format!("model_time_{i:02}")].as_slice::<half::bf16>()[0].to_f32();
            save(&format!("denoiser_{i:02}"), d.predict(&fp(&key)?, time)?)?;
            let term = fp(&format!("velocity_{i:02}"))?
                .multiply(Array::from_f32(s.sigmas[i + 1] - s.sigmas[i]))?;
            term.eval()?;
            save(
                &format!("scheduler_{i:02}"),
                fp(&format!("scheduler_input_{i:02}"))?.add(term)?,
            )?;
        }
        return Ok(());
    }
    match group.as_str() {
        "text" => save("text_encoder", p.encode(&prompt, || Ok(()))?)?,
        "decoder" => save(
            "vae_decode",
            p.decoder(|| Ok(()))?
                .decode(&data["vae_input"], || Ok(()))?,
        )?,
        _ => {
            let d = p.denoiser(&data["text_encoder"], &prompt, g, || Ok(()))?;
            let s = if fast {
                Schedule::turbo()
            } else {
                Schedule::new(g)
            };
            for i in 0..s.timesteps.len() {
                let Some(x) = data.get(&format!("denoiser_input_{i:02}")) else {
                    continue;
                };
                let time = data[&format!("model_time_{i:02}")].as_slice::<half::bf16>()[0];
                save(&format!("denoiser_{i:02}"), d.predict(x, time, || Ok(()))?)?;
                save(
                    &format!("scheduler_{i:02}"),
                    s.update(
                        i,
                        &data[&format!("scheduler_input_{i:02}")],
                        &data[&format!("velocity_{i:02}")],
                    )?,
                )?;
            }
        }
    }
    Ok(())
}
