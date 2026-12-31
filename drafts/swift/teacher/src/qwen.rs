// Rust pipeline trajectories for all models and isolated Qwen controls.
use super::*;
use resut_model_store::{QWEN_IMAGE, QWEN_IMAGE_TURBO, ReadLease};
use resut_qwen_image::{Geometry, Schedule, service, turbo};
pub fn lease(root: &Path) -> Result<(PathBuf, ReadLease)> {
    let dir = env::current_dir()?.join(root);
    let store = dir.join("store");
    let lease = ReadLease::configured(&store, &dir.join("receipts"))?;
    Ok((store, lease))
}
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
    let flux = model == resut_model_store::FLUX3.pipeline;
    let fast = model == QWEN_IMAGE_TURBO.pipeline;
    let b = match model.as_str() {
        "z-image-turbo" => &resut_model_store::Z_IMAGE,
        "flux2-klein-4b" => &resut_model_store::FLUX,
        _ if flux => &resut_model_store::FLUX3,
        _ if fast => &QWEN_IMAGE_TURBO,
        _ => &QWEN_IMAGE,
    };
    let q = model.starts_with("qwen-");
    let full = group == "trajectory";
    if model != b.pipeline
        || !(full && (!wide || flux)
            || (q || flux) && ["text", "denoiser", "decoder"].contains(&group.as_str()))
    {
        return Err("invalid control".into());
    }
    let manifest = fs::read("build/teacher/manifest.json")?;
    let producers: Value = serde_json::from_slice(&manifest)?;
    if producers["rust"] != hash(&env::current_exe()?)? {
        return Err(invalid("stale control"));
    }
    let build = hex(&Sha256::digest(&manifest));
    let reference = PathBuf::from(env::var("RESUT_REFERENCE")?).join(model);
    let meta = fs::read(if q || flux {
        reference.join("fixtures.json")
    } else {
        PathBuf::from(format!("tests/fixtures/reference/{model}.json"))
    })?;
    let fixture: Value = serde_json::from_slice(&meta)?;
    let row = &fixture["cases"][case];
    let input = &row["inputs"];
    let width = serde_json::from_value(input["width"].clone())?;
    let height = serde_json::from_value(input["height"].clone())?;
    let fp_capture = group == "decoder" || flux;
    let work = tempfile::tempdir_in("build")?;
    let file = isolate(
        work.path(),
        "data.safetensors",
        &reference
            .join(if fp_capture { "fp32" } else { "bf16" })
            .join(case)
            .join("tensors.safetensors"),
    )?;
    let capture = hash(&file)?;
    let expected = if fp_capture {
        let manifest: Value = serde_json::from_slice(&fs::read(reference.join("manifest.json"))?)?;
        manifest[format!("fp32/{case}/tensors.safetensors")]["sha256"].clone()
    } else {
        row["reference_tensor_file_sha256"].clone()
    };
    if capture != expected {
        return Err("capture mismatch".into());
    }
    let data = with_device(Device::cpu(), || Array::load_safetensors(file))?;
    let out = Path::new(if flux { "build/sw6" } else { "build/sw5" }).join(model);
    let (store, lease) = lease(&out)?;
    let cache = Some(
        lease
            .verify_weights(b.model, b.revision)?
            .ok_or("missing weights")?,
    );
    let out = out.join(case);
    fs::create_dir_all(&out)?;

    let save = |name: &str, x: Array| -> Result<()> {
        if row["stages"][name].is_null() {
            return Ok(());
        }
        if serde_json::to_value(x.shape())? != row["stages"][name]["shape"] {
            return Err(invalid(name));
        }
        let y = x.as_dtype(Dtype::Float32)?.contiguous()?;
        y.eval()?;
        let bytes: Vec<u8> = y
            .as_slice::<f32>()
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let name = format!("{group}.{name}.{mode}");
        let receipt = serde_json::json!({"model":model,"revision":b.revision,"case":case,"stage":name,"capture":capture,"fixture":hex(&Sha256::digest(&meta)),"build":build,"data":hex(&Sha256::digest(&bytes))});
        fs::write(out.join(format!("{name}.bin")), bytes)?;
        fs::write(
            out.join(format!("{name}.json")),
            serde_json::to_vec(&receipt)?,
        )?;
        Ok(())
    };
    let text = input["prompt"].as_str().ok_or("prompt")?;
    if flux {
        use resut_flux3::{Boundary::*, Geometry, Schedule, service};
        use resut_model_mlx::precision::{Fp32Products, with_fp32_products};
        let policy = if wide {
            Fp32Products::Exact
        } else {
            service::PROFILE.fp32_products(width as u64, height as u64)
        };
        return with_fp32_products(Device::gpu(), policy, || {
            let g = Geometry::new(width, height)?;
            let p = service::load(cache, &store, || Ok(()))?;
            let tokens = p.tokenize(text)?;
            let get = |key: &str| -> Result<Array> {
                Ok(data
                    .get(key)
                    .ok_or("missing capture")?
                    .as_dtype(Dtype::Float32)?)
            };
            match group.as_str() {
                "text" => save("text_encoder", p.encode(&tokens, || Ok(()))?),
                "decoder" => save(
                    "vae_decode",
                    p.decoder()?.decode(&get("vae_input")?, || Ok(()))?,
                ),
                "trajectory" => {
                    let image = p.run(
                        &tokens,
                        g,
                        &get("initial_noise")?,
                        |boundary| match boundary {
                            TextEncoder(x) => save("text_encoder", x.clone()),
                            Denoiser(i, x) => save(&format!("denoiser_{i:02}"), x.clone()),
                            Scheduler(i, x) => save(&format!("scheduler_{i:02}"), x.clone()),
                            VaeDecode(x) => save("vae_decode", x.clone()),
                            Checkpoint => Ok(()),
                        },
                    )?;
                    save("final_image", image)
                }
                _ => {
                    let schedule = Schedule::new(16)?;
                    let first = get("denoiser_input_encoder_hidden_states_00")?;
                    let den = p.denoiser(
                        &first,
                        &tokens.text_positions(),
                        &g.image_positions(),
                        || Ok(()),
                    )?;
                    for i in [0, 4, 8, 12, 15] {
                        let at = |key: &str| get(&format!("{key}_{i:02}"));
                        if data[&format!("denoiser_input_encoder_hidden_states_{i:02}")]
                            .as_slice::<f32>()
                            != data["denoiser_input_encoder_hidden_states_00"].as_slice::<f32>()
                        {
                            return Err(invalid("changed caption"));
                        }
                        let time = (
                            at("model_time")?.as_slice::<f32>()[0],
                            at("target_time")?.as_slice::<f32>()[0],
                        );
                        save(
                            &format!("denoiser_{i:02}"),
                            den.predict(&at("denoiser_input_hidden_states")?, time, || Ok(()))?,
                        )?;
                        save(
                            &format!("scheduler_{i:02}"),
                            schedule.update(
                                i,
                                schedule.timesteps[i],
                                &at("scheduler_input")?,
                                &at("velocity")?,
                            )?,
                        )?;
                    }
                    Ok(())
                }
            }
        });
    }
    if !q {
        let steps = serde_json::from_value(row["steps"].clone())?;
        let noise = &data["initial_noise"];
        let image = if model == "z-image-turbo" {
            use resut_z_image::{Boundary::*, Geometry, service};
            service::load(cache, &store, || Ok(()))?.run(
                text,
                Geometry::new(width, height)?,
                steps,
                noise,
                |stage, x| match stage {
                    TextEncoder => save("text_encoder", x.clone()),
                    Denoiser(i) => save(&format!("denoiser_{i:02}"), x.clone()),
                    Scheduler(i) => {
                        save(&format!("scheduler_{i:02}"), x.clone())?;
                        if i == 7 {
                            save("scheduler_08", x.clone())?;
                        }
                        Ok(())
                    }
                    VaeDecode => save("vae_decode", x.clone()),
                    _ => Ok(()),
                },
            )?
        } else {
            use resut_flux::{Boundary::*, Geometry, service};
            service::load(cache, &store, || Ok(()))?.run(
                text,
                Geometry::new(width, height)?,
                steps,
                noise,
                |stage, x| match stage {
                    TextEncoder => save("text_encoder", x.clone()),
                    Denoiser(i) => save(&format!("denoiser_{i:02}"), x.clone()),
                    Scheduler(i) => save(&format!("scheduler_{i:02}"), x.clone()),
                    VaeDecode => save("vae_decode", x.clone()),
                },
            )?
        };
        return save("final_image", image);
    }
    let g = Geometry::new(width, height)?;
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
    if full {
        use resut_qwen_image::Boundary::*;
        let image = p.run(&prompt, g, &data["initial_noise"], |stage| match stage {
            TextEncoder(x) => save("text_encoder", x.clone()),
            Denoiser(i, x) => save(&format!("denoiser_{i:02}"), x.clone()),
            Scheduler(i, x) => save(&format!("scheduler_{i:02}"), x.clone()),
            VaeDecode(x) => save("vae_decode", x.clone()),
            Checkpoint => Ok(()),
        })?;
        return save("final_image", image);
    }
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
