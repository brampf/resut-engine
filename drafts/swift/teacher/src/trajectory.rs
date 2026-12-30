use super::*;

// Three runs share captured tokens, noise and the scheduler. Only the
// transformer has original FP32 coefficients in this snapshot.
pub fn run<'a>(
    dir: &Path,
    get: impl Fn(&str) -> Result<&'a Array>,
    load: impl Fn(&str) -> Result<ops::Weights>,
    fp: bool,
) -> Result<()> {
    let save = |name: &str, x: &Array| -> Result<()> {
        let y = x.as_dtype(Dtype::Float32)?.contiguous()?;
        y.eval()?;
        let data: Vec<_> = y
            .as_slice::<f32>()
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        fs::write(dir.join(name), data)?;
        Ok(())
    };
    let dtype = if fp { Dtype::Float32 } else { Dtype::Bfloat16 };
    let text = {
        let ids = integers(get("token_ids")?)?
            .into_iter()
            .map(u32::try_from)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let mask = get("attention_mask")?.as_slice::<bool>();
        let encoded = qwen3::encode(&load("text_encoder/")?, &ids, mask, &[34])?;
        let valid: Vec<_> = (0..mask.iter().take_while(|&&v| v).count() as i32).collect();
        encoded[0]
            .squeeze_axes(&[0])?
            .take_axis(Array::from_slice(&valid, &[valid.len() as i32]), 0)?
    };
    save("text_encoder", &text)?;
    let mut x = get("initial_noise")?.clone();
    let times = get("timesteps")?.as_slice::<f32>();
    let sigmas = get("sigmas")?.as_slice::<f32>();
    let w = load("transformer/")?;
    for i in 0..8 {
        let v = z_image::predict(
            &w,
            z_image::DenoiserInput {
                latent: &x.squeeze_axes(&[0])?.expand_dims(1)?.as_dtype(dtype)?,
                conditioning: &text,
                time: &Array::from_slice(&[(1000. - times[i]) / 1000.], &[1]),
            },
        )?;
        let delta = Array::from_f32(sigmas[i] - sigmas[i + 1]);
        x = x.add(
            v.reshape(x.shape())?
                .as_dtype(Dtype::Float32)?
                .multiply(delta)?,
        )?;
        x.eval()?;
        if [0, 4, 7].contains(&i) {
            save(&format!("denoiser_{i:02}"), &v)?;
            save(&format!("scheduler_{i:02}"), &x)?;
        }
    }
    drop(w);
    save("scheduler_08", &x)?;
    let round = |x: Array| x.as_dtype(dtype)?.as_dtype(Dtype::Float32);
    let z = round(round(x)?.divide(Array::from_f32(0.3611))?)?
        .add(round(Array::from_f32(0.1159))?)?
        .as_dtype(dtype)?;
    let raw = vae::decode(&load("vae/")?, &z, None)?;
    save("vae_decode", &raw)?;
    let rgb = raw
        .as_dtype(Dtype::Float32)?
        .add(Array::from_f32(1.))?
        .multiply(Array::from_f32(0.5))?
        .transpose_axes(&[0, 2, 3, 1])?;
    save(
        "final_image",
        &mlx_rs::ops::clip(rgb, (&Array::from_f32(0.), &Array::from_f32(1.)))?,
    )
}
