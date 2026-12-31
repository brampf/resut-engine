//! Black-box timings of the products in one joint FLUX 3 block, using only the
//! Engine's own operations and the public mlx-rs API.
use mlx_rs::{Array, Device, Dtype, random, transforms::eval, with_device};
use resut_model_mlx::{
    Result,
    ops::{Weights, attention, heads, unheads},
    precision::{Fp32Products, with_fp32_products},
};
use serde_json::json;
use std::time::Instant;

const D: i32 = 3072;

fn normal(shape: &[i32], scale: f32) -> Result<Array> {
    let x = random::normal::<f32>(shape, None, None, None)?.multiply(Array::from_f32(scale))?;
    x.eval()?;
    Ok(x)
}

fn time(name: &str, tera: f64, run: &dyn Fn() -> Result<Vec<Array>>) -> Result<()> {
    eval(&run()?)?;
    let mut ms = Vec::new();
    for _ in 0..7 {
        let start = Instant::now();
        eval(&run()?)?;
        ms.push(start.elapsed().as_secs_f64() * 1e3);
    }
    ms.sort_by(f64::total_cmp);
    println!(
        "{}",
        json!({"part": name, "ms": ms[3], "min": ms[0], "tflops": tera / ms[3] * 1e3})
    );
    Ok(())
}

fn measure(n: i32) -> Result<()> {
    let linear = 2. * n as f64 * (D as f64).powi(2) / 1e12;
    let score = 4. * (n as f64).powi(2) * D as f64 / 1e12;
    let x = normal(&[1, n, D], 1.)?;
    let wide = normal(&[1, n, 3 * D], 1.)?;
    let (up, down) = (2 * 3 * D, 3 * D);
    let w = Weights::from_named_arrays(
        [("q", D, D), ("k", D, D), ("v", D, D), ("o", D, D), ("up", up, D), ("down", D, down)]
            .into_iter()
            .map(|(k, a, b)| Ok((format!("{k}.weight"), normal(&[a, b], 0.02)?)))
            .collect::<Result<_>>()?,
    );
    let q = normal(&[1, 24, n, 128], 1.)?;
    let k = normal(&[1, 24, n, 128], 1.)?;
    let v = normal(&[1, 24, n, 128], 1.)?;
    let half = [&q, &k, &v]
        .into_iter()
        .map(|a| {
            let a = a.as_dtype(Dtype::Bfloat16)?;
            a.eval()?;
            Ok(a)
        })
        .collect::<Result<Vec<_>>>()?;
    let block = || -> Result<Vec<Array>> {
        let h = |a| -> Result<Array> { heads(&w.linear(&x, a)?, 24) };
        let a = w.linear(&unheads(&attention(&h("q")?, &h("k")?, &h("v")?, None)?)?, "o")?;
        let f = w.linear(&x, "up")?.split_equal(2, -1)?;
        let f = mlx_rs::ops::sigmoid(&f[0])?.multiply(&f[0])?.multiply(&f[1])?;
        Ok(vec![a.add(w.linear(&f, "down")?)?])
    };
    time("block", 13. * linear + score, &block)?;
    time("qkv", 3. * linear, &|| {
        Ok(vec![w.linear(&x, "q")?, w.linear(&x, "k")?, w.linear(&x, "v")?])
    })?;
    time("out", linear, &|| Ok(vec![w.linear(&x, "o")?]))?;
    time("up", 6. * linear, &|| Ok(vec![w.linear(&x, "up")?]))?;
    time("down", 3. * linear, &|| Ok(vec![w.linear(&wide, "down")?]))?;
    time("sdpa", score, &|| Ok(vec![attention(&q, &k, &v, None)?]))?;
    time("sdpa_bf16", score, &|| {
        Ok(vec![attention(&half[0], &half[1], &half[2], None)?])
    })
}

/// Relative RMS distance of the accelerated products from the exact ones.
/// Optional input: safetensors with q/k/v [1, 24, n, 128] and x [1, n, 3072].
fn errors(path: Option<&str>) -> Result<()> {
    let n = 4176;
    let a = match path {
        Some(p) => with_device(Device::cpu(), || Array::load_safetensors(p))?,
        None => [("q", 1.), ("k", 1.), ("v", 1.)]
            .into_iter()
            .map(|(k, s)| Ok((k.to_string(), normal(&[1, 24, n, 128], s)?)))
            .chain([Ok(("x".to_string(), normal(&[1, n, D], 1.)?))])
            .collect::<Result<_>>()?,
    };
    for value in a.values() {
        value.eval()?;
    }
    let w = normal(&[2 * 3 * D, D], 0.02)?;
    let run = |mode, half: bool| {
        with_fp32_products(Device::gpu(), mode, || -> Result<[Array; 2]> {
            let t = |x: &Array| {
                x.as_dtype(if half { Dtype::Bfloat16 } else { Dtype::Float32 })
            };
            let y = attention(&t(&a["q"])?, &t(&a["k"])?, &t(&a["v"])?, None)?;
            let z = t(&a["x"])?.matmul(t(&w)?.transpose()?)?;
            let out = [y.as_dtype(Dtype::Float32)?, z.as_dtype(Dtype::Float32)?];
            eval(&out)?;
            Ok(out)
        })
    };
    let exact = run(Fp32Products::Exact, false)?;
    for (name, out) in [
        ("fast", run(Fp32Products::Accelerated, false)?),
        ("bf16", run(Fp32Products::Exact, true)?),
    ] {
        let mut r = [0f32; 2];
        for i in 0..2 {
            let d = out[i].subtract(&exact[i])?.square()?.mean(None)?;
            r[i] = d.divide(exact[i].square()?.mean(None)?)?.sqrt()?.item_cast::<f32>();
        }
        println!("{}", json!({"error": name, "sdpa": r[0], "up": r[1]}));
    }
    Ok(())
}

/// Errors of each real product of one joint block on dumped inputs. Every part
/// receives exact inputs. Prints rmse, relative rmse and the slope of the error
/// against the exact value (a nonzero slope is a systematic bias).
fn real(path: &str, snapshot: &str, block: usize) -> Result<()> {
    let load = |p: &str| with_device(Device::cpu(), || Array::load_safetensors(p));
    let a = load(path)?;
    let mut w = std::collections::HashMap::new();
    for part in 1..=2 {
        let name = format!("{snapshot}/transformer/diffusion_pytorch_model-0000{part}-of-00002.safetensors");
        for (k, v) in load(&name)? {
            if let Some(k) = k.strip_prefix(&format!("single_transformer_blocks.{block}.")) {
                let v = v.as_dtype(Dtype::Float32)?;
                v.eval()?;
                w.insert(k.to_string(), v);
            }
        }
    }
    let w = Weights::from_named_arrays(w);
    let hidden = |f: &Array| -> Result<Array> {
        let f = f.split_equal(2, -1)?;
        Ok(mlx_rs::ops::sigmoid(&f[0])?.multiply(&f[0])?.multiply(&f[1])?)
    };
    let run = |mode, given: Option<&Vec<Array>>| {
        with_fp32_products(Device::gpu(), mode, || -> Result<Vec<Array>> {
            let x = &a["x"];
            let mut out = Vec::new();
            for key in ["attn.to_q", "attn.to_k", "attn.to_v", "ff.linear_in"] {
                out.push(w.linear(x, key)?);
            }
            out.push(unheads(&attention(&a["q"], &a["k"], &a["v"], None)?)?);
            eval(&out)?;
            let from = given.unwrap_or(&out);
            let down = w.linear(&hidden(&from[3])?, "ff.linear_out")?;
            let o = w.linear(&from[4], "attn.to_out.0")?;
            // Error carried through the whole feed-forward and attention tails.
            let ff = w.linear(&hidden(&out[3])?, "ff.linear_out")?;
            let tail = w.linear(&out[4], "attn.to_out.0")?;
            out.extend([down, o, ff, tail]);
            eval(&out)?;
            Ok(out)
        })
    };
    let exact = run(Fp32Products::Exact, None)?;
    let fast = run(Fp32Products::Accelerated, Some(&exact))?;
    let names = ["q", "k", "v", "up", "sdpa", "down", "out", "ff", "attention"];
    for (i, name) in names.iter().enumerate() {
        let d = fast[i].subtract(&exact[i])?;
        let e = d.square()?.mean(None)?.item_cast::<f32>();
        let s = exact[i].square()?.mean(None)?.item_cast::<f32>();
        let c = d.multiply(&exact[i])?.mean(None)?.item_cast::<f32>();
        println!(
            "{}",
            json!({"block": block, "part": name, "rmse": e.sqrt(), "relative": (e / s).sqrt(), "slope": c / s})
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if let [path, snapshot, block] = args.as_slice() {
        return real(path, snapshot, block.parse()?);
    }
    let path = std::env::args().nth(1);
    errors(path.as_deref())?;
    if path.is_some() {
        return Ok(());
    }
    for n in [4176, 1104] {
        for (name, mode) in [("fast", Fp32Products::Accelerated), ("exact", Fp32Products::Exact)] {
            println!("{}", json!({"rows": n, "products": name}));
            with_fp32_products(Device::gpu(), mode, || measure(n))?;
        }
    }
    Ok(())
}
