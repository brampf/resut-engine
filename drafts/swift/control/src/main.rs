use half::bf16;
use mlx_rs::{Array, ops::conv2d};
use resut_model_mlx::{
    Result, invalid,
    ops::{Weights, attention},
};
use serde_json::json;
use std::time::Instant;

unsafe extern "C" {
    fn has_device() -> i32;
    fn peak_bytes() -> u64;
}

fn sample(i: usize, seed: usize) -> f32 {
    let mut x = (i + seed * 1_000_000_007) as u32;
    x = (x ^ (x >> 16)).wrapping_mul(0x7feb352d);
    x = (x ^ (x >> 15)).wrapping_mul(0x846ca68b);
    ((x >> 24) as f32 - 128.) / 256.
}

fn tensor(shape: &[usize], seed: usize) -> Result<Array> {
    let values: Vec<_> = (0..shape.iter().product())
        .map(|i| bf16::from_f32(sample(i, seed)))
        .collect();
    let dims: Vec<_> = shape.iter().map(|&i| i as i32).collect();
    let x = Array::from_slice(&values, &dims);
    x.eval()?;
    Ok(x)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        return Err(invalid("expected case and size"));
    }
    let case = args[0].as_str();
    let m: usize = args[1].parse()?;
    // SAFETY: both local functions take no pointers and return scalar values.
    if unsafe { has_device() } == 0 {
        return Err(invalid("no Metal device available"));
    }
    let run: Box<dyn Fn() -> Result<Array>>;
    let reference: Box<dyn Fn(usize) -> f32>;
    let count;
    match (case, m) {
        ("up" | "down", 1536 | 4608 | 14912) => {
            let (k, n) = if case == "up" {
                (3072, 27648)
            } else {
                (12288, 3072)
            };
            count = m * n;
            let x = tensor(&[m, k], 0)?;
            let w =
                Weights::from_named_arrays([("x.weight".to_string(), tensor(&[n, k], 1)?)].into());
            run = Box::new(move || w.linear(&x, "x"));
            reference = Box::new(move |i| {
                (0..k)
                    .map(|j| sample(i / n * k + j, 0) * sample(i % n * k + j, 1))
                    .sum()
            });
        }
        ("conv", 128 | 1024) => {
            let k = if m == 128 { 512 } else { 128 };
            count = m * m * k;
            let x = tensor(&[1, m, m, k], 0)?;
            let w = tensor(&[3, 3, k, k], 1)?
                .transpose_axes(&[3, 0, 1, 2])?
                .contiguous()?;
            w.eval()?;
            run = Box::new(move || Ok(conv2d(&x, &w, None, (1, 1), None, None)?));
            reference = Box::new(move |i| {
                let mut sum = 0.;
                for tap in 0..9 {
                    let y = (i / k / m + tap / 3).wrapping_sub(1);
                    let x = (i / k % m + tap % 3).wrapping_sub(1);
                    if x < m && y < m {
                        for j in 0..k {
                            sum += sample((y * m + x) * k + j, 0)
                                * sample((tap * k + j) * k + i % k, 1)
                        }
                    }
                }
                sum
            });
        }
        ("text", 512) | ("attention", 1536 | 4608 | 14912) => {
            let (h, g) = if case == "text" { (32, 4) } else { (24, 1) };
            count = h * m * 128;
            let q = tensor(&[1, h, m, 128], 0)?;
            let k = tensor(&[1, h / g, m, 128], 1)?;
            let v = tensor(&[1, h / g, m, 128], 2)?;
            let mask = if g > 1 {
                let values: Vec<_> = (0..m * m).map(|i| i % m <= i / m).collect();
                let a = Array::from_slice(&values, &[1, 1, m as i32, m as i32]);
                a.eval()?;
                Some(a)
            } else {
                None
            };
            run = Box::new(move || attention(&q, &k, &v, mask.as_ref()));
            reference = Box::new(move |i| {
                let row = i / 128;
                let end = if g > 1 { row % m + 1 } else { m };
                let mut num = 0.;
                let mut den = 0.;
                for j in 0..end {
                    let start = (row / m / g * m + j) * 128;
                    let dot: f32 = (0..128)
                        .map(|d| sample(row * 128 + d, 0) * sample(start + d, 1))
                        .sum();
                    let p = (dot / 128f32.sqrt()).exp();
                    num += p * sample(start + i % 128, 2);
                    den += p;
                }
                num / den
            });
        }
        _ => return Err(invalid("unsupported shape")),
    }
    let warm = run()?.contiguous()?;
    warm.eval()?;
    let data = warm.as_slice::<bf16>();
    if data.len() != count || data.iter().any(|x| !x.is_finite()) {
        return Err(invalid("bad output"));
    }
    let mut error = 0f32;
    let mut peak = 0f32;
    for j in 0..17 {
        let i = j * (count - 1) / 16;
        let expected = reference(i);
        error = error.max((data[i].to_f32() - expected).abs());
        peak = peak.max(expected.abs());
    }
    if error > 0.025 * peak + 0.001 {
        return Err(invalid(format!("FP32 mismatch {error}")));
    }
    drop(warm);
    let mut times = [0.; 10];
    for t in &mut times {
        let start = Instant::now();
        let y = run()?;
        y.eval()?;
        *t = start.elapsed().as_secs_f64() * 1000.;
    }
    times.sort_by(f64::total_cmp);
    let footprint = unsafe { peak_bytes() };
    if footprint == 0 {
        return Err(invalid("memory accounting failed"));
    }
    println!(
        "{}",
        json!({"backend":"mlx","case":case,"size":m,"repetitions":10,
        "wall_ms":(times[4]+times[5])/2.,"gpu_ms":null,"peak_footprint_bytes":footprint,
        "fp32_elements":17,"fp32_max_abs":error})
    );
    Ok(())
}
