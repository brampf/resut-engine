use mlx_rs::Array;

use crate::{
    Result, invalid,
    ops::{Weights, attention_chunks, heads, phases, rotate_halves, swiglu, unheads},
};

/// Return the requested Qwen3 block outputs in execution order.
pub fn encode(
    w: &Weights,
    token_ids: &[u32],
    attention_mask: &[bool],
    taps: &[usize],
) -> Result<Vec<Array>> {
    let positions: Vec<_> = (0..token_ids.len() as i32).map(|p| [p]).collect();
    encode_positioned(
        w,
        token_ids,
        attention_mask,
        taps,
        Rotary {
            positions: &positions,
            base: 1_000_000.0,
            prefix: "model",
        },
        || Ok(()),
    )
}

/// The language-only VL path uses explicit positions even at padded slots.
pub struct Rotary<'a> {
    pub positions: &'a [[i32; 1]],
    pub base: f32,
    pub prefix: &'a str,
}

struct CausalAttention {
    mask: Array,
    query_rows: i32,
}

impl CausalAttention {
    fn new(valid: &[bool], query_rows: i32) -> Self {
        let count = valid.len() as i32;
        let visible: Vec<bool> = (0..valid.len())
            .flat_map(|query| {
                valid
                    .iter()
                    .enumerate()
                    .map(move |(key, valid)| key <= query && *valid)
            })
            .collect();
        Self {
            mask: Array::from_slice(&visible, &[1, 1, count, count]),
            query_rows,
        }
    }

    fn apply(&self, q: &Array, k: &Array, v: &Array) -> Result<Array> {
        attention_chunks(q, k, v, Some(&self.mask), self.query_rows)
    }
}

pub fn encode_positioned(
    w: &Weights,
    token_ids: &[u32],
    attention_mask: &[bool],
    taps: &[usize],
    rotary: Rotary<'_>,
    checkpoint: impl FnMut() -> Result<()>,
) -> Result<Vec<Array>> {
    encode_positioned_chunked(
        w,
        token_ids,
        attention_mask,
        taps,
        rotary,
        i32::MAX,
        checkpoint,
    )
}

/// Bound the score workspace without changing the visible key sequence.
pub fn encode_positioned_chunked(
    w: &Weights,
    token_ids: &[u32],
    attention_mask: &[bool],
    taps: &[usize],
    rotary: Rotary<'_>,
    query_rows: i32,
    mut checkpoint: impl FnMut() -> Result<()>,
) -> Result<Vec<Array>> {
    let count = token_ids.len();
    let Some(&last_layer) = taps.last() else {
        return Err(invalid("Qwen encoding requires at least one block tap"));
    };
    if count == 0
        || count != rotary.positions.len()
        || count != attention_mask.len()
        || last_layer >= 36
        || !taps.windows(2).all(|pair| pair[0] < pair[1])
    {
        return Err(invalid("invalid Qwen input shape or block taps"));
    }
    let count = count as i32;
    let ids = Array::from_slice(token_ids, &[1, count]);
    let attention = CausalAttention::new(attention_mask, query_rows);
    let (cos, sin) = phases(rotary.positions, 128, rotary.base)?;
    let mut x = w
        .get(&format!("{}.embed_tokens.weight", rotary.prefix))?
        .take_axis(&ids, 0)?;
    let cos = cos.as_dtype(x.dtype())?;
    let sin = sin.as_dtype(x.dtype())?;
    let mut outputs = Vec::new();
    for layer in 0..=last_layer {
        let name = format!("{}.layers.{layer}", rotary.prefix);
        let a = w.rms(&x, &format!("{name}.input_layernorm"), 1e-6)?;
        let q = heads(&w.linear(&a, &format!("{name}.self_attn.q_proj"))?, 32)?;
        let k = heads(&w.linear(&a, &format!("{name}.self_attn.k_proj"))?, 8)?;
        let v = heads(&w.linear(&a, &format!("{name}.self_attn.v_proj"))?, 8)?;
        let q = rotate_halves(
            &w.rms(&q, &format!("{name}.self_attn.q_norm"), 1e-6)?,
            &cos,
            &sin,
        )?;
        let k = rotate_halves(
            &w.rms(&k, &format!("{name}.self_attn.k_norm"), 1e-6)?,
            &cos,
            &sin,
        )?;
        let a = unheads(&attention.apply(&q, &k, &v)?)?;
        x = x.add(w.linear(&a, &format!("{name}.self_attn.o_proj"))?)?;
        let f = w.rms(&x, &format!("{name}.post_attention_layernorm"), 1e-6)?;
        let gate = w.linear(&f, &format!("{name}.mlp.gate_proj"))?;
        let value = w.linear(&f, &format!("{name}.mlp.up_proj"))?;
        let f = swiglu(&gate, &value)?;
        x = x.add(w.linear(&f, &format!("{name}.mlp.down_proj"))?)?;
        x.eval()?;
        checkpoint()?;
        if taps.contains(&layer) {
            outputs.push(x.clone());
        }
    }
    Ok(outputs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::bf16;
    use mlx_rs::{Device, Dtype, with_device};

    fn check_causal_ramp(cpu: bool) -> Result<()> {
        // The entire rendered pear sequence, including all 14 system positions.
        let attention = CausalAttention::new(&[true; 37], 512);
        let q = Array::from_slice(&vec![bf16::ZERO; 37 * 4096], &[1, 32, 37, 128]);
        let k = Array::from_slice(&vec![bf16::ZERO; 37 * 1024], &[1, 8, 37, 128]);
        let slots: Vec<_> = (0..37)
            .flat_map(|j| std::iter::repeat_n(bf16::from_f32(j as f32), 1024))
            .collect();
        let v = heads(&Array::from_slice(&slots, &[1, 37, 1024]), 8)?;
        let out = attention.apply(&q, &k, &v)?.contiguous()?;
        assert_eq!(out.dtype(), Dtype::Bfloat16);
        assert_eq!(out.shape(), &[1, 32, 37, 128]);
        // CPU SDPA rounds individual softmax weights to BF16. Also run the
        // same path in FP32 and round only its output for the exact i/2 check.
        let control = if cpu {
            attention
                .apply(
                    &q.as_dtype(Dtype::Float32)?,
                    &k.as_dtype(Dtype::Float32)?,
                    &v.as_dtype(Dtype::Float32)?,
                )?
                .as_dtype(Dtype::Bfloat16)?
                .contiguous()?
        } else {
            out.clone()
        };
        let control = control.as_slice::<bf16>().as_chunks::<128>().0;
        // A second pass with one basis vector per slot exposes the actual
        // visibility of each key, independently of softmax rounding.
        let basis: Vec<_> = (0..37 * 1024)
            .map(|n| {
                if n / 1024 == n % 128 {
                    bf16::ONE
                } else {
                    bf16::ZERO
                }
            })
            .collect();
        let basis = heads(&Array::from_slice(&basis, &[1, 37, 1024]), 8)?;
        let weights = attention.apply(&q, &k, &basis)?.contiguous()?;
        let weights = weights.as_slice::<bf16>().as_chunks::<128>().0;
        for (index, row) in out
            .as_slice::<bf16>()
            .as_chunks::<128>()
            .0
            .iter()
            .enumerate()
        {
            let i = index % 37;
            let w = &weights[index][..37];
            assert!(w[0] > bf16::ZERO && w[..=i].iter().all(|&x| x == w[0]));
            assert!(
                w[i + 1..].iter().all(|&x| x == bf16::ZERO),
                "future key at row {i}"
            );
            assert_eq!(
                control[index],
                [bf16::from_f32(i as f32 / 2.); 128],
                "head {}, query {i}",
                index / 37
            );
            if cpu {
                // For example B(1/13) * 78 rounds to 6.03125 at query 12.
                let p = bf16::from_f32(1. / (i + 1) as f32);
                let expected = bf16::from_f32(p.to_f32() * (i * (i + 1) / 2) as f32);
                assert_eq!(row, &[expected; 128], "BF16 head {}, query {i}", index / 37);
            }
        }
        Ok(())
    }

    #[test]
    fn causal_ramp_cpu() -> Result<()> {
        with_device(Device::cpu(), || check_causal_ramp(true))
    }

    #[test]
    #[ignore = "RESUT_GPU_TESTS=1 on the reference Mac, no weights"]
    fn causal_ramp_gpu() -> Result<()> {
        assert_eq!(std::env::var("RESUT_GPU_TESTS").as_deref(), Ok("1"));
        with_device(Device::gpu(), || check_causal_ramp(false))
    }
}
