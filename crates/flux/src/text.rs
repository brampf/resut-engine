use mlx_rs::{Array, Dtype, ops::concatenate};

use crate::{
    ConditioningInput, Result,
    inputs::TEXT_LENGTH,
    invalid,
    ops::{Weights, attention, heads, phases, rotate_halves, swiglu, unheads},
};

pub(crate) fn encode(w: &Weights, input: &ConditioningInput) -> Result<Array> {
    let count = input.token_ids.len();
    if count != TEXT_LENGTH
        || input.attention_mask.len() != count
        || input.attention_mask[0] != 1
        || input.attention_mask.iter().any(|&v| v > 1)
        || input.token_ids.iter().any(|&v| v >= 151936)
    {
        return Err(invalid("invalid Qwen conditioning tokens or mask"));
    }
    let count = count as i32;
    let ids = Array::from_slice(&input.token_ids, &[1, count]);
    let mask: Vec<bool> = (0..count as usize)
        .flat_map(|query| {
            input
                .attention_mask
                .iter()
                .enumerate()
                .map(move |(key, valid)| key <= query && *valid == 1)
        })
        .collect();
    let mask = Array::from_slice(&mask, &[1, 1, count, count]);
    let positions: Vec<_> = (0..count).map(|p| [p]).collect();
    let (cos, sin) = phases(&positions, 128, 1_000_000.0)?;
    let cos = cos.as_dtype(Dtype::Bfloat16)?;
    let sin = sin.as_dtype(Dtype::Bfloat16)?;

    let mut x = w.get("model.embed_tokens.weight")?.take_axis(&ids, 0)?;
    let mut taps = Vec::new();
    for layer in 0..27 {
        let name = format!("model.layers.{layer}");
        let a = w.rms(&x, &format!("{name}.input_layernorm"))?;
        let q = heads(&w.linear(&a, &format!("{name}.self_attn.q_proj"))?, 32)?;
        let k = heads(&w.linear(&a, &format!("{name}.self_attn.k_proj"))?, 8)?;
        let v = heads(&w.linear(&a, &format!("{name}.self_attn.v_proj"))?, 8)?;
        let q = rotate_halves(&w.rms(&q, &format!("{name}.self_attn.q_norm"))?, &cos, &sin)?;
        let k = rotate_halves(&w.rms(&k, &format!("{name}.self_attn.k_norm"))?, &cos, &sin)?;
        let a = unheads(&attention(&q, &k, &v, Some(&mask))?)?;
        x = x.add(w.linear(&a, &format!("{name}.self_attn.o_proj"))?)?;
        let f = w.rms(&x, &format!("{name}.post_attention_layernorm"))?;
        let gate = w.linear(&f, &format!("{name}.mlp.gate_proj"))?;
        let value = w.linear(&f, &format!("{name}.mlp.up_proj"))?;
        let f = swiglu(&gate, &value)?;
        x = x.add(w.linear(&f, &format!("{name}.mlp.down_proj"))?)?;
        x.eval()?;
        if matches!(layer, 8 | 17 | 26) {
            taps.push(x.clone());
        }
    }
    Ok(concatenate(&taps, -1)?)
}
