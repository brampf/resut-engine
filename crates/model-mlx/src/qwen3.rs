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
    let mask: Vec<bool> = (0..count as usize)
        .flat_map(|query| {
            attention_mask
                .iter()
                .enumerate()
                .map(move |(key, valid)| key <= query && *valid)
        })
        .collect();
    let mask = Array::from_slice(&mask, &[1, 1, count, count]);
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
        let a = unheads(&attention_chunks(&q, &k, &v, Some(&mask), query_rows)?)?;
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
