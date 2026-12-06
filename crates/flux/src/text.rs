use mlx_rs::{Array, ops::concatenate};

use crate::{ConditioningInput, Result, inputs::TEXT_LENGTH, invalid, ops::Weights};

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
    let mask: Vec<_> = input
        .attention_mask
        .iter()
        .map(|&valid| valid == 1)
        .collect();
    let taps = resut_model_mlx::qwen3::encode(w, &input.token_ids, &mask, &[8, 17, 26])?;
    Ok(concatenate(&taps, -1)?)
}
