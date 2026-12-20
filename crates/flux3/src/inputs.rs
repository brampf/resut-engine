use std::path::Path;

use tokenizers::Tokenizer;

use crate::Result;

/// Maximum rendered length measured for the served FP32 profile.
pub const TEXT_LIMIT: usize = 240;
const TOKENIZER_LIMIT: usize = 8192;
pub const PACKED_FEATURES: usize = 128;
pub const STEPS: usize = 16;
const PAD: u32 = 151643;

pub struct PromptTokenizer(Tokenizer);

impl PromptTokenizer {
    pub fn load(path: &Path) -> Result<Self> {
        Self::from_bytes(&std::fs::read(path)?)
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let mut tokenizer = Tokenizer::from_bytes(bytes)?;
        if tokenizer.token_to_id("<|endoftext|>") != Some(PAD) {
            return Err("unexpected FLUX 3 padding token".into());
        }
        tokenizer.with_padding(None);
        tokenizer.with_truncation(None)?;
        Ok(Self(tokenizer))
    }

    /// Apply the measured serving limit without truncating the reference rendering.
    pub fn encode_for_inference(&self, caption: &str) -> Result<ConditioningInput> {
        self.render(caption, TEXT_LIMIT)
    }

    /// The reference tokenizer also supports inputs beyond the serving envelope.
    pub fn encode(&self, caption: &str) -> Result<ConditioningInput> {
        self.render(caption, TOKENIZER_LIMIT)
    }

    fn render(&self, caption: &str, limit: usize) -> Result<ConditioningInput> {
        // Encode once so merges at caption boundaries affect the actual limit.
        let rendered = format!("<|im_start|>user\n{caption}<|im_end|>\n<|im_start|>assistant\n");
        let tokens = self.0.encode(rendered, false)?;
        ConditioningInput::new(tokens.get_ids().to_vec(), limit)
    }
}

#[derive(Debug)]
pub struct ConditioningInput {
    pub token_ids: Vec<u32>,
    pub attention_mask: Vec<u32>,
    pub position_ids: Vec<u32>,
}

impl ConditioningInput {
    fn new(mut token_ids: Vec<u32>, limit: usize) -> Result<Self> {
        let real = token_ids.len();
        if real > limit {
            return Err(format!("rendered prompt has {real} tokens, maximum is {limit}").into());
        }
        let padded = real.next_multiple_of(80).min(TOKENIZER_LIMIT);
        token_ids.resize(padded, PAD);
        let mut attention_mask = vec![1; real];
        attention_mask.resize(padded, 0);
        let mut position_ids: Vec<_> = (0..real as u32).collect();
        position_ids.resize(padded, 1);
        Ok(Self {
            token_ids,
            attention_mask,
            position_ids,
        })
    }

    /// Causality uses slot order even for queries whose rotary position is 1.
    pub fn visible_keys(&self, query: usize) -> impl Iterator<Item = bool> + '_ {
        self.attention_mask
            .iter()
            .enumerate()
            .map(move |(key, &real)| key <= query && real == 1)
    }

    /// The denoiser keeps padded queries and assigns them consecutive positions.
    pub fn text_positions(&self) -> Vec<[f32; 4]> {
        (0..self.token_ids.len())
            .map(|slot| [0., 0., 0., slot as f32])
            .collect()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Geometry {
    rows: i32,
    columns: i32,
}

impl Geometry {
    pub fn new(width: i32, height: i32) -> Result<Self> {
        if width <= 0 || height <= 0 || width % 16 != 0 || height % 16 != 0 {
            return Err("expected positive image dimensions aligned to 16".into());
        }
        let (rows, columns) = (height / 16, width / 16);
        rows.checked_mul(columns)
            .and_then(|n| n.checked_mul(PACKED_FEATURES as i32))
            .ok_or("packed image shape exceeds tensor indexing range")?;
        Ok(Self { rows, columns })
    }

    pub fn rows(self) -> i32 {
        self.rows
    }
    pub fn columns(self) -> i32 {
        self.columns
    }
    pub fn tokens(self) -> i32 {
        self.rows * self.columns
    }

    pub fn image_positions(self) -> Vec<[f32; 4]> {
        (0..self.rows)
            .flat_map(|row| {
                (0..self.columns).map(move |column| [0., row as f32 * 0.5, column as f32 * 0.5, 0.])
            })
            .collect()
    }
}

#[derive(Debug)]
pub struct Schedule {
    pub timesteps: [f32; STEPS],
    pub sigmas: [f32; STEPS + 1],
    /// Source and destination for each prediction, including the final zero target.
    pub model_times: [(f32, f32); STEPS],
}

impl Schedule {
    pub fn new(steps: u16) -> Result<Self> {
        if usize::from(steps) != STEPS {
            return Err("FLUX 3 Image Klein requires 16 steps".into());
        }
        let sigmas = std::array::from_fn(|i| {
            let u = (STEPS - i) as f32 / STEPS as f32;
            (6.93 * u) / (1.0 + 5.93 * u)
        });
        let timesteps = std::array::from_fn(|i| sigmas[i] * 1000.);
        let time = |i| timesteps.get(i).copied().unwrap_or(0.) / 1000.;
        let model_times = std::array::from_fn(|i| (time(i), time(i + 1)));
        Ok(Self {
            timesteps,
            sigmas,
            model_times,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn padding_and_causality_follow_extent_even_for_literal_pad_tokens() {
        for (real, padded) in [
            (79, 80),
            (80, 80),
            (81, 160),
            (240, 240),
            (241, 320),
            (8160, 8160),
            (8161, 8192),
            (8192, 8192),
        ] {
            let input = ConditioningInput::new(vec![PAD; real], TOKENIZER_LIMIT).unwrap();
            assert_eq!(input.token_ids.len(), padded);
            assert_eq!(
                ConditioningInput::new(vec![PAD; real], TEXT_LIMIT).is_ok(),
                real <= TEXT_LIMIT
            );
            assert_eq!(input.visible_keys(2).filter(|v| *v).count(), 3);
            assert!(
                input
                    .visible_keys(padded - 1)
                    .eq((0..padded).map(|key| key < real))
            );
            assert!(input.position_ids[real..].iter().all(|&p| p == 1));
            assert_eq!(input.text_positions()[padded - 1][3], (padded - 1) as f32);
        }
        assert!(ConditioningInput::new(vec![PAD; 8193], TOKENIZER_LIMIT).is_err());
    }
}
