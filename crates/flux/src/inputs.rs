use std::path::Path;

use half::bf16;
use mlx_rs::Array;
use tokenizers::{Tokenizer, TruncationParams};

use crate::{Result, invalid};

pub const TEXT_LENGTH: usize = 512;
pub const PACKED_FEATURES: i32 = 128;

#[derive(Clone, Copy, Debug)]
pub struct Geometry {
    rows: i32,
    columns: i32,
}

impl Geometry {
    pub fn new(width: i32, height: i32) -> Result<Self> {
        if width <= 0 || height <= 0 || width % 16 != 0 || height % 16 != 0 {
            return Err(invalid("expected positive image dimensions aligned to 16"));
        }
        let rows = height / 16;
        let columns = width / 16;
        if rows
            .checked_mul(columns)
            .and_then(|n| n.checked_mul(PACKED_FEATURES))
            .is_none()
        {
            return Err(invalid("packed image shape exceeds tensor indexing range"));
        }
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

    pub fn image_positions(self) -> Vec<[i32; 4]> {
        (0..self.rows)
            .flat_map(|row| (0..self.columns).map(move |column| [0, row, column, 0]))
            .collect()
    }

    /// Read contiguous little-endian BF16 samples already in packed layout.
    pub fn noise_from_bytes(self, bytes: &[u8]) -> Result<Array> {
        if bytes.len() != (self.tokens() * PACKED_FEATURES) as usize * 2 {
            return Err(invalid(
                "initial noise byte length does not match packed shape",
            ));
        }
        let values: Vec<_> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&pair| bf16::from_bits(u16::from_le_bytes(pair)))
            .collect();
        if values.iter().any(|value| !value.is_finite()) {
            return Err(invalid("initial noise contains non-finite samples"));
        }
        Ok(Array::from_slice(
            &values,
            &[1, self.tokens(), PACKED_FEATURES],
        ))
    }
}

pub fn text_positions() -> Vec<[i32; 4]> {
    (0..TEXT_LENGTH as i32)
        .map(|slot| [0, 0, 0, slot])
        .collect()
}

#[derive(Debug)]
pub struct ConditioningInput {
    pub token_ids: Vec<u32>,
    pub attention_mask: Vec<u32>,
}

pub struct PromptTokenizer {
    tokenizer: Tokenizer,
    pad_id: u32,
}

impl PromptTokenizer {
    pub fn load(path: &Path) -> Result<Self> {
        let mut tokenizer = Tokenizer::from_file(path)?;
        let pad_id = tokenizer
            .token_to_id("<|endoftext|>")
            .ok_or_else(|| invalid("bundled tokenizer is missing its pad token"))?;
        tokenizer.with_padding(None);
        tokenizer.with_truncation(Some(TruncationParams {
            max_length: TEXT_LENGTH,
            ..Default::default()
        }))?;
        Ok(Self { tokenizer, pad_id })
    }

    pub fn encode(&self, prompt: &str) -> Result<ConditioningInput> {
        // The pinned template's one-user, no-tools, non-thinking generation path.
        let rendered = format!(
            "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        let tokens = self.tokenizer.encode(rendered, false)?;
        let mut token_ids = tokens.get_ids().to_vec();
        let mut attention_mask = vec![1; token_ids.len()];
        token_ids.resize(TEXT_LENGTH, self.pad_id);
        attention_mask.resize(TEXT_LENGTH, 0);
        Ok(ConditioningInput {
            token_ids,
            attention_mask,
        })
    }
}

#[derive(Debug)]
pub struct Schedule {
    pub timesteps: Vec<f32>,
    pub sigmas: Vec<f32>,
}

impl Schedule {
    pub fn new(geometry: Geometry, steps: u16) -> Result<Self> {
        if steps == 0 {
            return Err(invalid("expected a positive step count"));
        }
        let tokens = f64::from(geometry.tokens());
        let m10 = 0.0000873809524 * tokens + 1.89833333;
        let m200 = 0.00016927 * tokens + 0.45666666;
        let shift = if tokens <= 4300.0 {
            m10 + (m200 - m10) * (f64::from(steps) - 10.0) / 190.0
        } else {
            m200
        };
        let exp_shift = shift.exp() as f32;
        let mut sigmas: Vec<_> = (0..steps)
            .map(|i| {
                let raw = 1.0 - f32::from(i) / f32::from(steps);
                exp_shift / (exp_shift + (raw.recip() - 1.0))
            })
            .collect();
        let timesteps = sigmas.iter().map(|sigma| 1000.0 * sigma).collect();
        sigmas.push(0.0);
        Ok(Self { timesteps, sigmas })
    }

    pub fn update(
        &self,
        step: usize,
        time: f32,
        sample: &Array,
        velocity: &Array,
    ) -> Result<Array> {
        if self.timesteps.get(step).map(|t| t.to_bits()) != Some(time.to_bits()) {
            return Err(invalid("scheduler time does not match step"));
        }
        let sigmas = self
            .sigmas
            .get(step..=step + 1)
            .ok_or_else(|| invalid("scheduler step is missing its sigma pair"))?;
        if sample.dtype() != mlx_rs::Dtype::Bfloat16
            || velocity.dtype() != sample.dtype()
            || sample.shape() != velocity.shape()
        {
            return Err(invalid(
                "Euler sample and velocity must have matching BF16 shapes",
            ));
        }
        let term = velocity
            .as_dtype(mlx_rs::Dtype::Float32)?
            .multiply(Array::from_f32(sigmas[1] - sigmas[0]))?
            .as_dtype(velocity.dtype())?;
        Ok(sample
            .as_dtype(mlx_rs::Dtype::Float32)?
            .add(term.as_dtype(mlx_rs::Dtype::Float32)?)?
            .as_dtype(velocity.dtype())?)
    }

    pub fn model_time(time: f32) -> Array {
        let rounded = bf16::from_f32(time).to_f32();
        Array::from_slice(&[bf16::from_f32(rounded / 1000.0)], &[1])
    }
}
