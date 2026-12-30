use std::path::Path;

use mlx_rs::{Array, Dtype};
use tokenizers::{Tokenizer, TruncationParams};

use crate::{Result, invalid, ops::check};

pub const TEXT_LENGTH: usize = 512;
const CHANNELS: i32 = 16;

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
        let (rows, columns) = (height / 16, width / 16);
        if rows > 512 || columns > 512 {
            return Err(invalid("image geometry exceeds rotary coordinate limits"));
        }
        Ok(Self { rows, columns })
    }

    pub fn rows(self) -> i32 {
        self.rows
    }

    pub fn columns(self) -> i32 {
        self.columns
    }

    pub fn noise_shape(self) -> [i32; 4] {
        [1, CHANNELS, self.rows * 2, self.columns * 2]
    }

    /// Replay little-endian FP32 noise in contiguous NCHW order.
    pub fn noise_from_bytes(self, bytes: &[u8]) -> Result<Array> {
        let shape = self.noise_shape();
        if bytes.len() != shape.iter().product::<i32>() as usize * 4 {
            return Err(invalid(
                "initial noise byte length does not match the solver grid",
            ));
        }
        let values: Vec<_> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&pair| f32::from_le_bytes(pair))
            .collect();
        if values.iter().any(|value| !value.is_finite()) {
            return Err(invalid("initial noise contains non-finite samples"));
        }
        Ok(Array::from_slice(&values, &shape))
    }
}

#[derive(Debug)]
pub struct ConditioningInput {
    pub token_ids: Vec<u32>,
    pub attention_mask: Vec<bool>,
}

pub struct PromptTokenizer {
    tokenizer: Tokenizer,
    pad_id: u32,
}

impl PromptTokenizer {
    pub fn load(path: &Path) -> Result<Self> {
        Self::from_bytes(&std::fs::read(path)?)
    }

    pub(crate) fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let mut tokenizer = Tokenizer::from_bytes(bytes)?;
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
        // The pinned one-user template enables thinking and ends at the assistant prefix.
        let rendered = format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n");
        let tokens = self.tokenizer.encode(rendered, false)?;
        let mut token_ids = tokens.get_ids().to_vec();
        let mut attention_mask = vec![true; token_ids.len()];
        token_ids.resize(TEXT_LENGTH, self.pad_id);
        attention_mask.resize(TEXT_LENGTH, false);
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
    pub fn new(steps: u16) -> Result<Self> {
        if steps < 2 {
            return Err(invalid("Z-Image schedule requires at least two steps"));
        }
        let mut sigmas: Vec<_> = (0..steps)
            .rev()
            .map(|i| {
                let s = (f64::from(i) / f64::from(steps - 1)) as f32;
                3.0 * s / (1.0 + 2.0 * s)
            })
            .collect();
        let timesteps = sigmas.iter().map(|sigma| 1000.0 * sigma).collect();
        sigmas.push(0.0);
        Ok(Self { timesteps, sigmas })
    }

    /// Count evaluations before the terminal zero-length Euler interval.
    pub fn effective_evaluations(&self) -> usize {
        self.sigmas
            .windows(2)
            .take_while(|pair| pair[0] != pair[1])
            .count()
    }

    pub fn model_time(time: f32) -> Array {
        Array::from_slice(&[(1000.0 - time) / 1000.0], &[1])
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
        check(sample, velocity.shape(), Dtype::Float32, "Euler sample")?;
        check(velocity, sample.shape(), Dtype::Float32, "Euler velocity")?;
        Ok(sample.add(velocity.multiply(Array::from_f32(sigmas[1] - sigmas[0]))?)?)
    }
}
