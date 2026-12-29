use half::bf16;
use tokenizers::Tokenizer;

use crate::Result;
pub const STEPS: usize = 40;
pub const TURBO_STEPS: usize = 8;
const TURBO_SIGMAS: [f32; TURBO_STEPS + 1] = [
    1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0,
];
pub const PACKED_FEATURES: usize = 64;
pub const TEXT_LIMIT: usize = 8191;
const SYSTEM: &str = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";
pub(crate) const PREFIX: [u32; 14] = [
    151644, 8948, 198, 1092, 30782, 408, 323, 23643, 279, 3897, 9934, 13, 151645, 198,
];
pub const DROP: usize = PREFIX.len();

pub struct PromptTokenizer(Tokenizer);

impl PromptTokenizer {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let mut tokenizer = Tokenizer::from_bytes(bytes)?;
        tokenizer.with_padding(None);
        tokenizer.with_truncation(None)?;
        Ok(Self(tokenizer))
    }

    pub fn encode(&self, caption: &str) -> Result<ConditioningInput> {
        let rendered = render(caption);
        // Keep merges across the user turn's whitespace boundaries.
        let tokens = self.0.encode(rendered, false)?;
        ConditioningInput::from_token_ids(tokens.get_ids())
    }
}

pub(crate) fn render(caption: &str) -> String {
    let caption = if caption.is_empty() { " " } else { caption };
    format!("{SYSTEM}<|im_start|>user\n{caption}<|im_end|>\n<|im_start|>assistant\n")
}

/// Encode every row causally. Drop the system states only after block 35.
#[derive(Debug)]
pub struct ConditioningInput {
    token_ids: Vec<i64>,
}

impl ConditioningInput {
    /// Replay the same full rendering from recorded token IDs.
    pub fn from_token_ids(ids: &[u32]) -> Result<Self> {
        let retained = ids
            .strip_prefix(&PREFIX)
            .ok_or("unexpected Qwen system prefix")?;
        if retained.is_empty() || retained.iter().any(|&id| id >= 151936) {
            return Err("invalid Qwen language input".into());
        }
        if retained.len() > TEXT_LIMIT {
            return Err(format!(
                "prompt has {} retained tokens, maximum is {TEXT_LIMIT}",
                retained.len()
            )
            .into());
        }
        if let Some(id) = retained.iter().find(|&&id| matches!(id, 151655 | 151656)) {
            return Err(
                format!("image and video placeholders are unsupported (token {id})").into(),
            );
        }
        Ok(Self {
            token_ids: ids.iter().copied().map(i64::from).collect(),
        })
    }

    pub fn token_ids(&self) -> &[i64] {
        &self.token_ids
    }

    pub fn attention_mask(&self) -> Vec<i64> {
        vec![1; self.token_ids.len()]
    }

    pub fn position_ids(&self) -> Vec<i64> {
        (0..self.token_ids.len() as i64).collect()
    }

    pub fn retained(&self) -> usize {
        self.token_ids.len() - DROP
    }

    pub fn joint_positions(&self, image: Geometry) -> Vec<[i64; 3]> {
        let t = self.retained() as i64;
        let h = image.rows as i64;
        let w = image.columns as i64;
        (0..t)
            .map(|p| [p; 3])
            .chain((0..h).flat_map(|r| (0..w).map(move |c| [t, r - h / 2, c - w / 2])))
            .collect()
    }

    /// The metadata groups four consecutive image tokens per true slot.
    pub fn slot_mask(&self, image: Geometry) -> Vec<bool> {
        let mut slots = vec![false; self.retained()];
        slots.resize(self.retained() + image.tokens() / 4, true);
        slots
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Geometry {
    rows: usize,
    columns: usize,
}

impl Geometry {
    pub fn new(width: i32, height: i32) -> Result<Self> {
        let valid = |side: i32| (256..=2560).contains(&side) && side % 32 == 0;
        if !valid(width) || !valid(height) || width * height > 4_194_304 {
            return Err("Qwen-Image-2.1 requires sides of 256–2560 pixels in multiples of 32 and at most 4,194,304 pixels".into());
        }
        Ok(Self {
            rows: height as usize / 16,
            columns: width as usize / 16,
        })
    }

    pub fn rows(self) -> usize {
        self.rows
    }
    pub fn columns(self) -> usize {
        self.columns
    }
    pub fn tokens(self) -> usize {
        self.rows * self.columns
    }
}

pub struct Schedule {
    pub sigmas: Vec<f32>,
    pub timesteps: Vec<f32>,
    pub model_times: Vec<bf16>,
}

impl Schedule {
    pub fn new(image: Geometry) -> Self {
        // Extrapolate in f64. The grid and shift enter the array math as f32.
        let slope = (0.9 - 0.5) / (8192. - 256.);
        let intercept = 0.5 - slope * 256.;
        let shift = (image.tokens() as f64 * slope + intercept).exp() as f32;
        let mut sigmas = [0.; STEPS + 1];
        for (i, sigma) in sigmas[..STEPS].iter_mut().enumerate() {
            let u = (1. - i as f64 / STEPS as f64) as f32;
            *sigma = shift / (shift + (u.recip() - 1.));
        }
        let stretch = (1. - sigmas[STEPS - 1]) / 0.98;
        for sigma in &mut sigmas[..STEPS] {
            *sigma = 1. - (1. - *sigma) / stretch;
        }
        Self::from_sigmas(sigmas.to_vec())
    }

    pub fn turbo() -> Self {
        Self::from_sigmas(TURBO_SIGMAS.to_vec())
    }

    fn from_sigmas(sigmas: Vec<f32>) -> Self {
        let timesteps: Vec<_> = sigmas[..sigmas.len() - 1]
            .iter()
            .map(|s| s * 1000.)
            .collect();
        let model_times = timesteps
            .iter()
            .map(|&t| bf16::from_f32(bf16::from_f32(t).to_f32() / 1000.))
            .collect();
        Self {
            sigmas,
            timesteps,
            model_times,
        }
    }
}
