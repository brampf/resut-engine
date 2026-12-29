use half::bf16;

use crate::{Geometry, PACKED_FEATURES, Result};

impl Geometry {
    /// Fresh host FP32 normals in [1,128,h,w] order, rounded and packed as [1,S,128].
    /// MT19937 uses the low 32 bits of the seed.
    pub fn noise(self, seed: u64) -> Vec<bf16> {
        let mut rng = Mt19937::new(seed as u32);
        let tokens = self.tokens() as usize;
        let mut packed = vec![bf16::ZERO; tokens * PACKED_FEATURES];
        // Each group uses eight radii followed by eight phases. The feature
        // count guarantees whole groups, including for a one-token grid.
        for start in (0..packed.len()).step_by(16) {
            let u: [f32; 16] = std::array::from_fn(|_| rng.uniform());
            for j in 0..8 {
                let radius = (-2.0 * (1.0 - u[j]).ln()).sqrt();
                // Round the phase once, after multiplying by 2π.
                let angle = (std::f64::consts::TAU * f64::from(u[j + 8])) as f32;
                // Round trig results to FP32 before scaling. Native sinf/cosf
                // can vary at BF16 boundaries between build profiles.
                let (sin, cos) = f64::from(angle).sin_cos();
                for (index, value) in [
                    (start + j, radius * cos as f32),
                    (start + j + 8, radius * sin as f32),
                ] {
                    packed[index % tokens * PACKED_FEATURES + index / tokens] =
                        bf16::from_f32(value);
                }
            }
        }
        packed
    }

    /// Replay realized packed samples without drawing or transposing again.
    pub fn noise_from_bytes(self, bytes: &[u8]) -> Result<Vec<bf16>> {
        if bytes.len() != self.tokens() as usize * PACKED_FEATURES * 2 {
            return Err("initial noise byte length does not match packed shape".into());
        }
        let values: Vec<_> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&pair| bf16::from_le_bytes(pair))
            .collect();
        if values.iter().any(|v| !v.is_finite()) {
            return Err("initial noise contains non-finite samples".into());
        }
        Ok(values)
    }
}

// Standard 32-bit MT19937 recurrence. Only the low 24 bits of each
// tempered word contribute to the FP32 uniform variate.
struct Mt19937 {
    state: [u32; 624],
    index: usize,
}

impl Mt19937 {
    fn new(seed: u32) -> Self {
        let mut state = [seed; 624];
        for i in 1..624 {
            let prev = state[i - 1];
            state[i] = 1_812_433_253u32
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(i as u32);
        }
        Self { state, index: 0 }
    }

    fn uniform(&mut self) -> f32 {
        let i = self.index;
        self.index = (i + 1) % 624;
        let pair = (self.state[i] & 0x8000_0000) | (self.state[self.index] & 0x7fff_ffff);
        let twist = if pair & 1 == 0 { 0 } else { 0x9908_b0df };
        let mut word = self.state[(i + 397) % 624] ^ (pair >> 1) ^ twist;
        self.state[i] = word;
        word ^= word >> 11;
        word ^= (word << 7) & 0x9d2c_5680;
        word ^= (word << 15) & 0xefc6_0000;
        word ^= word >> 18;
        (word & 0x00ff_ffff) as f32 / 16_777_216.
    }
}
