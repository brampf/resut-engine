//! MLX 0.32.2 groupwise affine 8-bit packing and matrix multiplication.
use half::bf16;
use mlx_rs::{
    Array, Device, Dtype,
    ops::{QuantizeOptions, QuantizedMatmulOptions, quantize, quantized_matmul},
    with_device,
};

use crate::{Result, invalid, ops::check};

const GROUP_SIZE: i32 = 64;

pub(crate) struct Packed {
    codes: Array,
    scales: Array,
    offsets: Array,
}

impl Packed {
    pub fn from_shard(
        tensors: &std::collections::HashMap<String, Array>,
        name: &str,
        shape: &[i32],
    ) -> Result<Option<Self>> {
        let codes_name = format!("{name}.q8_codes");
        let Some(codes) = tensors.get(&codes_name) else {
            return Ok(None);
        };
        let [rows, width] = *shape else {
            return Err(invalid(format!("{name}: Q8 source must be a matrix")));
        };
        let coefficient = |suffix: &str| {
            let key = format!("{name}.{suffix}");
            tensors
                .get(&key)
                .cloned()
                .ok_or_else(|| invalid(format!("missing packed coefficient {key}")))
        };
        let scales = coefficient("q8_scales")?;
        let offsets = coefficient("q8_offsets")?;
        check(codes, &[rows, width / 4], Dtype::Uint32, &codes_name)?;
        check(
            &scales,
            &[rows, width / GROUP_SIZE],
            Dtype::Bfloat16,
            &format!("{name}.q8_scales"),
        )?;
        check(
            &offsets,
            &[rows, width / GROUP_SIZE],
            Dtype::Bfloat16,
            &format!("{name}.q8_offsets"),
        )?;
        Ok(Some(Self {
            codes: codes.clone(),
            scales,
            offsets,
        }))
    }

    pub fn materialize(&self) -> Result<()> {
        mlx_rs::transforms::eval([&self.codes, &self.scales, &self.offsets])?;
        Ok(())
    }

    pub fn apply(&self, input: &Array) -> Result<Array> {
        if input.dtype() != Dtype::Bfloat16 {
            return Err(invalid("Q8 linear expects BF16 activations"));
        }
        Ok(quantized_matmul(
            input,
            &self.codes,
            &self.scales,
            Some(&self.offsets),
            QuantizedMatmulOptions {
                transpose: true,
                group_size: Some(GROUP_SIZE),
                bits: Some(8),
                ..Default::default()
            },
        )?)
    }
}

/// Convert one canonical little-endian BF16 matrix. The caller owns the
/// store transaction and validates the three returned payload lengths.
pub fn pack_matrix(bytes: &[u8], [rows, width]: [i32; 2]) -> Result<[Vec<u8>; 3]> {
    if rows <= 0
        || width <= 0
        || width % GROUP_SIZE != 0
        || bytes.len() != 2 * rows as usize * width as usize
    {
        return Err(invalid(
            "Q8 conversion requires a BF16 matrix with width divisible by 64",
        ));
    }
    let input = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|word| bf16::from_bits(u16::from_le_bytes(*word)))
        .collect::<Vec<_>>();
    with_device(Device::gpu(), || {
        let input = Array::from_slice(&input, &[rows, width]);
        let (codes, scales, offsets) = quantize(
            &input,
            QuantizeOptions {
                group_size: Some(GROUP_SIZE),
                bits: Some(8),
                ..Default::default()
            },
        )?;
        let offsets = offsets.ok_or_else(|| invalid("affine quantizer omitted offsets"))?;
        check(&codes, &[rows, width / 4], Dtype::Uint32, "Q8 codes")?;
        for weights in [&scales, &offsets] {
            check(
                weights,
                &[rows, width / GROUP_SIZE],
                Dtype::Bfloat16,
                "Q8 metadata",
            )?;
        }
        mlx_rs::transforms::eval([&codes, &scales, &offsets])?;
        let words = codes
            .try_as_slice::<u32>()?
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect();
        let metadata = |tensor: &Array| -> Result<Vec<u8>> {
            Ok(tensor
                .try_as_slice::<bf16>()?
                .iter()
                .flat_map(|word| word.to_bits().to_le_bytes())
                .collect())
        };
        Ok([words, metadata(&scales)?, metadata(&offsets)?])
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "set RESUT_GPU_TESTS=1 and hold the shared Metal lock"]
    fn q8_affine_matches_r3_probe() {
        assert_eq!(std::env::var("RESUT_GPU_TESTS").as_deref(), Ok("1"));
        let group = [-7.0_f32, -5.0, -3.0, -1.0, 1.0, 3.0, 5.0, 7.0].repeat(8);
        let source = |values: &[f32]| {
            values
                .iter()
                .flat_map(|&value| bf16::from_f32(value).to_bits().to_le_bytes())
                .collect::<Vec<_>>()
        };
        let metadata =
            |bytes: &[u8]| bf16::from_bits(u16::from_le_bytes(bytes.try_into().unwrap())).to_f32();
        let [codes, scales, offsets] = pack_matrix(&source(&group), [1, 64]).unwrap();
        assert_eq!(&codes[..4], &0x92b7_dbff_u32.to_le_bytes());
        assert_eq!(metadata(&scales), -0.0546875);
        assert_eq!(metadata(&offsets), 7.0);
        for value in [0.0, 2.0, -2.0] {
            let [codes, _, offsets] = pack_matrix(&source(&[value; 64]), [1, 64]).unwrap();
            assert_eq!(codes, [0; 64]);
            assert_eq!(metadata(&offsets), value);
        }
    }
}
