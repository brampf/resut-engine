use std::{collections::HashMap, path::Path};

use mlx_rs::{Array, Device, Dtype, fast, nn, ops::concatenate, with_device};
use resut_model_store::Bf16Shard;

use crate::{Result, invalid};

pub struct Weights(HashMap<String, Array>);

impl Weights {
    pub fn load_mapped_bf16(shards: &[Bf16Shard]) -> Result<Self> {
        let mut weights = HashMap::new();
        for shard in shards {
            for range in shard.tensors() {
                let tensor = crate::mapped::tensor(shard.file(), range)?;
                if weights.insert(range.name.clone(), tensor).is_some() {
                    return Err(invalid(format!("duplicate coefficient {}", range.name)));
                }
            }
        }
        Ok(Self(weights))
    }

    pub fn load(root: &Path, assets: &[&str], roles: &str, dtype: Dtype) -> Result<Self> {
        let mut weights = HashMap::new();
        for asset in assets {
            // MLX attaches lazy file reads to the selected stream. File loading
            // uses the CPU stream even when the caller selected Metal for math.
            let tensors = with_device(Device::cpu(), || Array::load_safetensors(root.join(asset)))?;
            for row in roles.lines().skip(1) {
                let columns: Vec<_> = row.split('\t').collect();
                if columns[0] != *asset || columns[4] != "active" {
                    continue;
                }
                let name = columns[1];
                let shape: Vec<i32> = columns[3]
                    .split('×')
                    .map(str::parse)
                    .collect::<std::result::Result<_, _>>()?;
                let tensor = tensors
                    .get(name)
                    .ok_or_else(|| invalid(format!("missing {asset}:{name}")))?;
                check(tensor, &shape, dtype, name)?;
                if weights.insert(name.to_owned(), tensor.clone()).is_some() {
                    return Err(invalid(format!("duplicate coefficient {name}")));
                }
            }
        }
        Ok(Self(weights))
    }

    pub fn materialize(&self, checkpoint: &mut impl FnMut() -> Result<()>) -> Result<()> {
        for tensor in self.0.values() {
            checkpoint()?;
            tensor.eval()?;
        }
        Ok(())
    }

    pub fn get(&self, name: &str) -> Result<&Array> {
        self.0
            .get(name)
            .ok_or_else(|| invalid(format!("missing coefficient {name}")))
    }

    pub fn linear(&self, input: &Array, name: &str) -> Result<Array> {
        Ok(input.matmul(self.get(&format!("{name}.weight"))?.transpose()?)?)
    }

    pub fn affine(&self, input: &Array, name: &str) -> Result<Array> {
        Ok(self
            .linear(input, name)?
            .add(self.get(&format!("{name}.bias"))?)?)
    }

    pub fn rms(&self, input: &Array, name: &str, epsilon: f32) -> Result<Array> {
        let norm = fast::rms_norm(input, None, epsilon)?;
        Ok(norm.multiply(self.get(&format!("{name}.weight"))?)?)
    }
}

pub fn check(x: &Array, shape: &[i32], dtype: Dtype, name: &str) -> Result<()> {
    if x.shape() != shape || x.dtype() != dtype {
        return Err(invalid(format!(
            "{name}: expected {shape:?} {dtype:?}, got {:?} {:?}",
            x.shape(),
            x.dtype()
        )));
    }
    Ok(())
}

pub fn silu(x: &Array) -> Result<Array> {
    Ok(nn::silu(x.as_dtype(Dtype::Float32)?)?.as_dtype(x.dtype())?)
}

pub fn swiglu(gate: &Array, value: &Array) -> Result<Array> {
    Ok(silu(gate)?.multiply(value)?)
}

pub fn heads(input: &Array, count: i32) -> Result<Array> {
    let shape = input.shape();
    Ok(input
        .reshape(&[shape[0], shape[1], count, -1])?
        .swap_axes(1, 2)?)
}

pub fn unheads(input: &Array) -> Result<Array> {
    let shape = input.shape();
    Ok(input.swap_axes(1, 2)?.reshape(&[shape[0], shape[2], -1])?)
}

pub fn attention(q: &Array, k: &Array, v: &Array, mask: Option<&Array>) -> Result<Array> {
    let scale = (q.shape()[3] as f32).sqrt().recip();
    Ok(fast::scaled_dot_product_attention(
        q,
        k,
        v,
        scale,
        mask.map(fast::ScaledDotProductAttentionMask::Array),
        None,
    )?)
}

/// Build [token, half-head] phases for either one axis or a concatenation of axes.
pub fn phases<const AXES: usize>(
    positions: &[[i32; AXES]],
    width: i32,
    base: f32,
) -> Result<(Array, Array)> {
    let half = width / 2;
    let frequencies: Vec<_> = (0..half)
        .map(|i| base.powf(-(i as f32) / half as f32))
        .collect();
    let angles: Vec<_> = positions
        .iter()
        .flatten()
        .flat_map(|&p| frequencies.iter().map(move |&f| p as f32 * f))
        .collect();
    let angles = Array::from_slice(&angles, &[positions.len() as i32, half * AXES as i32]);
    Ok((angles.cos()?, angles.sin()?))
}

pub fn rotate_halves(x: &Array, cos: &Array, sin: &Array) -> Result<Array> {
    let halves = x.split_equal(2, -1)?;
    let a = halves[0]
        .multiply(cos)?
        .subtract(halves[1].multiply(sin)?)?;
    let b = halves[1].multiply(cos)?.add(halves[0].multiply(sin)?)?;
    Ok(concatenate(&[a, b], -1)?)
}

pub fn rotate_pairs(x: &Array, cos: &Array, sin: &Array) -> Result<Array> {
    let shape = x.shape();
    let pairs =
        x.as_dtype(Dtype::Float32)?
            .reshape(&[shape[0], shape[1], shape[2], shape[3] / 2, 2])?;
    let halves = pairs.split_equal(2, -1)?;
    let cos = cos.expand_dims(-1)?;
    let sin = sin.expand_dims(-1)?;
    let a = halves[0]
        .multiply(&cos)?
        .subtract(halves[1].multiply(&sin)?)?;
    let b = halves[1].multiply(&cos)?.add(halves[0].multiply(&sin)?)?;
    Ok(concatenate(&[a, b], -1)?
        .reshape(shape)?
        .as_dtype(x.dtype())?)
}
