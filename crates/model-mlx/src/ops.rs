use std::{cell::RefCell, collections::HashMap, path::Path};

use mlx_rs::{
    Array, Device, Dtype, fast, nn,
    ops::{concatenate, sigmoid},
    transforms::compile::compile,
    with_device,
};

use resut_contracts::QuantizedBits;

use crate::{Result, invalid};

pub struct Weights {
    dense: HashMap<String, Array>,
    packed: HashMap<String, crate::affine::Packed>,
}

impl Weights {
    /// Replace each dense coefficient as soon as its FP32 copy is ready.
    /// Evaluating here lets MLX release the mapped input before the next cast.
    pub fn widen_bf16(mut self, mut checkpoint: impl FnMut() -> Result<()>) -> Result<Self> {
        if !self.packed.is_empty() || self.dense.values().any(|a| a.dtype() != Dtype::Bfloat16) {
            return Err(invalid("expected dense BF16 weights"));
        }
        for tensor in self.dense.values_mut() {
            checkpoint()?;
            *tensor = tensor.as_dtype(Dtype::Float32)?;
            tensor.eval()?;
        }
        Ok(self)
    }

    pub fn from_named_arrays(tensors: HashMap<String, Array>) -> Self {
        Self {
            dense: tensors,
            packed: HashMap::new(),
        }
    }

    pub fn load(root: &Path, assets: &[&str], roles: &str, dtype: Dtype) -> Result<Self> {
        Self::load_shards(root, assets, roles, dtype, None)
    }

    pub fn load_affine(
        root: &Path,
        assets: &[&str],
        roles: &str,
        bits: QuantizedBits,
    ) -> Result<Self> {
        Self::load_shards(root, assets, roles, Dtype::Bfloat16, Some(bits))
    }

    fn load_shards(
        root: &Path,
        assets: &[&str],
        roles: &str,
        dtype: Dtype,
        packed: Option<QuantizedBits>,
    ) -> Result<Self> {
        let mut weights = Self::from_named_arrays(HashMap::new());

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
                if let Some(bits) = packed
                    && let Some(coefficient) =
                        crate::affine::Packed::from_shard(bits, &tensors, name, &shape)?
                {
                    if weights
                        .packed
                        .insert(name.to_owned(), coefficient)
                        .is_some()
                    {
                        return Err(invalid(format!("duplicate packed coefficient {name}")));
                    }
                    continue;
                }
                let tensor = tensors
                    .get(name)
                    .ok_or_else(|| invalid(format!("missing {asset}:{name}")))?;
                check(tensor, &shape, dtype, name)?;
                if weights
                    .dense
                    .insert(name.to_owned(), tensor.clone())
                    .is_some()
                {
                    return Err(invalid(format!("duplicate coefficient {name}")));
                }
            }
        }
        if packed.is_some() && weights.packed.is_empty() {
            return Err(invalid(
                "affine transformer contains no packed coefficients",
            ));
        }
        Ok(weights)
    }

    pub fn materialize(&self, checkpoint: &mut impl FnMut() -> Result<()>) -> Result<()> {
        for tensor in self.dense.values() {
            checkpoint()?;
            tensor.eval()?;
        }
        for matrix in self.packed.values() {
            checkpoint()?;
            matrix.materialize()?;
        }
        Ok(())
    }

    pub fn get(&self, name: &str) -> Result<&Array> {
        self.dense
            .get(name)
            .ok_or_else(|| invalid(format!("missing coefficient {name}")))
    }

    pub fn linear(&self, input: &Array, name: &str) -> Result<Array> {
        let weight = format!("{name}.weight");
        match self.packed.get(&weight) {
            Some(matrix) => matrix.apply(input),
            None => Ok(input.matmul(self.get(&weight)?.transpose()?)?),
        }
    }

    pub fn is_packed(&self, name: &str) -> bool {
        self.packed.contains_key(&format!("{name}.weight"))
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

// mlx-rs gives every compiled closure its own cache entry and erases it on
// drop. Reuse shapeless graphs on the calling thread, with no captured arrays.
type Activation = dyn for<'a> FnMut((&'a Array, &'a Array)) -> mlx_rs::error::Result<Array>;
type Rotation = dyn FnMut(&[Array]) -> mlx_rs::error::Result<Vec<Array>>;

thread_local! {
    static ACTIVATE: RefCell<Box<Activation>> = RefCell::new(Box::new(compile(activate, true)));
    static ROTATE: RefCell<Box<Rotation>> = RefCell::new(Box::new(compile(rotate, true)));
}

fn activate((gate, value): (&Array, &Array)) -> mlx_rs::error::Result<Array> {
    let x = gate.as_dtype(Dtype::Float32)?;
    // Round SiLU before the BF16 product.
    x.multiply(sigmoid(&x)?)?
        .as_dtype(gate.dtype())?
        .multiply(value)
}

pub fn swiglu(gate: &Array, value: &Array) -> Result<Array> {
    if gate.dtype() != Dtype::Bfloat16 {
        return Ok(silu(gate)?.multiply(value)?);
    }
    Ok(ACTIVATE.with_borrow_mut(|f| f((gate, value)))?)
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

fn rotate(args: &[Array]) -> mlx_rs::error::Result<Vec<Array>> {
    let dtype = args[0].dtype();
    let x = args[0].as_dtype(Dtype::Float32)?;
    let y = args[1].as_dtype(Dtype::Float32)?;
    let (cos, sin) = (&args[2], &args[3]);
    let a = x.multiply(cos)?.subtract(y.multiply(sin)?)?;
    let b = y.multiply(cos)?.add(x.multiply(sin)?)?;
    Ok(vec![a.as_dtype(dtype)?, b.as_dtype(dtype)?])
}

pub fn rotate_pairs(x: &Array, cos: &Array, sin: &Array) -> Result<Array> {
    let shape = x.shape();
    // Split before widening and round before interleaving. Both layout
    // operations preserve each component's bits.
    let pairs = x.reshape(&[shape[0], shape[1], shape[2], shape[3] / 2, 2])?;
    let mut args = pairs.split_equal(2, -1)?;
    args.push(cos.expand_dims(-1)?);
    args.push(sin.expand_dims(-1)?);
    let components = if x.dtype() == Dtype::Bfloat16 {
        ROTATE.with_borrow_mut(|f| f(&args))?
    } else {
        rotate(&args)?
    };
    Ok(concatenate(&components, -1)?.reshape(shape)?)
}

/// Round the velocity term before adding it to the widened sample.
pub fn euler(sample: &Array, velocity: &Array, delta: f32) -> Result<Array> {
    if sample.dtype() != Dtype::Bfloat16
        || velocity.dtype() != sample.dtype()
        || sample.shape() != velocity.shape()
    {
        return Err(invalid(
            "Euler sample and velocity must have matching BF16 shapes",
        ));
    }
    let term = velocity
        .as_dtype(Dtype::Float32)?
        .multiply(Array::from_f32(delta))?
        .as_dtype(velocity.dtype())?;
    Ok(sample
        .as_dtype(Dtype::Float32)?
        .add(term.as_dtype(Dtype::Float32)?)?
        .as_dtype(velocity.dtype())?)
}

// A query partition still attends to the entire key sequence. Evaluate before
// advancing so even an unfused score kernel cannot allocate all image rows.
pub fn attention_chunks(
    q: &Array,
    k: &Array,
    v: &Array,
    mask: Option<&Array>,
    chunk: i32,
) -> Result<Array> {
    if chunk <= 0 {
        return Err(invalid("query chunk size must be positive"));
    }
    let n = q.shape()[2];
    if n <= chunk {
        return attention(q, k, v, mask);
    }
    let cuts: Vec<_> = (chunk..n).step_by(chunk as usize).collect();
    let masks = mask.map(|m| m.split_at_indices(&cuts, 2)).transpose()?;
    let mut parts = Vec::new();
    for (i, query) in q.split_at_indices(&cuts, 2)?.into_iter().enumerate() {
        let a = attention(&query, k, v, masks.as_ref().map(|m| &m[i]))?;
        a.eval()?;
        parts.push(a);
    }
    Ok(concatenate(&parts, 2)?)
}

#[cfg(test)]
#[path = "ops_tests.rs"]
mod tests;
