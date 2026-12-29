use super::*;
use half::bf16;

fn unfused_rotation(x: &Array, cos: &Array, sin: &Array) -> Result<Array> {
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

fn assert_exact(actual: &Array, expected: &Array) -> Result<()> {
    assert_eq!(actual.shape(), expected.shape());
    assert_eq!(actual.dtype(), Dtype::Bfloat16);
    assert_eq!(expected.dtype(), Dtype::Bfloat16);
    let actual = actual.contiguous()?;
    let expected = expected.contiguous()?;
    for (i, (a, b)) in actual
        .as_slice::<bf16>()
        .iter()
        .zip(expected.as_slice::<bf16>())
        .enumerate()
    {
        if b.is_nan() {
            assert!(a.is_nan(), "expected NaN at {i}, got {a}");
        } else {
            assert_eq!(a.to_bits(), b.to_bits(), "index {i}: {a} versus {b}");
        }
    }
    Ok(())
}

fn compare_fusion() -> Result<()> {
    // All gate encodings, including subnormals, both zeros, the largest
    // magnitudes, infinities and NaNs. Exercise both packed and dense views.
    let gates: Vec<_> = (0..=u16::MAX).map(bf16::from_bits).collect();
    let values: Vec<_> = (0..gates.len())
        .map(|i| bf16::from_f32((i % 37) as f32 / 7. - 2.))
        .collect();
    let shape = [1, 512, 128];
    let gate = Array::from_slice(&gates, &shape);
    let value = Array::from_slice(&values, &shape);
    let packed = concatenate(&[&gate, &value], -1)?.split_equal(2, -1)?;
    for (g, v) in [(&gate, &value), (&packed[0], &packed[1]), (&value, &gate)] {
        assert_exact(&swiglu(g, v)?, &silu(g)?.multiply(v)?)?;
    }

    let x = gate.reshape(&[1, 256, 2, 128])?.swap_axes(1, 2)?;
    let (cos, sin) = phases(&(0..256).map(|i| [i]).collect::<Vec<_>>(), 128, 10000.)?;
    assert_exact(
        &rotate_pairs(&x, &cos, &sin)?,
        &unfused_rotation(&x, &cos, &sin)?,
    )?;

    // 1 + 1/256 and 1 + 3/256 lie halfway between consecutive BF16
    // values, with opposite nearest-even directions. Include signed zeros.
    let x = Array::from_slice(
        &[
            bf16::ONE,
            bf16::ONE,
            bf16::ONE,
            bf16::ONE,
            bf16::NEG_ZERO,
            bf16::ZERO,
            bf16::ZERO,
            bf16::NEG_ZERO,
        ],
        &[1, 1, 1, 8],
    );
    let cos = Array::from_slice(&[1f32; 4], &[1, 4]);
    let sin = Array::from_slice(&[1f32 / 256., 3. / 256., 0., 0.], &[1, 4]);
    assert_exact(
        &rotate_pairs(&x, &cos, &sin)?,
        &unfused_rotation(&x, &cos, &sin)?,
    )
}

#[test]
fn fused_cpu() -> Result<()> {
    with_device(Device::cpu(), compare_fusion)
}

#[test]
#[ignore = "RESUT_GPU_TESTS=1 on the reference Mac, no weights"]
fn fused_gpu() -> Result<()> {
    assert_eq!(std::env::var("RESUT_GPU_TESTS").as_deref(), Ok("1"));
    with_device(Device::gpu(), compare_fusion)
}
