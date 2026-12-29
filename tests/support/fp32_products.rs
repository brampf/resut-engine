use mlx_rs::{Array, Dtype};

/// Multiplication by identity distinguishes product rounding from reduction
/// order. This shape and the fractional inputs exercise MLX's Metal matmul.
pub fn identity_product(dtype: Dtype) -> (Vec<u32>, Vec<u32>) {
    let shape = [512, 512];
    let mut eye = vec![0f32; 512 * 512];
    for i in 0..512 {
        eye[i * 513] = 1.;
    }
    let input: Vec<_> = (0..512 * 512).map(|i| (i % 997) as f32 / 997.).collect();
    let x = Array::from_slice(&input, &shape).as_dtype(dtype).unwrap();
    let identity = Array::from_slice(&eye, &shape).as_dtype(dtype).unwrap();
    let y = x.matmul(identity).unwrap();
    let bits = |array: &Array| {
        let widened = array.as_dtype(Dtype::Float32).unwrap();
        widened.eval().unwrap();
        widened
            .as_slice::<f32>()
            .iter()
            .map(|x| x.to_bits())
            .collect()
    };
    (bits(&x), bits(&y))
}
