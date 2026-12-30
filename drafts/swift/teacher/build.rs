// Keep the Engine predictor intact. Only its three input checks and the
// Fourier feature conversion pin BF16 independently of the weights.
fn main() {
    let source = include_str!("../../../crates/flux/src/denoiser.rs");
    assert_eq!(source.matches("Dtype::Bfloat16").count(), 4);
    let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    std::fs::write(
        out.join("wide.rs"),
        source.replace("Dtype::Bfloat16", "Dtype::Float32"),
    )
    .unwrap();
}
