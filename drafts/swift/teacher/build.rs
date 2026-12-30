// Keep the Engine predictor intact. Only its three input checks and the
// Fourier feature conversion pin BF16 independently of the weights.
fn main() {
    // Expose the repository's private T2 blockwise witness in the draft binary only.
    let diagnostic = include_str!("../../../crates/qwen-image/tests/support/step_fp32.rs");
    let body = diagnostic
        .split_once("fn tensors()")
        .unwrap()
        .1
        .split_once("#[test]")
        .unwrap()
        .0;
    std::fs::write(
        std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join("step.rs"),
        format!("fn tensors(){body}"),
    )
    .unwrap();
    let source = include_str!("../../../crates/flux/src/denoiser.rs");
    assert_eq!(source.matches("Dtype::Bfloat16").count(), 4);
    let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    std::fs::write(
        out.join("wide.rs"),
        source.replace("Dtype::Bfloat16", "Dtype::Float32"),
    )
    .unwrap();
}
