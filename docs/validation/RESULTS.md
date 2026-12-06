# Verification results

## G5b — FLUX.2 Klein 4B BF16

Implementation commit `12c3269019f799e05b7e327b6e90b685c12674a7`.
The reference comparison is blocked by the missing approved G3a tensor
handoff. The frozen file retains SHA-256
`aeff5b4b3bf4b7db3ad9051c8fb10ad5b00d278c49b07dc2c5d5f81e48697d25`.
No gating differences or borderline passes have been measured.

### Build and tiers

The run used the reference Apple M5 Pro Mac with 64 GiB, arm64 macOS
27.2.1 (26B131), Rust 1.99.1, Xcode 27.2 (27B52) and Metal 32023.922.
The production dependency used mlx-rs 0.34.0, mlx-sys 0.7.0, MLX C
`a341b4925024b88b2c593468f16e12f5e17315da` and MLX 0.32.2
`1f8e74e3f12f31365464a6867c6579f0e9b29d85`.

The CMake build ran with `tools/metal` prepended to PATH (ADR 0005)
and used the retained G1 native sources already under `build/`. The
verbose build log shows SDK-qualified Metal compile calls and linking
of the 183,870,464-byte `build/g5b-metallib/mlx.metallib`.
Its SHA-256 was
`d523d6022efced2817e305fdca37c325868f670d96487aaf24a6864bcda3c722`.
The model weights came from the verified G5a store, opened read-only.
[Build decision](../adr/0010-flux-bf16-pipeline.md).

| Tier | Check | Result |
| --- | --- | --- |
| Pure | `cargo fmt --check` | Passed |
| Pure | `cargo clippy --workspace --all-targets -- -D warnings` | Passed |
| Pure | `cargo test --workspace` | 26 passed, 3 opt-in tests ignored. Includes domain purity and per-channel metric math. |
| GPU | `RESUT_GPU_TESTS=1 cargo test -p resut-flux --test gpu -- --ignored --nocapture` | Passed synthetic BF16 matmul and Euler update on Metal. |
| Model smoke | `RESUT_GPU_TESTS=1 cargo test -p resut-flux --test model verified_store_smoke -- --ignored --nocapture` | Passed all three tokenizer checks and real-weight pear and boat execution. |
| Model acceptance | `RESUT_GPU_TESTS=1 cargo test -p resut-flux --test model g3a_reference_acceptance -- --ignored --nocapture` | Blocked at missing `artifacts/g3a/manifest.json` before tensor comparisons. |

### Exact checks and image smoke

| Case | Token IDs and mask | Positions, timestep/sigma arrays and recorded model times | Serialized noise | Real-weight smoke |
| --- | --- | --- | --- | --- |
| Pear, 256 × 256 | Bit-exact | Bit-exact | Bit-exact | Green pear on a white plate in soft light |
| Boat, 320 × 256 | Bit-exact | Bit-exact | Bit-exact | Red paper boat with its reflection under a gray sky |
| Pitcher, 1024 × 1024 | Bit-exact | Bit-exact | Blocked by missing G3a tensor file | Pending |

The two smoke images had finite, nonconstant RGB in [0,1] at their
requested dimensions. The two-case run reported a peak of
15,212,992,866 bytes from MLX. This is an allocator measurement from
the smoke process. Admission planning belongs to G5c. Local evidence
includes `build/g5b-smoke.log` and the two `build/g5b-*-smoke.png` images.

### Effective precision (MOD-004)

| Component | Observed storage or output | Explicit arithmetic boundaries |
| --- | --- | --- |
| Tokenizer and geometry | Integer IDs, key mask and positions | CPU tokenization and indexing |
| Text encoder | BF16 weights and conditioning | FP32 RMS reduction, BF16 normalized values before gains. FP32 rotary phases cast to BF16 before rotation. |
| Denoiser | BF16 weights, time input and velocity | FP32 sinusoidal features and rotary products. BF16 time MLP input. Stock MLX attention uses FP32 softmax. |
| Euler scheduler | FP32 timestep and sigma arrays. BF16 sample, velocity and returned update. | FP32 delta and multiply, BF16 rounded product, FP32 addition, BF16 rounding at return. |
| VAE | BF16 weights, packed latent boundary and raw RGB | FP32 group normalization and activation internals with BF16 outputs. |
| Image | FP32 NHWC RGB | FP32 scaling and clamp to [0,1]. |

The table records the checked shapes and dtypes at the executable
boundaries and the explicit widening in the implementation. Internal
Metal accumulators are selected by the stock MLX kernels.

### Pending reference evidence and teacher-forced proposal

The full reference runner requires the approved G3a manifest and FLUX
BF16 and FP32 Safetensors files for pear, boat and pitcher, staged under
`artifacts/g3a/`. The tracked fixture binds the BF16 files and teacher-forced
tensor roles. The approved manifest binds the FP32 witnesses. The optional
isolated R1 block tensor artifacts were also absent. The prescribed
per-stage checks use G3a inputs.

The runner measures all five frozen metrics on all nine gated boundaries
per case and reports passes at 95% or more of any bar as borderline.
It also records each teacher-forced BF16 distance and prints a proposed bar
of 1.25 times the maximum observed per metric and stage across the three
cases. This mirrors G3a's margin convention for a new, separately approved
set of limits. Numeric teacher-forced bars are pending measurements.
The trajectory run, the paired visual comparison and the 1024 × 1024
model check remain pending. The pipeline uses recorded packed noise for
reference replay. Seed-to-noise parity is outside the demonstrated coverage.
