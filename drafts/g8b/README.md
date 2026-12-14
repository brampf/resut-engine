# G8b qualification probe

The patch records the exact Rust experiment that hit the Klein boat
stop. The workspace builds without it. It packs weights in memory from
the read-only retained BF16 conversions and uses the paired model test
to verify both free-running and fixed-input metrics. It writes the
captured, byte-validated PNGs below ignored `build/g8b-blind-review/`.

To reproduce the recorded result on the reference Mac, use a clean
Engine checkout of the G8b branch with the local native toolchain,
retained BF16 stores and approved G3a handoff. The paired test is
expected to fail on boat.

```sh
git apply --check drafts/g8b/qualification.patch
git apply drafts/g8b/qualification.patch
. ./tools/native/env.sh
export CARGO_TARGET_DIR="$PWD/build/g8b-target" CMAKE_BUILD_PARALLEL_LEVEL=6
export RESUT_GPU_TESTS=1
: "${RESUT_GPU_LOCK:?set to the shared GPU lock file}"
lockf -k "$RESUT_GPU_LOCK" cargo test --locked -p resut-model-mlx --lib q8_affine_matches_r3_probe -- --include-ignored --nocapture
lockf -k "$RESUT_GPU_LOCK" cargo test --locked -p resut-flux -p resut-z-image --test model g3a_reference_acceptance -- --include-ignored --nocapture --test-threads=1
lockf -k "$RESUT_GPU_LOCK" cargo test --locked -p resut-flux -p resut-z-image --test model r3_q8_paired_acceptance -- --include-ignored --nocapture --test-threads=1
git apply --reverse drafts/g8b/qualification.patch
```

[Measured failure and evidence inventory](../../docs/validation/RESULTS.md#g8b--8-bit-qualification-stopped).
