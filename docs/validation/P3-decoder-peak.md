# P3 · Shared VAE decoder peak

19 December 2026 · M5 Pro, 64 GiB, macOS 27.3, Xcode 27.3, Rust 1.99.1,
MLX 0.32.2 and mlx-rs 0.34.0. [ADR 0014](../adr/0014-z-image-bf16-pipeline.md#shared-decoder-memory-p3).

## Verification

- Decoder `3ddf077` on `f35aa62`. The Z-Image test stopped before inference
  with `UnsafePath` on both commits. Its helper passed a root containing
  parent traversal. Test-only fix `4a4cd03` resolves that root as FLUX does.
  Store checks, fixtures and frozen schema 8 tolerances are unchanged.
- With the [native environment](engine-development.md#development-checks),
  `cargo fmt --check`, `cargo clippy --locked --workspace -- -D warnings`,
  focused tests for the three model crates (12 passed) and
  `cargo test --locked --workspace` (72 passed, 21 opt-in ignored) passed.
- Built both model tests with `cargo test --locked -p resut-flux -p resut-z-image --test model --no-run`.
  Ran each under `lockf -k "$RESUT_GPU_LOCK"` with `RESUT_GPU_TESTS=1` and
  `g3a_reference_acceptance --exact --ignored --nocapture --test-threads=1`.
- FLUX passed on `3ddf077`. All 255 metric lines, including two borderline
  results, matched the retained G6b round 4 log at printed precision.
  Z-Image on `4a4cd03` completed pear and boat and printed 45 teacher-forced
  pitcher metrics. All 255 printed metrics matched, with 60 unmeasured. All five
  completed PPM files matched the retained outputs byte for byte.

## Safety stop and outstanding evidence

During Z-Image pitcher, pressure rose from 1 to 2 and host swap from
758.19 to 926.50 MiB (+168.31 MiB, limit 128). The monitor terminated
the test at the first violating sample. The final sampling gap was 1.61 s.
Thermal state was nominal. The last process footprint was 41.21 GiB.
The suite produced no final MLX peak. Four lock intervals including
the two path failures took at most 63.48 s of 1,800 s.
One-minute load ranged from 2.62 to 8.29. Indexing overlapped both
suites and a build overlapped FLUX. Treat test timings as contended.

**Blocked.** No release CLI jobs or two-model daemon test ran. P2's
4.17 GiB reduction per model at 1920×1088 was an isolated decoder replay.
P3 whole-job peaks, footprints, decode and wall times and PNG equality
remain unverified. Admission stays unchanged and becomes more conservative
where peak memory falls. Recalibration is separate follow-up work.

Retained P2 R0 whole-job baselines use one cold and three warm BF16 pear
jobs per cell (seed 42, four Klein steps or nine Z-Image steps).
Times are seconds. Warm values are medians. Footprint is the daemon's
lifetime high-water mark at CLI return.

| Model | Size | MLX peak GiB | Footprint GiB cold / warm | Decode cold / warm | CLI cold / warm |
| --- | --- | ---: | ---: | ---: | ---: |
| Klein | 512² | 15.334 | 9.11 / 9.11 | 0.483 / 0.484 | 13.947 / 3.063 |
| Z-Image | 512² | 21.074 | 20.52 / 20.67 | 0.511 / 0.506 | 26.405 / 7.372 |
| Klein | 1920×1088 | 30.343 | 16.89 / 16.90 | 3.587 / 3.561 | 34.635 / 23.998 |
| Z-Image | 1920×1088 | 36.080 | 28.44 / 28.45 | 3.709 / 3.736 | 86.683 / 66.130 |

A new run needs to finish Z-Image before the public CLI comparison
(one cold and two warm jobs per cell). The existing two-model test
also requires resolving its 1536² workload, 1696² refusal request and
explicit dual-residency budget against the authorized limits.
