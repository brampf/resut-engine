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

## Allocator check and safety stop

Both pitcher fixtures are 1024×1024. The earlier Z-Image retry printed
through the teacher-forced text encoder, with VAE decode next, and
footprint rose from 26.53 to 44.25 GB over the final 3.79 s.
The guard stopped the test at pressure level 2 and a swap increase of
168.31 MiB (128 MiB limit). Treat suite timings as contended due to
indexing and concurrent compilation (one-minute load 2.62–8.29).

The daemon configures MLX before loading weights. Both frozen suites
omitted this step. MLX 0.32.2 initially limits its Metal cache to the
device-dependent allocation limit, allowing substantial buffer reuse.
Test-only commit `67c549d` calls `resut_model_mlx::service::configure`
in both suites with the default 75% of physical memory (48 GiB here)
and the product's 384 MiB cache. The CPU checks above passed again.
The Standard release, both model tests and the unchanged two-model
test built successfully. Its explicit 48 GiB equals this host's default.

**Blocked at preflight.** Across 241 samples over 20 minutes, pressure
was normal, thermal state nominal and swap unchanged at 926.50 MiB.
The original 758.19 MiB baseline gives an 886.19 MiB ceiling. There
was no intervening swap change to justify resetting the baseline.
No further GPU work ran. Total lock time including retries was 63.5 s
of 1,800 s. The effect of cache retention on footprint remains unverified.

## Whole-job comparison

P2's isolated decoder replay saved 4.17 GiB per model at 1920×1088.
No P3 CLI comparison ran, so the whole-job reduction, limiting stage,
footprints, timings and PNG equality are unknown. Admission is unchanged
and becomes more conservative where the peak falls. Recalibration is
separate follow-up work.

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

Pending under the same guard are Z-Image and FLUX frozen reruns,
the Klein then Z-Image CLI comparisons (one cold and two warm jobs
per cell) and `public_two_model_daemon_acceptance`. The latter's
1536² jobs, 1696² refusal request and explicit budget are authorized.
