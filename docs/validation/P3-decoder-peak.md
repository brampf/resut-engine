# P3 · Shared VAE decoder peak

19 December 2026 · M5 Pro, 64 GiB, macOS 27.3, Xcode 27.3, Rust 1.99.1,
MLX 0.32.2 and mlx-rs 0.34.0. [ADR 0014](../adr/0014-z-image-bf16-pipeline.md#shared-decoder-memory-p3-and-p4).

## Whole-job results for the six waits

The six waits in `3ddf077` lowered the MLX peak by **4.171 GiB** at
1920×1088 and **0.514 GiB** at 512² for both models, cold and warm.
All 12 PNGs matched the retained P2 R0 files byte for byte. Admission
is unchanged and now more conservative. Recalibration is separate work.

P2 R0 (`f35aa62`) → P3 Standard (`67c549d`). Each fresh daemon ran the
same BF16 pear request (seed 42, four Klein or nine Z-Image steps).
Warm medians cover three R0 and two P3 runs. Memory is GiB. MLX peak
includes cold load. Footprints are daemon physical memory at CLI return
and its cumulative lifetime maximum. Decode and blocking CLI wall are
seconds. The admission plan was identical across builds.

| Model | Size | State | MLX peak | Plan | Footprint at return | Lifetime peak | Decode | CLI wall |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Klein | 512² | Cold | 15.334 → 14.821 | 16.93 | 7.745 → 7.799 | 9.105 → 9.144 | 0.483 → 0.477 | 13.947 → 14.256 |
| Klein | 512² | Warm | 15.334 → 14.821 | 16.93 | 7.746 → 7.800 | 9.107 → 9.158 | 0.484 → 0.466 | 3.063 → 3.042 |
| Z-Image | 512² | Cold | 21.074 → 20.560 | 23.68 | 19.290 → 19.351 | 20.524 → 20.688 | 0.511 → 0.449 | 26.405 → 26.543 |
| Z-Image | 512² | Warm | 21.074 → 20.560 | 23.68 | 19.291 → 19.352 | 20.674 → 20.688 | 0.506 → 0.425 | 7.372 → 7.003 |
| Klein | 1920×1088 | Cold | 30.343 → 26.172 | 33.95 | 7.535 → 7.523 | 16.888 → 17.745 | 3.587 → 3.588 | 34.635 → 33.425 |
| Klein | 1920×1088 | Warm | 30.343 → 26.172 | 33.95 | 7.550 → 7.534 | 16.901 → 17.768 | 3.561 → 3.603 | 23.998 → 23.005 |
| Z-Image | 1920×1088 | Cold | 36.080 → 31.909 | 40.69 | 19.086 → 19.086 | 28.436 → 29.344 | 3.709 → 3.548 | 86.683 → 87.371 |
| Z-Image | 1920×1088 | Warm | 36.080 → 31.909 | 40.69 | 19.100 → 19.097 | 28.450 → 29.358 | 3.736 → 3.542 | 66.130 → 65.795 |

Spotlight indexing overlapped the cold P3 1920×1088 Z-Image job.
Treat its timing as contended. These small samples establish no speed
claim. At 1920×1088 the warm lifetime footprint **rose** by 0.87 GiB
for Klein and 0.91 GiB for Z-Image even as MLX active peaks fell.

The whole-job reduction exactly matched P2's isolated replay. Subtracting
the retained 12,533,760-byte comparison output from each post-SiLU replay
peak gives the measured job peaks of 28,101,460,242 and 34,261,807,506
bytes. P2's allocations point to the first full-resolution stage 3
residual's normalization and SiLU buffers, before convolution. This is
an inference from the replay and unchanged earlier stages. Standard
reports only the whole-job high-water mark.

## Verification and allocator follow-up

- With the [native environment](engine-development.md#development-checks),
  `cargo fmt --check`, `cargo clippy --locked --workspace -- -D warnings`,
  focused tests for the three model crates (12 passed) and
  `cargo test --locked --workspace` (72 passed, 21 opt-in ignored) passed.
- The Z-Image test's store path failed with `UnsafePath` on both `f35aa62`
  and `3ddf077`. Test-only fix `4a4cd03` resolves the root as FLUX does.
  Both pitcher fixtures are 1024×1024. The earlier Z-Image run stopped
  before the teacher-forced VAE comparison at pressure level 2 and
  +168.31 MiB swap, with footprint reaching 44.25 GB.
- Both suites had omitted daemon allocator setup. MLX's initial Metal
  cache limit follows its device-dependent allocation limit. Test-only
  `67c549d` applies the daemon's 48 GiB default budget and 384 MiB cache.
  Z-Image lifetime footprint reached 25.70 GB through the pitcher
  teacher-forced decode and 25.77 GB for the full suite. This supports
  cache retention as the cause. The two allocator settings changed together.
- Both `g3a_reference_acceptance` suites passed with unchanged fixtures
  and schema 8 tolerances. All 255 FLUX and 315 Z-Image metric lines
  matched the retained G6b round 4 log at printed precision, including
  three borderline results. All six PPM files matched byte for byte.
- Unchanged `public_two_model_daemon_acceptance` passed, including the
  1536² jobs, 1696² refusal and crash recovery. Its explicit 48 GiB equals
  the default solo budget on this host. All reported job peaks fit their
  estimates. Indexing and compilation overlapped this test, so its timing
  is contended. The guard tracked the serving process through generation.
  The brief recovery process ended between samples.

All GPU cohorts ran serially under `lockf -k "$RESUT_GPU_LOCK"` after
quiet checks. The original 758.19 MiB swap baseline predated the stop.
The reviewing session corrected the baseline rule because old swap
remained allocated. We retook it once after two idle minutes at normal
pressure with no change. All seven cohorts started and stayed at
926.50 MiB, with normal pressure and nominal thermals. The growth limit
remained 128 MiB. One-minute load ranged from 1.04 to 3.06. The largest
within-cohort sampling gap was 0.308 s. Lock time was at most 712.0 of
1,800 s including the earlier 63.5 s.

## Physical footprint experiment

**No variant qualified.** None beat A by 1 GiB on either model. We left
the branch code unchanged and skipped the conditional CPU, CLI and frozen
reruns. Size forecasts based on MLX active peaks do not predict physical use.

Each 1920×1088 replay used a fresh process, daemon allocator defaults,
VAE weights and a BF16 latent captured with the R0 pear settings. All
raw outputs matched A byte for byte. Values are **Klein / Z-Image**,
medians of three quiet runs each. Memory is GiB. Rise is relative to
the pre-decode footprint. Cache peaks include transient overshoot.

| Schedule | MLX peak | Cache peak | Physical peak | Rise | Decode (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| A · f35aa62 | 17.310 / 17.307 | 1.992 / 2.296 | 9.556 / 9.551 | 9.449 / 9.447 | 3.451 / 3.491 |
| B · Six SiLU waits | 13.139 / 13.136 | 1.992 / 2.296 | 10.406 / 10.437 | 10.299 / 10.333 | 3.889 / 3.629 |
| C · B + clear after each wait | 13.139 / 13.136 | 1.992 / 2.296 | 10.406 / 10.457 | 10.299 / 10.353 | 3.831 / 3.600 |
| D · A + clear after each stage 3 block | 17.310 / 17.307 | 1.992 / 2.296 | 9.556 / 9.551 | 9.449 / 9.447 | 3.669 / 3.481 |
| E · B + three earlier waits | 8.945 / 8.942 | 1.992 / 2.296 | 9.556 / 9.551 | 9.449 / 9.447 | 3.857 / 3.624 |

MLX recycled a 1.992 GiB cast buffer into the 384 MiB cache because
the limit is checked before insertion. B delayed the next allocation
and trim from 41 / 42 ms to 225 / 214 ms. By C’s first clear, footprint
had already exceeded A. This supports cache retention during the first
stage 3 residual as a contributor. The trace cannot isolate driver delays.

E targeted that overlap by evaluating the first block’s existing gain
cast, variance and first convolution separately. It returned to A’s
physical peak. At stage 3 entry about 7.56 GiB was still charged against
1.19 GiB active and 0.75 GiB cached. The first 1.99 GiB cast then set
the peak. Conversely, at A’s 17.31 GiB active peak, physical use was
only 5.34 / 5.23 GiB.

This experiment used 232.5 of 600 lock seconds including input capture
and repeats for seven contended trials. We verified a separate daemon
was asleep before starting. Allocator events and independent samples
(typically 2.6 ms apart) agreed on all 37 lifetime peaks. One-minute
load was 1.67–2.72. Pressure stayed at 1, thermals nominal and swap
below the fixed 926.50 MiB idle baseline.
