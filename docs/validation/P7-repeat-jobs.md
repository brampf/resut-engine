# P7 repeat jobs as fast as the first

Claude accepted candidate `8a22322` on 2026-12-29 with no blocking
findings. P7 uses direct buffered reads per stage for Qwen Turbo, Qwen
base and FLUX 3. [ADR 0037](../adr/0037-staged-direct-weight-reads.md)

## Final GPU review

Claude reran formatting and the default workspace suite (156 passed).
The Turbo invariants smoke and the five-model switch passed. All
reviewed PNGs matched the mapped loader byte for byte, including the
2048×2048 Turbo image.

Four consecutive Turbo jobs at 1024×1024 took **35.7–37.1 s** on the
reference Mac. The earlier mapped loader took about **40 s** on the first
run, with a **52.6 s** median across later jobs with different prompts.
The slight upward drift in the mean duration after step 1 seen in phase 1
did not recur across these four jobs. Turbo took **174.1 s** at 2048×2048.
[Earlier T1 measurements](T1-qwen-turbo.md#later-jobs-in-the-same-daemon)

Times are in seconds. Later is the mean after step 1. MLX peaks are GiB.
Footprint is the post-job process reading and peak is the process-lifetime
reading from `vmmap`.

| Model and size | Job | Total | Text | Step 1 | Later | VAE | MLX peak | Footprint | Peak | PNG prefix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Turbo 640×640 | 01 | 14.3 | 1.51 | 2.51 | 1.164 | 1.97 | 14.1 | 501.2M | 14.3G | 770690c0 |
| Turbo 640×640 | 02 | 13.9 | 1.19 | 2.27 | 1.200 | 1.98 | 14.1 | 500.5M | 14.6G | 770690c0 |
| Turbo 640×640 | 03 | 14.0 | 1.18 | 2.28 | 1.221 | 1.99 | 14.1 | 542.0M | 14.6G | 770690c0 |
| FLUX 3 640×640 | 01 | 20.7 | 1.12 | 2.35 | 1.072 | 0.94 | 18.7 | 1.2G | 19.3G | 4fdb1e6a |
| FLUX 3 640×640 | 02 | 20.9 | 1.01 | 2.14 | 1.116 | 0.90 | 18.7 | 1.2G | 19.3G | 4fdb1e6a |
| Base 640×640 | 01 | 54.1 | 1.48 | 2.48 | 1.231 | 1.91 | 14.1 | 500.3M | 14.3G | d8f66ea3 |
| Base 640×640 | 02 | 54.4 | 1.16 | 2.27 | 1.256 | 1.91 | 14.1 | 489.2M | 14.6G | d8f66ea3 |
| Turbo 1024×1024 | 01 | 37.1 | 1.48 | 4.70 | 3.652 | 5.12 | 14.1 | 575.3M | 14.7G | bf4f12b3 |
| Turbo 1024×1024 | 02 | 37.1 | 1.18 | 4.74 | 3.710 | 5.13 | 14.1 | 561.3M | 14.7G | bf4f12b3 |
| Turbo 1024×1024 | 03 | 36.0 | 1.19 | 4.60 | 3.566 | 5.10 | 14.1 | 577.6M | 14.7G | bf4f12b3 |
| Turbo 1024×1024 | 04 | 35.7 | 1.18 | 4.58 | 3.536 | 5.09 | 14.1 | 577.7M | 14.7G | bf4f12b3 |
| Turbo 2048×2048 | 01 | 174.1 | 1.44 | 19.57 | 19.053 | 19.11 | 15.7 | 571.6M | 16.0G | d7f8b46e |

## Phase 1 reference measurements

Claude measured each loading variant on the reference Mac with one job on
the GPU at a time. One fresh daemon per series. Jobs within a series used the same request.
Rows without a suffix are Turbo at 640×640. Turbo at 1024×1024, base at
640×640 and FLUX 3 at 640×640 are labeled below. Time is in seconds.
Later is the mean after step 1. MLX peaks are GiB. Footprint is the
post-job process reading and peak is the process-lifetime reading from
`vmmap`.

| Series | Job | Total | Text | Step 1 | Later | VAE | MLX peak | Footprint | Peak | PNG prefix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| mapped | 01 | 18.4 | 3.49 | 4.30 | 1.190 | 2.13 | 14.1 | 553.0M | 2.5G | 770690c0 |
| mapped | 02 | 27.1 | 9.05 | 6.27 | 1.382 | 2.08 | 14.1 | 566.8M | 2.5G | 770690c0 |
| mapped | 03 | 26.1 | 9.02 | 5.77 | 1.307 | 2.13 | 14.1 | 629.2M | 2.6G | 770690c0 |
| keep | 01 | 19.3 | 3.41 | 5.03 | 1.210 | 2.17 | 29.5 | 591.3M | 2.7G | 770690c0 |
| keep | 02 | 15.1 | 0.31 | 1.69 | 1.566 | 2.11 | 29.5 | 586.4M | 2.7G | 770690c0 |
| keep | 03 | 13.5 | 0.24 | 1.53 | 1.372 | 2.08 | 29.5 | 548.1M | 2.7G | 770690c0 |
| buffered | 01 | 14.4 | 1.46 | 2.49 | 1.177 | 1.97 | 14.1 | 492.8M | 14.3G | 770690c0 |
| buffered | 02 | 14.5 | 1.18 | 2.30 | 1.282 | 1.99 | 14.1 | 492.5M | 14.6G | 770690c0 |
| buffered | 03 | 14.8 | 1.19 | 2.32 | 1.324 | 1.99 | 14.1 | 508.0M | 14.6G | 770690c0 |
| keep-buffered | 01 | 14.9 | 1.42 | 2.61 | 1.228 | 2.08 | 29.5 | 27.9G | 29.8G | 770690c0 |
| keep-buffered | 02 | 13.3 | 0.38 | 1.54 | 1.338 | 1.97 | 29.5 | 27.9G | 29.8G | 770690c0 |
| keep-buffered | 03 | 15.2 | 0.31 | 1.83 | 1.576 | 1.93 | 29.5 | 27.9G | 29.8G | 770690c0 |
| preread | 01 | 20.0 | 4.42 | 4.47 | 1.274 | 1.98 | 14.1 | 543.7M | 2.5G | 770690c0 |
| preread | 02 | 22.2 | 5.87 | 4.77 | 1.359 | 1.96 | 14.1 | 605.9M | 2.6G | 770690c0 |
| preread | 03 | 22.4 | 5.86 | 4.85 | 1.376 | 1.99 | 14.1 | 586.0M | 2.9G | 770690c0 |
| buffered-1024 | 01 | 36.3 | 1.44 | 4.64 | 3.549 | 5.15 | 14.1 | 559.3M | 14.5G | bf4f12b3 |
| buffered-1024 | 02 | 37.1 | 1.17 | 4.70 | 3.715 | 5.09 | 14.1 | 561.2M | 14.5G | bf4f12b3 |
| buffered-1024 | 03 | 39.0 | 1.17 | 4.94 | 3.946 | 5.17 | 14.1 | 561.5M | 14.5G | bf4f12b3 |
| f3-mapped | 01 | 23.2 | 2.22 | 3.95 | 1.057 | 0.99 | 18.7 | 1.2G | 19.3G | 4fdb1e6a |
| f3-mapped | 02 | 24.5 | 1.83 | 4.70 | 1.122 | 1.04 | 18.9 | 1.2G | 19.4G | 4fdb1e6a |
| f3-buffered | 01 | 21.1 | 1.11 | 2.34 | 1.102 | 0.94 | 18.7 | 1.2G | 19.2G | 4fdb1e6a |
| f3-buffered | 02 | 21.4 | 1.01 | 2.15 | 1.149 | 0.91 | 18.7 | 1.2G | 19.3G | 4fdb1e6a |
| base-buffered | 01 | 55.6 | 1.47 | 2.48 | 1.270 | 1.96 | 14.1 | 521.9M | 14.3G | d8f66ea3 |
| base-buffered | 02 | 56.0 | 1.16 | 2.30 | 1.296 | 1.93 | 14.1 | 530.8M | 14.6G | d8f66ea3 |
| buffered-clearcache | 01 | 14.8 | 1.69 | 2.87 | 1.161 | 1.97 | 14.1 | 156.2M | 14.3G | 770690c0 |
| buffered-clearcache | 02 | 14.0 | 1.19 | 2.26 | 1.212 | 1.99 | 14.1 | 475.2M | 14.3G | 770690c0 |
| buffered-clearcache | 03 | 14.1 | 1.19 | 2.26 | 1.226 | 2.02 | 14.1 | 444.3M | 14.3G | 770690c0 |

Claude reported byte-identical PNGs across jobs and variants for each
model and size. The earlier mapped base series took 61.2 and 77.6 s
at 640². T1's mapped Turbo 1024² runs took 39.9 and 40.3 s cold, and
18 later jobs had a 52.6 s median in a shared daemon with different
prompts. Those historical values give context for the 1024² results.
[Earlier T1 measurements](T1-qwen-turbo.md#later-jobs-in-the-same-daemon)

The large mapped repeat penalty was concentrated in text and step 1.
Retention and preread reduced those costs, and direct reads improved the
first job as well as repeats. The pattern supports page refaulting as the
main startup cost. Later steps still drifted with retained mappings and
direct reads, so remapping and refaulted file-page layout do not explain
that drift. The gradual 1024² drift is consistent with heat. There was no
controlled test of that cause. The last three rows came from a local
reviewer patch that cleared the allocator cache after the final successful
checkpoint. That single series offers weak evidence of a benefit. The
final design keeps the existing bounded cache and purge policy.

## Final CPU checks

Sandboxed CPU verification uses headless MLX, an empty Hub and offline
locked inputs. Direct-read tests check exact BF16 and FP32 bits and
failures on changed files, short reads and positional I/O errors. They
also check that a partially filled allocation cannot escape and that
cancellation or pressure stops loading before the next tensor.

Formatting, Ruby syntax and all-target Clippy with warnings denied passed.
Clippy and locked workspace tests ran with default features, no defaults,
no defaults plus each of `resut/telemetry`, `resut/profiling` and
`resut/diagnostics`, and all features. The suites passed 156 tests with
defaults, 154 with no defaults, 156 with explicit telemetry or profiling,
and 160 with diagnostics or all features. Each skipped 35 opt-ins.
Both exports matched all 22 checked-in schema documents and the
`v0.4.0` copies byte for byte.

## Reproducing the GPU comparisons

Use the authorized pinned snapshots already present in the Hub cache.
The repeat driver takes the model, geometry and job count and reports text,
step 1, later-step mean, total, MLX peak, physical footprint and the
exported PNG hash. It checks repeat PNGs and optionally compares the first
job to the full phase 1 hash. Inspect the 256² images before the 640²
comparisons. The jobs use the existing served precision for each model.
For any subsequent long reference pass, apply the
[separate primary and witness smoke sequence](verification-strategy.md#11-order-of-long-reference-and-model-runs).

```sh
unset RESUT_CPU_ONLY RESUT_MEMORY_BUDGET_BYTES RESUT_EXPECT_PNG_SHA256
export CARGO_TARGET_DIR=build/p7-metal-final CARGO_BUILD_JOBS=6 CMAKE_BUILD_PARALLEL_LEVEL=6
export CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0
. ./tools/native/env.sh
cargo build --locked --release --target aarch64-apple-darwin -p resut --bins
cp "$MLX_RS_METAL_PATH/mlx.metallib" "$CARGO_TARGET_DIR/aarch64-apple-darwin/release/"
export RESUT_CANDIDATE_CLI="$PWD/$CARGO_TARGET_DIR/aarch64-apple-darwin/release/resut"
export RESUT_GPU_TESTS=1
: "${RESUT_GPU_LOCK:?set to the shared GPU lock file}"

lockf -n -k "$RESUT_GPU_LOCK" ruby tools/staged-repeat turbo 256x256 2
lockf -n -k "$RESUT_GPU_LOCK" ruby tools/staged-repeat flux3 256x256 2
lockf -n -k "$RESUT_GPU_LOCK" ruby tools/staged-repeat base 256x256 2
```

After inspecting the smoke images, check the five-model switch,
cancellation and recovery, then repeat the measured workloads. The
switch check uses both of the unchanged resident models and all three
staged models.

```sh
lockf -n -k "$RESUT_GPU_LOCK" ruby tools/q4-switch turbo

lockf -n -k "$RESUT_GPU_LOCK" env RESUT_EXPECT_PNG_SHA256=770690c0545e385a3a7478183c1483cc1debc7c5468ec571390ce78ab3661234 \
  ruby tools/staged-repeat turbo 640x640 3
lockf -n -k "$RESUT_GPU_LOCK" env RESUT_EXPECT_PNG_SHA256=4fdb1e6a5c37d92b7ecab198077c5496766d22a3c534bd1044aacc52730eaa56 \
  ruby tools/staged-repeat flux3 640x640 2
lockf -n -k "$RESUT_GPU_LOCK" env RESUT_EXPECT_PNG_SHA256=d8f66ea33177088aea505021b9983a31d29aaf87c35f3d989a0bd8cc225161a0 \
  ruby tools/staged-repeat base 640x640 2
lockf -n -k "$RESUT_GPU_LOCK" env RESUT_EXPECT_PNG_SHA256=bf4f12b3ed49158db08a899e7d7a6aedff52c4ca17aeffceaf07015e7d3d273d \
  ruby tools/staged-repeat turbo 1024x1024 4
lockf -n -k "$RESUT_GPU_LOCK" ruby tools/q4-size 2048x2048 turbo
```
