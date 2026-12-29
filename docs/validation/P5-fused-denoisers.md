# P5 · Fused denoiser arithmetic

On the reference M5 Pro, fusion reduced mean job time by 4.5–13.1%
across the six changed model and size combinations. All seven primary BF16
comparisons produced byte-identical PNGs. FLUX 3 is the unchanged control.
[Arithmetic decision](../adr/0014-z-image-bf16-pipeline.md#p5--shared-bf16-pointwise-operations).

## Comparison

29 December 2026, 64 GiB, macOS 27.3.1, Xcode 27.3, Rust 1.99.1,
MLX 0.32.2 and mlx-rs 0.34.0. Clean Standard release builds of
`v0.4.0` (`1d6b8f7`) and `0df1605`, separate Cargo targets and identical
Metal library bytes. Private foreground daemon per case, verified local
Hub snapshots, default 48 GiB admission and 384 MiB cache. These requests
used the public pear prompt from the Klein fixture, seed 42, reference
profile and BF16 storage. The step counts were 4, 9, 40 and 16 for
Klein, Z-Image, Qwen and FLUX 3 respectively.

Values are baseline → fusion. Job is the daemon run interval in seconds.
Denoising sums all completed step intervals, including scheduler updates.
Times are arithmetic means. Memory is the maximum across the indicated
jobs in GiB. Physical is the daemon lifetime high-water mark at CLI
return, including any warm-up. Plan is the Engine estimate.

| Model | Size | Job | Denoising | MLX peak | Physical | Plan |
|---|---|---:|---:|---:|---:|---:|
| Klein | 512² | 2.947 → 2.697 | 2.292 → 2.034 | 14.821 → 14.821 | 9.259 → 9.250 | 16.242 |
| Z-Image | 512² | 7.042 → 6.628 | 6.290 → 5.853 | 20.560 → 20.560 | 21.328 → 21.319 | 22.986 |
| FLUX 3 | 1024² | 131.661 → 131.443 | 126.304 → 126.255 | 19.281 → 19.281 | 19.739 → 19.737 | 32.926 |
| Qwen | 1024² | 171.730 → 149.216 | 161.992 → 139.791 | 14.298 → 14.111 | 4.194 → 4.201 | 32.845 |
| Klein | 2560×1440 | 45.077 → 43.037 | 37.978 → 35.947 | 28.737 → 28.737 | 23.546 → 23.539 | 39.101 |
| Z-Image | 2560×1440 | 136.918 → 127.420 | 129.564 → 120.106 | 34.472 → 34.472 | 35.577 → 35.581 | 45.845 |
| Qwen | 2560×1440 | 724.491 → 676.524 | 704.178 → 655.993 | 16.025 → 15.366 | 10.491 → 10.492 | 39.134 |

Klein and Z-Image used a 256² prime before each measured group. At
512² each daemon ran two measured jobs. At QHD each ran one. FLUX 3
and Qwen ran cold. Each group below is one lock acquisition, in order.
Qwen QHD had one pair to reserve time for the frozen replays. In
particular, that comparison has no closing drift control.

| Model and size | Job seconds in order, alternating from baseline |
|---|---|
| Klein 512² | (3.024, 2.897) · (2.709, 2.685) · (2.889, 2.977) |
| Z-Image 512² | (6.966, 7.027) · (6.511, 6.745) · (6.986, 7.190) |
| FLUX 3 1024² | 131.727 · 131.443 · 131.595 |
| Qwen 1024² | 172.391 · 149.216 · 171.068 |
| Klein QHD | 45.084 · 42.904 · 45.061 · 43.169 · 45.086 |
| Z-Image QHD | 138.053 · 127.773 · 136.592 · 127.067 · 136.109 |
| Qwen QHD | 724.491 · 676.524 |

Each exported PNG matched the result digest and was compared byte for
byte to the first baseline at that geometry. Both Klein and Z-Image QHD
hashes also match [P4](P4-qhd.md). The QHD quality limitations still apply.

For each Qwen QHD build, after the timed job, we submitted the same
request again. After the first completed step we attached Instruments
for six seconds, then cancelled the replay. The GPU state intervals
totalled 6.29 s on baseline and 6.18 s on fusion. Medium accounted for
3.28 → 3.84 s, Maximum 2.63 → 2.20 s and Minimum 0.38 → 0.14 s.
Thermals were nominal. The cause of the state changes is unknown.

## Decision on overlap

The trial submitted one successor before waiting for its predecessor
in the 20 Klein single-stream layers, 30 Z-Image joint layers and
32 Qwen image blocks. It drained pending work on exit. For Qwen it
built the next unmasked attention graph during the current part and
waited before submitting it, keeping a single 512-row score workspace.
The allocator and admission settings stayed fixed. All PNGs matched.

| Model and size | Fusion before | Overlap | Fusion after | Change vs control mean | Peak physical GiB, control → trial |
|---|---:|---:|---:|---:|---:|
| Klein 512² | 2.647 | 2.634 | 2.645 | −0.46% | 9.262 → 9.259 |
| Z-Image 512² | 6.678 | 6.730 | 6.894 | −0.82% | 21.306 → 21.280 |
| Qwen 1024² | 155.276 | 145.636 | 147.830 | −3.90% | 4.200 → 4.208 |
| Klein QHD | 43.378 | 44.899 | 44.450 | +2.24% | 23.546 → 23.547 |
| Z-Image QHD | 129.508 | 126.327 | 127.600 | −1.73% | 35.581 → 35.581 |

The 512² cells average two jobs each. All other cells are single jobs.
Klein and Z-Image missed 2%. For Qwen the controls moved by 7.446 s,
more than the 5.917 s apparent gain against their mean. The trial beat
the closing control by only 1.48%. Its MLX peak rose from 14.111 to
14.243 GiB. The other peaks were unchanged at table precision.
We left overlap out, retained the existing waits and did not pursue
further changes to normalization or head layout. Qwen QHD was measured
with fusion alone against the release.

## Precision and frozen checks

The same exact tests ran on CPU and Metal. They replayed the old
formulas against the new ones, comparing BF16 bits including signed
zeros and checking NaN positions. Inputs covered all 65,536 BF16
encodings, dense and split gate views, transposed heads, broadcast
phases and FP32 sums at BF16 ties in both rounding directions.

The packed projections also feed BF16 activations to these operations.
These additional 512² checks used private copies of the existing
conversions with no Hub source. Cold jobs ran baseline, candidate,
baseline for each row. The same byte check passed in all four cases.

| Model | Storage | Job s | Denoising s | MLX peak GiB | Physical GiB | Plan GiB |
|---|---|---:|---:|---:|---:|---:|
| Klein | U4 | 12.333 → 11.776 | 2.360 → 2.026 | 9.893 → 9.893 | 3.993 → 3.914 | 12.006 |
| Klein | U8 | 13.323 → 12.689 | 2.501 → 2.185 | 11.607 → 11.607 | 5.659 → 5.657 | 13.720 |
| Z-Image | U4 | 22.806 → 21.735 | 6.471 → 5.764 | 12.342 → 12.342 | 12.197 → 12.200 | 15.455 |
| Z-Image | U8 | 24.360 → 23.392 | 6.828 → 6.203 | 15.202 → 15.202 | 15.073 → 15.051 | 18.315 |

Both builds passed the original BF16 suites, smallest fixtures first.

- Klein and Z-Image ran `g3a_reference_acceptance` for pear, boat
  and pitcher. All six PPM pairs were byte-identical. All 255 and
  315 metric lines respectively matched at printed precision. The
  same three borderline readings remain. These direct tests use the
  allocator budget without daemon admission. Klein prints no MLX
  peak. Z-Image reported 23.334 GiB on both builds.
- Qwen ran `q1_reference` separately for pear, boat, pitcher and
  repairs, including two free runs per build. All four PNG pairs
  were byte-identical across builds and repeats. All 520 printed
  distances matched. Of 260 trajectory checks, 259 met their ceilings
  and pitcher step-zero cosine reproduced the [approved exception](Q4-qwen-image-qualification.md)
  at 7.50093744664726e-5 on both builds. The 260 teacher distances
  remain diagnostic. The largest MLX peak was 14.458 → 14.270 GiB
  (repairs), below the 32.948 GiB plan. Native 2048² was excluded.
- Early visual checks showed the green pear and plate in the CLI
  and reference images and the red boat and reflection in the Qwen
  replay. Reference noise and public CLI seeds need not give the same
  composition. The byte gate compares like inputs across Engine builds.

## Cancellation and recovery

After one completed denoising step we sent a CLI cancellation and timed
through receipt of the terminal JSONL result. Each build reported
`cancelling`, then `cancelled` without outputs, with CLI exit 6.
The next 256² pear in the same daemon matched the original baseline
PNG. Times are single observations, including the cancellation CLI.

| Model | Cancelled size | Latency ms | Recovery job s | Recovery MLX GiB | Lifetime physical GiB |
|---|---|---:|---:|---:|---:|
| Klein | 512² | 542 → 471 | 1.370 → 1.259 | 13.571 → 13.571 | 8.602 → 8.575 |
| Z-Image | 512² | 678 → 606 | 2.425 → 2.476 | 19.311 → 19.311 | 20.586 → 20.612 |
| Qwen | 1024² | 197 → 209 | 14.860 → 15.337 | 14.110 → 14.109 | 1.904 → 1.904 |

## Execution and limits

The unsandboxed reference run used offline builds outside the lock and
`lockf -k "$RESUT_GPU_LOCK"` per case. The 70 acquisitions measured
6,983.75 s inside the runner. Charging an additional 0.25 s per case
gives 7,001.25 s of 7,200 s. Pressure stayed at level 1,
thermal state nominal, and swap ranged from the idle 2.00 MiB to
5.25 MiB. The longest interval between in-case samples was 0.114 s.
Every reported job peak fit its plan. Standard returns MLX peaks at
completion. Cancelled results carry no stage or allocator measurements.

The private evidence includes the exact commands, build identities,
requests, PNGs, CLI wall times, stage and individual step times,
host samples, Instruments exports, replay output and discarded trial
patch. Results cover these prompts, sizes and hardware only. No
changes to admission, allocator limits, schedules, decoder, precision,
fixtures, tolerances or FLUX 3 products.

## Development checks

With the pinned offline inputs and a separate CPU-only target, formatting
and all six locked Clippy runs with warnings denied passed. These covered
all workspace targets with and without defaults and the Minimal, Standard,
Observable and Research selections. Serialized workspace tests passed
148 with defaults and 146 without, excluding the precision test's child
process. Each run ignored 36 opt-in tests. Both schema exports matched
the checked-in directories byte for byte. The new exact CPU test also
passed in the Metal-enabled release test binary.
