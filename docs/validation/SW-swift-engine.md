# The Swift Engine: results

From 30 December 2026 to 1 January 2027 the Engine was rewritten in Swift and compared with the
Rust version 0.5.1, model by model. This page keeps the results and what went wrong.
The working notes with every intermediate measurement are in the archive:
[all milestones](https://github.com/brampf/resut-engine/blob/80d4d4f26e75ce8aa910667b29e450e4df78ea5e/docs/validation/SW-swift-engine.md) · [FLUX 3](https://github.com/brampf/resut-engine/blob/80d4d4f26e75ce8aa910667b29e450e4df78ea5e/docs/validation/SW6-flux3.md) · [the switch](https://github.com/brampf/resut-engine/blob/80d4d4f26e75ce8aa910667b29e450e4df78ea5e/docs/validation/SW7-switch.md).
Commands for comparing with Rust work only in the
[`swift-migration-evidence` tree](https://github.com/brampf/resut-engine/tree/swift-migration-evidence).

[How the Engine calculates and the accuracy rule](../adr/0038-compute-and-accuracy.md)

## The gates

The plan was written first: start with the smallest model, and continue only if Swift is at least as fast,
as small and as accurate as Rust.

| Step | Result | Date |
|---|---|---|
| Spikes | MPSGraph chosen for large products and attention, own kernels for the rest | 2026-12-30 |
| FLUX.2 klein | Passed. 14 to 19% faster when warm, closer to the witness in every required measure | 2026-12-30 |
| Z-Image Turbo | Passed. 6 to 15% faster, 93 of 93 accuracy checks | 2026-12-30 |
| Qwen Turbo | Passed after one failed attempt. 8 to 28% faster | 2026-12-31 |
| FLUX 3 | Passed after a correction for the GPU's fast products | 2026-12-31 |
| Qwen, 40 steps | Passed after the prompt stage was moved to FP32 | 2026-12-31 |
| Switch | Rust removed, all four build variants tested | 2027-01-01 |

## SW7 · final comparison with Rust 0.5.1 (2026-12-31)

One reference Mac (M5 Pro, 64 GB), no other GPU work. Both engines ran as
installed daemons behind their own CLI. Blocks alternated, each with a
fresh daemon. Wall seconds are medians of the CLI call, pear case, BF16.
"First" is the first job of a daemon. The first block also read uncached files.

| Model | Size | Rust first | Swift first | Rust warm | Swift warm | Warm change | Jobs per engine first / warm |
|---|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 Klein | 512² | 5.33 | 3.91 | 2.75 | 2.40 | −13% | 3 / 6 |
| FLUX.2 Klein | 1024² | 13.10 | 10.16 | 10.29 | 9.02 | −12% | 3 / 6 |
| Z-Image-Turbo | 512² | 10.23 | 7.92 | 6.56 | 5.40 | −18% | 3 / 6 |
| Z-Image-Turbo | 1024² | 29.67 | 25.60 | 26.68 | 23.43 | −12% | 3 / 6 |
| Qwen-Image-2.1-Turbo | 512² | 10.48 | 12.68 | 9.62 | 7.03 | −27% | 3 / 6 |
| Qwen-Image-2.1-Turbo | 1024² | 42.11 | 38.14 | 35.98 | 30.06 | −16% | 2 / 4 |
| Qwen-Image-2.1-Turbo | 2560×1440 | 154.06 | 145.31 | – | – | – | 2 / 0 |
| FLUX 3 Image Klein | 512² | 14.85 | 14.58 | 14.19 | 12.73 | −10% | 3 / 6 |
| FLUX 3 Image Klein | 1024² | 57.88 | 53.25 | 56.16 | 51.55 | −8% | 3 / 6 |
| FLUX 3 Image Klein | 2560×1440 | 662.08 | 483.66 | – | – | – | 2 / 0 |
| Qwen-Image-2.1 | 512² | 37.14 | 33.14 | 31.62 | 27.69 | −12% | 2 / 2 |
| Qwen-Image-2.1 | 1024² | 148.79 | 143.03 | 152.45 | 137.40 | −10% | 2 / 2 |
| Qwen-Image-2.1 | 2560×1440 | 659.07 | 632.98 | – | – | – | 2 / 0 |

The Qwen rows at 512² and Turbo at 1024² use `3e7822b`, which always
stages the two Qwen components. All other rows use `c758db9`. The later
change affects only Qwen. Base Qwen at 1024² was repeated in Swift on the
final build `63db46f`: 135.1 and 135.8 s warm, same image hash. Both
2560×1440 Qwen rows predate staging and were not repeated against Rust;
Turbo took 145.7 s first and 133.8–134.2 s warm on `3e7822b`. Above 1920×1088, FLUX 3 uses split products in
Swift and exact products in Rust, so that row compares different arithmetic.
Each engine repeated one image hash per case.

Swift loses only on the first Turbo job at 512². A likely cause is that it
maps private clones, and macOS does not share cached pages between a file
and its clone. Reading one uncached 10 GB shard took 0.71 s, again
0.37 s, and its new clone 0.71 s. The stage times fit, but the cause was not
isolated further.

**System memory.** Process footprint omits wired file pages and is not
comparable between the engines. These figures sum anonymous, wired and
compressed pages of the whole system, sampled every 0.15 s, as the
increase over the idle daemon. Decimal GB.

| Model | Size | Rust peak | Swift peak | Rust after | Swift after |
|---|---|---:|---:|---:|---:|
| FLUX.2 Klein | 1024² | 19.2 | 20.1 | 14.7 | 3.1 |
| Z-Image-Turbo | 1024² | 24.3 | 22.7 | 19.6 | 14.5 |
| Qwen-Image-2.1-Turbo | 1024² | 15.2 | 17.9 | 0.2 | 0.4 |
| FLUX 3 Image Klein | 1024² | 21.2 | 14.0 | 0.3 | 0.4 |
| Qwen-Image-2.1 | 512² | 15.3 | 19.8 | 0.6 | 1.0 |
| Qwen-Image-2.1 | 1024² | – | 19.9 | – | 1.9 |

One run per cell, so small differences are not significant. Two jobs (three for Swift Qwen). Repeated Turbo runs of the staged path
ranged from 17.9 to 20.8 GB. Turbo at 2560×1440 peaked at 22.6 GB in Swift; Rust was not
sampled there. Memory pressure stayed normal in every run. Swift needs
more than Rust at the peak for Klein (0.9 GB) and both Qwen models (3 to 6 GB
across all staged runs).

**Faults found and fixed during this comparison.**

- `78d23dd`: private file mappings made Metal copy every weight page into
  anonymous memory. The first Turbo job after Z-Image was refused under
  memory pressure. Mappings of the unlinked clones are now shared and read-only.
- `c758db9`: an unloaded model stayed allocated until the next job ended.
- `3e7822b`: both Qwen components were wired together at each job start,
  a 35 GB peak. They are now always staged.

- `63db46f`: [review 13](#independent-reviews) corrections.

**Checks on `63db46f`.** 154 tests with GPU and loopback, 13 FLUX tests, both
Qwen conditioning checks, resume tests, and CLI and service comparison with
Rust 0.5.1 passed. The CPU suite passed in all four build variants on `3e7822b`.
Studio's engine journey and its five-model shared-cache test passed with the
installed build. One daemon switching through five models reproduced all seven
images of the evidence build `0b092c7`: every model at 512², FLUX 3 also at 1024² and
2560×1440. The numerical evidence therefore stands on `0b092c7`; it was
not repeated on the final commit.

**Benchmark.** A descriptive Klein run on `3e7822b` at 512² (mug prompt, seed 42, two rounds, ten
warm samples per engine) gave 2.78 s for Rust and 2.40 s for Swift,
−13.6%, ratio interval 0.832–0.884. All 64 recorded statuses were ok. The local
suite copy allowed another, idle Engine daemon to stay open. The tracked suite refuses
one. This is therefore not a qualified run.

**Images.** Reviewed pairs show no damage. Composition can differ: background objects
(Z-Image 512², Klein mug at 512²) and the stem (Turbo 1024²). FLUX 3 pairs look identical.

## What did not work

- **Convolution in Metal Performance Primitives** gave wrong results, with errors up to 7.4. It is not used.
- **Qwen Turbo, first version,** took 181 s at 2560 × 1440 and 28 GiB. Compiled graphs kept memory, and
  the Mac began to swap. They are now released after each stage.
- **Rounding the time of a step to 16 bits** was enough to push Qwen Turbo off course. Keeping it in
  32 bits removed all 14 misses of the pear case.
- **The prompt stage of Qwen in FP32** helped the 40-step model and hurt Turbo: its boat case ended at 1.13 times
  Rust's error and 1.37 times its cosine distance. The two models now differ here.
- **FLUX 3 with fast products** was up to 1.5 times as far from the witness as Rust. The products come out too small by
  about 0.03%. Measuring that and correcting it brought the worst case to 0.71 on the same test.
- **FLUX 3 above 1920 × 1088 with exact products** took 947 s, slower than Rust. Better attention and split products brought it to 484 s.
- **A file mapping mode** made Metal copy every weight into memory. A job was refused until this was fixed.

## Independent reviews

A separate session with read access reviewed the work 13 times. Review 9 rejected both Qwen models, because a resumed
test could accept incomplete evidence. Review 13 found that a job could be accepted after a fatal error and
then never run. Both were fixed, each with a regression test.

## Decision · GO for the SW1 denoiser

The coordinating session measured these mean wall times in ms on M5 Pro.
Each cell lists MLX / MPSGraph / own kernels (two SIMD groups). These
arithmetic cases passed the synthetic FP32 checks.

| Tokens | Attention | Up | Down |
|---:|---:|---:|---:|
| 1536 | 2.77 / 2.44 / 3.85 | 10.4 / 10.2 / 10.1 | 5.9 / 4.8 / 4.9 |
| 4608 | 12.2 / 10.9 / 27.8 | 31.1 / 30.6 / 29.9 | 15.3 / 14.1 / 13.8 |
| 14912 | 130.8 / 120.7 / 355 | 100.3 / 100.1 / 97.0 | 46.3 / 44.8 / 46.2 |
| Text 512 | 1.68 / 1.31 / 2.02 | — | — |

Online attention was accurate. GPU ms for online / graph were 3.86 / 1.53
at 1536, 32.6 / 10.73 at 4608 with four groups (36.8 / 10.73 with two),
and 1.09 / 0.53 for text. Serial slab with two groups took 2.72 / 1.55 at
1536. Runtime MPP compilation worked with the component installed.

**Unresolved convolution failure.** Even after explicit padding and clipped
stores, MPP selftest maximum absolute error remained 7.361. Exclude it.
MLX also missed the 128×128×512 FP32 convolution check (0.43 maximum
absolute error). Graph measured 0.028. Use MPSGraph convolution and SDPA.
Keep linears in the reusable graph for the first correctness pass.

Warm page cache, 7.75 GB transformer: mmap first use 0.48 s and 54 MB
footprint, parallel pread 0.33 s and 7.81 GB. Both repeated in 63 ms.
Choose mmap for transformer (16-byte alignment) and text (256 and 8).
Align the active VAE tensors separately (2-byte minimum). See
[ADR 0038](../adr/0038-compute-and-accuracy.md).
