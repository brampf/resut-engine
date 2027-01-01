# SW6 · FLUX 3 Image Klein · service candidate

Historical commands using drafts or paired comparisons refer to the
[`swift-migration-evidence` tree](https://github.com/brampf/resut-engine/tree/swift-migration-evidence).

## Contract and exact replay

[Spec](../specs/flux3-image-klein.md) and [N1](N1-flux3-reference.md)
use the pin `3b767ff9b5261d71645e2ec49d87d298d955238d`. Only that
revision is supported. Acquisition is local only. The user must review
and accept the gated publisher terms themselves. The CLI reports the
Kommunity license, notice, restrictions and policy in the manifest and
acquisition instructions. No automatic acceptance or transfer.

| Field group | Rust 0.5.1 and Swift |
| --- | --- |
| Identity | black-forest-labs/flux-3-image-klein, conversion revision 3, 26 files, 20,321,000,992 original bytes |
| Discovery | text_to_image, reference, BF16, flux3_flow_map, no optimizations, 16 steps only, omit guidance |
| Shape | each side 256…2560 in multiples of 16, area ≤4,194,304 |
| Prompt | Count the entire rendering, reject above 8,192, round slots up to 80 capped at 8,192 |
| Stored precision | BF16 language and transformer, FP32 scheduler, VAE and pixels |
| Admission | 17,192,461,452 active bytes from cache or 17,192,561,420 converted, plus 13 GiB, 3,584 bytes/pixel, 512 KiB/padded slot and 384 MiB reserve |

SW6k exposes authenticated snapshots and private conversions to the CLI
and service. As in [P6](P6-flux3-accelerated.md), the effective settings
enable `accelerated_fp32_products` through 2,088,960 pixels. Swift uses
device-calibrated corrected projections and attention. A failed numerical
calibration clears the flag and selects strict products. Larger jobs use split linear
products with strict fused FP32 attention (SW6n). The hardware path
is `apple_metal_mpsgraph` in Swift and `apple_metal_mlx` in Rust.

Swift keeps isolated mappings and releases component bindings between
stages. Admission charges the full weight set and separates the 384 MiB
reserve from activation bytes. The worker checks cancellation between
text groups and after each of 16 Euler updates. The eight precision measurements retain Rust's stored-weight fields.
Rust 0.5.1 marks all three learned stages accelerated for small images.
Swift reports FP32 arithmetic for text and VAE in every mode. Only the
denoiser can report acceleration, split products or FP32 fallback.

The old CLI comparison masked the availability difference. SW6k compares
the full verified summary and manifest. Use `RESUT_SNAPSHOT` pointing at the pinned directory
with `swift/compare-cli.sh`. The no-GPU daemon comparison checks every
capability field on empty stores. It requires a host with local sockets.

`resut-dev verify --snapshot DIR --reference N1_ROOT --case CASE --stage exact`
passed 68 byte comparisons each for pear, boat, pitcher and repairs.
These include both captures, the two position grids, token IDs, masks,
language positions, initial noise, schedule, sampled source/destination
pairs and decoder input reconstructed from the corresponding final sample.
FP32 Box-Muller draws round once to BF16 before packing. Product time
uses the FP32 pair. Rounded times stay in the exact reference replay.
No frozen tolerance changed.

## Block experiment

Set `RESUT_REFERENCE` to the N1 parent and `RESUT_GPU_LOCK` to the shared lock.
The original spike used pitcher. Repairs is a second
1024² case. The Metal 4 compiler accepted FP32 × BF16 → FP32 with both
values of the MPP relaxed-precision flag. That flag permits reduced
precision and gives no speed guarantee.

| Variant | Attention projections and SDPA | Feed-forward projections |
| --- | --- | --- |
| strict | strict MPP, FP32 SDPA | strict MPP |
| relaxed | relaxed MPP, FP32 SDPA | relaxed MPP |
| w | BF16 graph | BF16 graph |
| attention32 | FP32 graph | BF16 graph |
| ff32 | BF16 graph | FP32 graph |
| fp32 | FP32 graph | FP32 graph |

All variants share FP32 residuals, modulation, Q/K normalization,
rotary arithmetic and SiLU. Graph FP32 products widen individual BF16
matrices. N1 captures step 00 at the denoiser boundary. Derive image and
caption states and modulation once from the FP32 capture. Compare image
early block 0, then advance five strict blocks per stream to supply joint
block 0. No later joint blocks, output head or solver run. The Rust
teacher tool exposes no FLUX 3 block control.

Each row reports median GPU milliseconds over three warm runs, errors
against strict MPP with FP32 graph SDPA on identical inputs, process
memory, total sampled Metal allocation and the candidate allocation
delta with the witness still live. The strict run is a repeatability
control. The block comparison cannot detect common SDPA error or replace
full FP32 qualification. Swift must still match or beat Rust on mean
absolute error, RMSE and cosine distance to the independent FP32 witness
for every isolated stage and trajectory stage. The first block measurements follow below.

## SW6b · developer pipeline, pending GPU checks

The host measured these 1024² pitcher blocks at `2221213`. Each pair
lists early image block 0 followed by joint block 0. Errors are relative
to strict MPP on the same captured or derived inputs.

| Products | GPU ms | Mean absolute | RMSE | Cosine distance |
| --- | --- | --- | --- | --- |
| strict | 228 / 231 | 0 / 0 | 0 / 0 | 0 / 0 |
| w | 60 / 63 | .003974 / .003295 | .008501 / .137796 | 3.35e-7 / 8.99e-9 |
| relaxed | 113 / 116 | .000886 / .000979 | .006858 / .021893 | 7.75e-9 / 5.65e-10 |
| attention32 | 126 / 134 | .001142 / .001129 | .001799 / .025209 | 1.72e-8 / 7.94e-10 |
| ff32 | 153 / 159 | .003786 / .002875 | .008311 / .134790 | 3.18e-7 / 7.81e-9 |
| fp32 | 222 / 232 | 6.08e-7 / 6.82e-7 | 1.28e-6 / 1.94e-5 | 3.22e-14 / 0 |

Keeping attention wide helped more than widening only the MLP on these
two blocks. No trajectory conclusion follows. The initial developer default was
`relaxed`. Above 2,088,960 pixels all selections use strict
products and FP32 attention. The service was disabled in SW6b.

The spike and developer path now share one layer implementation.
`wideout` rounds the input to BF16 and writes an FP32 product.
`split` stacks BF16(x) and BF16(x − BF16(x)) as rows, multiplies by
the same BF16 matrix, then sums the FP32 results. Both default to
FP32 graph attention. The retired sweep used `projection+sdpa+ff`. SDPA accepted `bf16`, `fp32` or `mpp`. The latter
rounds normalized rotated Q/K at the score product, uses FP32 scores
and softmax, then multiplies BF16 probabilities and V into FP32.
Each band covers up to 512 queries and all keys. Part timings use
separate submissions and include boundary overhead. The isolated
SDPA and output projection errors use strict upstream values.

The language graph processes 32 blocks with padded positions, a causal
key mask and eight FP32 taps. The denoiser advances both early streams
and 28 joint blocks, then projects image rows only. Each of 16 submissions
uses the unrounded FP32 source and destination and an FP32 Euler update.
The decoder uses the FLUX topology with native FP32 weights. Group
statistics span the whole image. Each convolution crops its source halo
after filtering, including after nearest-neighbor expansion.

### Explicit allocation plan

MiB, 80 padded text rows, one request. These are tensor sizes calculated
from code. They exclude graph temporaries, allocator rounding and CPU
copies. The named arena slots are shared across all three block shapes.
They die after the last submission drains, before decoding. The decoder's
three reusable planes survive across levels only. Do not sum stages.

| Owned buffers | 512² | 1024² | 2560×1440 |
| --- | ---: | ---: | ---: |
| Language pair, taps, IDs, phases and mask | 7.88 | 7.88 | 7.88 |
| Denoiser arena, common | 219.94 | 831.94 | 2884.69 |
| State, caption, base, times, gates, phases, latent pair, noise and velocity | 23.37 | 68.37 | 219.31 |
| Native Q/K/V layout | 38.81 | 146.81 | 509.06 |
| Optional split input packing | 51.75 | 195.75 | 678.75 |
| Decoder A, B and scratch | 512 | 2048 | 7200 |
| Spatial QKV and context | 32 | 128 | 450 |
| RGB result | 3 | 12 | 42.19 |
| Retained decoder and statistics weights | 189.29 | 189.29 | 189.29 |

For U = 12,288 × (image tokens + text slots) bytes, the arena holds
17 U across modulated state, Q/K/V, context, two branch outputs,
6 U expansion, 3 U hidden and updated state. Native attention adds 3 U
for rotated Q/K and transposed V. Scores stay in threadgroup memory.
The graph reference uses temporaries outside this table. Decoder planes cost 2,048 bytes per pixel. The
decoder also has two 32-channel latent views (up to 14.1 MiB together
at QHD), the incoming packed sample and 128 KiB reduction scratch.
Convolution bands target 64 MiB of valid output before halos. The
7.24 GB and 9.76 GB active language and transformer weights are mapped
in turn. Retained isolated mappings are evictable after unbinding.
The checked buffered fallback must instead own source bytes for the
active component. No component-wide FP32 expansion is retained.

### Evidence

Run `sh drafts/swift/teacher/build.sh`, set `RESUT_REFERENCE` to the N1
parent, then `sh swift/flux3.sh PART CASE [rust|mlx32|swift]`. Omit the
last argument to run all producers. Use `exact`, `text`, `decoder`,
`denoiser` or `trajectory`.

Run `sh swift/flux3.sh smoke` for 256² or replace `smoke` with `512`,
`1024` or `2560` and optionally append a job count. The last size is
2560×1440. Timings and images are in `build/sw6/flux3-image-klein`.
Generation resumes a matching batch. For fresh timings remove the marker
`SIZE-JOBS.ok` for automatic small jobs or `2560-JOBS-auto.ok` for automatic
QHD. Automatic generation expects `corrected` up to 2,088,960 pixels and
`split` above. Set `RESUT_FLUX_PRODUCTS=strict` or `RESUT_FLUX_PRODUCTS=split`
for comparisons. Forced generation uses `SIZE-JOBS-strict.ok` or
`SIZE-JOBS-split.ok`. Forced denoiser and trajectory reports use the same
suffix before `.jsonl`. Automatic captured-case reports have no suffix.

Generation reports `products` and verification reports `variant`. Both
record operand gain and the fallback indicator from the typed calibration
outcome, even without telemetry. A failed correction reports `strict_fallback`
and cannot qualify as corrected. Strict and split skip calibration.

As in Rust N1, isolated replays use FP32 captures, including the recorded
time pair. For text, denoiser and scheduler compare Swift and Rust as
served against both strict Swift and exact MLX. Report N1 distances too.
For the all-FP32 decoder and free trajectory compare both engines against
N1 directly. No Qwen decoder allowance applies. The exact MLX run is
reported independently. All three deciding metrics must pass at every
selected stage. The script binds success to the actual report, controls,
PNG where applicable, script, binaries, assets catalog, fixture,
capture files, manifests and frozen limits.

### SW6c · step tuning

At `5a60a49` the host reported a 69.1 s warm 1024² image with relaxed
products (4.17 s/step), 76.9 s with split and 57.4 s with Rust. Swift
peak footprint was 5.3 GB against 21.4 GB. The relaxed pear isolated
denoiser worst ratio was 0.8101, and its trajectory passed all 13
comparisons (worst 0.84). Wideout and W failed isolated comparisons.
Split reached 0.003–0.005. Relaxed was the control for the next sweep.

The exact cutoff remains 2,088,960 pixels. The retired QHD test repeated
captured image rows with QHD rotary positions. It measured block error
only. Block RMSE used 128 sampled rows. The isolated SDPA relative RMSE
used every row. TFLOP/s counts useful model work, including each split
product once. Do not add independent part timings to the full block.

### SW6d · measured limits and next experiments

The SW6c host replay measured 6.55 ms for embedding, 11.50 for early
text, 566.85 for early image, 3,334.08 for the joint stack and 1.20
for head and Euler. The total is 3.920 s. Normal submission took 3.963 s
(112 underlying buffers), suppressing explicit intermediate commits
4.074 s (104), concurrent dispatch 4.166 s (104). MPSGraph still commits
internally. The stacks account for nearly all the time. The prior 4.17 s
and the 3.92 s breakdown are different runs. There is no evidence for a
fixed 0.37 s outside the blocks. A joint state copy measured 0.37 ms.

At 4,176 rows, the best observed 64² relaxed rates in the usable group
rows were 16.06, 15.85, 16.08 and 13.98 TFLOP/s for QKV, output, up
and down. The first three use four SIMD groups, the last two groups.
Taking these separate winners together is optimistic. For R rows the
linear cost in ms is 2 R × 3072² / 10⁹ times
(3/16.06 + 1/15.85 + 6/16.08 + 3/13.98). Attention work is
4 R² × 3072 / 10⁹ GFLOP. With 28 joint and five 4,096-row image
blocks the following are throughput floors for these implementations.

| Products | Joint ms | Image ms | 33 blocks s |
| --- | ---: | ---: | ---: |
| Relaxed linear, graph SDPA at 4.92 effective TFLOP/s | 109.58 | 106.66 | 3.60 |
| Relaxed linear, three BF16 terms per attention product at 24 TFLOP/s | 92.81 | 90.53 | 3.05 |

The graph rate includes its SDPA layout work. The split estimate assumes
large-matrix throughput even at head width 128 and omits packing, softmax
and score traffic. Both omit the remaining block work and early text.
The supported planning range with graph attention is 3.8–4.0 s.
No measured passing combination supports 3.0 s. Split attention with
relaxed linear maps also misses that target even under optimistic rates.
Reducing only the expansion to wideout could save at most about 10 ms
per joint block at 24 TFLOP/s, or about 7 ms for contraction alone.
Whether either saves enough while retaining accuracy is open.

On the five pear replays, relaxed scored 0.81 worst. Relaxed banded
and online SDPA scored 1.58 and 1.56, wideout attention maps 2.95.
Both three-term attention variants were slower than graph SDPA (54–64 ms). The old FF diagnostic requested
two packed planes when only one existed. Its range error came from the
timing view, before any check of the activation values.

### SW6e · same-input attention and projection tuning

Host control with 4,176 rows, in ms, using the public Rust API on random
inputs and Swift's captured block timings. The Rust block excludes
rotary, normalization and residuals. The operations are timed separately.

| Path | Block | QKV | Output | Up | Down | SDPA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rust accelerated | 87.1 | 14.8 | 4.5 | 25.0 | 16.4 | 21.0 |
| Rust exact | 221.9 | 39.3 | 13.3 | 78.2 | 40.9 | 46.2 |
| Swift relaxed + graph | 117 | 15.9 | 5.3 | 31.3 | 16.8 | 43.8 |

Rust accelerated SDPA and up reached 10.2 and 18.9 TFLOP/s with relative
RMSE 0.00159 and 0.00077 against exact. BF16 SDPA took 10.4 ms.
Swift's 512-row bands spent 1.26–1.34 ms on scores, 1.78–2.1 on softmax
and 0.7–1.3 on values. The new kernel holds the score tile on chip.
The temporary FP32 weight expansion was slower and has been removed.

The retired tuning groups compared strict post-rotary Q/K, V and
modulated X at joint blocks 0 and 27. The final isolated screen allowed
1.05 times Rust’s relative RMSE at both blocks. Only the five-step
comparisons against both witnesses decide the isolated gate.

### SW6e host results and SW6f bias experiment

At 4,176 rows, f32x128x4 took 15.7 ms in the kernel and 22.3 ms including
the surrounding graphs. The block fell from 117–119 to 95 ms. On identical
inputs the relative SDPA RMSE at blocks 0 and 27 was 0.00119977 and
0.000782 for Swift versus 0.00119746 and 0.000769 for Rust. The earlier
zero-slack screen picked the slower f128x32x4. Its five step ratios were
1.06, 1.28, 1.48, 1.36 and 1.16 versus 0.58–0.81 with graph SDPA.
Blocking the up projection at 256 gave 30.5 ms versus 32 ms dynamic and
38 ms with widened weights. Projections now use two SIMD groups.

The host's Rust control found negative slopes near −0.00034 for Q and up
at both blocks, −0.000176 and −0.000374 for down, and −0.000907 and
−0.000969 for the feed-forward chain. These are observations only.
For error E relative to exact output Y, `tune bias` reports ‖E‖/‖Y‖,
slope ⟨E,Y⟩/‖Y‖² and ‖E−slope·Y‖/‖Y‖. Isolated products take strict
inputs. The attention chain begins after rotary and includes output
projection. The raw score and value probes use separate matmuls over
all rows with strict softmax inputs for the value probe.

The candidate measures one operand gain 1/(1+slope) on a seeded signed
64×512 by 512×64 FP32 × BF16 product at denoiser setup. No captured
values, picture or witness enter calibration. If a multiplier truncates
to ten fraction bits, loss of half a unit on average divided by a
significand around 1.5 predicts about 0.00033 shrinkage per FP32 operand.
BF16 weights already fit. Projections apply the gain on store, scores
before softmax and values before normalization each receive its square.
Independent positive, score and value probes must improve relative error
and more than halve the absolute slope. Otherwise the candidate uses
strict products and reports `strict_fallback`. The area cutoff still applies.

The synthetic matrix covers signed, positive, BF16-rounded and dominant
exact inputs at K = 128, 3072 and 9216, comparing dynamic and 256-wide
inner loops where divisible. A dominant exactly representable term may
reduce the measured shrinkage. `down_truncated10` tests this hypothesis
by discarding 13 fraction bits of the strict activation before a strict
down projection. Agreement with the relaxed down slope would support
an input-dependent explanation.

### SW6f host results and selected arithmetic

The device measured a gain of 1.0003238 without fallback. Signed slopes
were −3.11 to −3.22 and positive slopes −3.26 to −3.29 in units of 1e-4.
Short-mantissa inputs had negligible error. Dominant representable terms
reduced the slopes to −1.3 to −1.6 in the same units, consistent with the
block 0 down result. Inner blocking at 256 gave identical errors.

| Relative RMSE × 1e6 | Block 0 raw → corrected | Block 27 raw → corrected |
| --- | ---: | ---: |
| Q | 351 → 100 | 360 → 114 |
| Up | 372 → 156 | 377 → 156 |
| Out | 378 → 142 | 361 → 81 |
| Down | 210 → 187 | 418 → 195 |
| SDPA | 1200 → 424 | 782 → 261 |
| Feed-forward chain | 912 → 221 | 1021 → 288 |
| Attention chain | 1441 → 373 | 1070 → 128 |

Worst Swift/Rust distance ratios for isolated pear evaluations, across
mean absolute error, RMSE and cosine distance against both witnesses:

| Products | 00 | 04 | 08 | 12 | 15 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Relaxed with graph SDPA | .58 | .66 | .81 | .77 | .59 |
| Fused, raw | 1.37 | 1.43 | 1.48 | 1.38 | 1.12 |
| Fused, attention correction | .65 | .75 | .89 | .93 | .88 |
| Fused, all products corrected | .42 | .42 | .52 | .64 | .71 |

At 4,176 rows the fused block took 98–100 ms versus 124–126 ms with
graph SDPA. The separate native preparation and attention trial took
17.6 and 16.7 ms versus 23.3 ms with graph preparation and layout.
The selected pipeline combines both changes for image, text and joint
blocks through 2,088,960 pixels. One SIMD group normalizes and rotates
each head. The 32×128 attention tile uses four SIMD groups and writes
interleaved output directly. The 80-row text case pads to one key tile
and masks the extra keys. SW6g used strict products and graph
attention above the cutoff.

`sh swift/flux3.sh tune bias` replays the strict pitcher prefix and checks
both blocks on identical inputs. It also requires at least a threefold
reduction in relative RMSE on a held-out synthetic positive product of
inner dimension 3072. No evaluation data enters the gain.

## SW6i — strict attention at large sizes

Host results before the strict attention change, worst Swift/Rust distance
ratios to FP32 for corrected products. Pitcher and repairs passed all four
parts. Pear and boat values come from the earlier runs.

| Case | Text | Decoder | Isolated denoiser | Trajectory |
| --- | ---: | ---: | ---: | ---: |
| Pear | — | — | 0.720 | 0.509 |
| Boat | — | — | 0.718 | 0.687 |
| Pitcher | 0.002 | 0 | 0.747 (15) | 0.382 |
| Repairs | 0.003 | 0 | 0.724 (15) | 0.725 (denoiser 08) |

One clean 2560×1440 image with strict graph attention and gain 1 took
946.6 s versus Rust's 670 s (+41%). Denoising took 936.8 s wall
(58.5 s/step), 933.4 s GPU. Decode took 7.2 s. Peak footprint was
11.09 GB and sampled Metal allocation 17.5 GB.

Scaling Rust's 4,176-row block to 14,480 rows gives 609 ms for the
175.7 ms non-attention portion and 555 ms for 46.2 ms of quadratic
SDPA. At 33 block equivalents that predicts 38.4 s/step before overhead.
Using Swift's 228–231 ms starting block and the same SDPA assumption
predicts 39–40 s/step. The roughly 19 s gap could come from graph SDPA
or its layout and banding costs. Whole-image timing cannot isolate it.

In SW6i, above 2,088,960 pixels the default used strict FP32 products throughout
the native 32×128 four-SIMD-group attention kernel, with gain 1. Independent
query bands of up to 4,096 rows at QHD keep key traversal unchanged across
submissions. The then experimental split mode sums two linear products in FP32
of BF16 high and residual inputs with BF16 weights. It retains strict
attention. The graph path remains the independent Swift witness and timing
baseline. Neither candidate has QHD accuracy evidence yet.

`sh swift/flux3.sh tune large` repeats pitcher image states on a 160×90
grid with the original caption for joint block 0. It checks repeatability
and reports three-run warm medians. SDPA includes normalization, rotary
and layout. Linear timing includes packing. These separate runs need not
sum to full block time. Use `RESUT_FLUX_PRODUCTS=strict` or `split` for
separate denoiser and trajectory reports on the captured cases.


## SW6k · host measurements and service checks

Joint block 0, 14,480 rows, warm medians of three runs in milliseconds.
Errors are relative to the strict graph output on the same derived inputs.

| Linear products and attention | Linear | SDPA | Total | Relative RMSE |
|---|---:|---:|---:|---:|
| Strict + graph | 557 | 1199 | 1797 | 0 |
| Strict + fused | 557 | 482 | 1054 | 3.0e-8 |
| Split + fused | 345 | 480 | 821 | 9.8e-8 |

Split slope was 1.3e-8. Graph attention accounted for the unexplained
large-block cost. Replacing it saved 717 ms in attention while strict
linear time held steady. These are block measurements, not end-to-end
timings. The host also passed `fluxShortAttention` and `fluxSplitProduct`.

The CPU service test covers discovery, prompt rejection, fallback settings,
history, residency and cancellation. The opt-in `fluxServiceImage` test uses
the pinned snapshot read-only and a temporary data root. It requests one
256² image and checks the event sequence, settings and PNG artifact.

### SW6l · review follow-up, still a candidate

The calibration tests the actual FP32 gain and FP32 square. A gain that
rounds to one fails. A separate seeded 160-row, 24-head probe requires
lower relative RMSE through the deployed fused kernel than without
correction, against strict attention on the same inputs. Developer runs
report `flux_calibration_ms`. The service caches the outcome, persists
fallback before inference and records `flux_operand_gain` and
`flux_strict_fallback` alongside the existing profile. In SW6l large automatic
jobs used strict arithmetic without a fallback indication.

Resume checks require the requested path, complete finite witness records
and matching decisions. Automatic QHD generation uses the `-auto` suffix,
distinct from forced `-strict`. Repeat jobs must agree on gain, execution
path, noise, pixels and PNG. The default qualification rejects fallback.

The service checks cancellation and pressure between text layers, early
streams, groups of four joint blocks and decoder residuals and resolutions.
One group may queue behind another. Compare warm wall and GPU stage times
for three equal jobs on the same host, excluding job one and checking
identical pixels. The service smoke also compares decoded RGB with the
independent N1 pear image. This is separate from the numerical gates.

The derived QHD block measurement does not establish full-run accuracy.
Current-build trajectories, strict large-image evidence and host timing
remain outstanding. No tolerance changed.

### SW6m · host follow-up

On SW6l the resume suites, four kernel tests and `qwenProductionConditioning`
passed. Bounded submission added no measurable overhead in these runs.
Warm FLUX 3 took 11.4 and 11.65 s at 512², and 55.2 and 54.9 s at 1024²
(previously 55.96 s). Turbo took 7.1 s at 512². Calibration took 361 ms
in the first process after building, then 27 and 28 ms. Pipeline
compilation is a possible explanation for the first cost, still unconfirmed.

The preceding build produced these 2560×1440 results. The earlier strict
graph run took 946.6 s.

| Products and attention | Total s | Denoiser s | Peak GB | Worst Swift/Rust ratio across four captured cases |
|---|---:|---:|---:|---:|
| Strict + fused | 575.1 | 565.5 | 11.08 | .005 |
| Split + fused | 485.9 | 475.6 | 11.08 | .006 |

Both modes passed every stage on the four captured cases. At QHD,
strict fused versus split gave 88.2 dB PSNR with 0.0097% of channel
values differing. Strict graph versus strict fused gave 86.3 dB with
0.0154% differing. Both maximum differences were one level out of 255.
These image comparisons have no independent QHD witness. Strict was
the large-image default for that build.

### SW6n · large-image decision, 2026-12-31

The decision owner selected split linear products above 2,088,960 pixels
after the four captured cases and two QHD image comparisons. The service
and developer defaults agree. Q, K, V and feed-forward projections use
BF16 high and residual inputs, BF16 weights and an FP32 sum. Fused attention
stays strict FP32 with unit gain. At and below the cutoff the corrected
path and strict calibration fallback are unchanged.

For two cyclists at 2560×1440, seed 42, split took 490.7 s and strict
568.5 s. Rust exact was recorded at 670–691 s. This is the scene where
Rust accelerated products lost the left chainring.

| Comparison | PSNR (dB) | Maximum channel difference / 255 | Channels differing |
|---|---:|---:|---:|
| Swift split vs Swift strict | 80.0 | 1 | 0.064% |
| Swift strict vs Rust exact | 73.4 | 1 | 0.30% |
| Swift split vs Rust exact | 73.1 | 1 | 0.32% |
| Rust accelerated vs Swift | 29.6 | 213 | unreported |

Large jobs report `split_bf16_products: true` in effective optimizations
and the denoiser profile metric `split_bf16_products`. The stage's input,
accumulation and output are FP32. The flag identifies the approximate
linear arithmetic. The Rust acceleration flag is absent. Model manifests
describe the same stored files. No schema or request option changed.
Automatic QHD reports use `-auto` and require `products` equal to `split`.
The developer override `RESUT_FLUX_PRODUCTS=strict` uses `-strict`.
The comparisons do not supply a QHD FP32 witness. Qualification remains open.
