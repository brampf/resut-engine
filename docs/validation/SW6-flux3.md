# SW6 · FLUX 3 Image Klein · arithmetic decision pending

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

Swift withholds installed precisions and reports absent even after
authenticating a complete cache. Service generation is disabled. The nominal
FP32 profile has no measured Swift acceleration policy yet. Rust uses
MLX accelerated FP32 products through 2,088,960 pixels and exact products
above it ([P6](P6-flux3-accelerated.md)). The Swift reserve includes
the Rust allocator allowance in workspace until measurement.

CPU comparison with Rust 0.5.1 passed the local-only refusal, download
plan, inventory and complete rehashed manifest with the availability
difference above. Use `RESUT_SNAPSHOT` pointing at the pinned directory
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
Run `sh drafts/swift/flux3/run.sh VARIANT pitcher`. Repairs is a second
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
two blocks. No trajectory conclusion follows. The developer default is
provisionally `relaxed`. Above 2,088,960 pixels all selections use strict
products and FP32 attention. The service remains disabled.

The spike and developer path now share one layer implementation.
`wideout` rounds the input to BF16 and writes an FP32 product.
`split` stacks BF16(x) and BF16(x − BF16(x)) as rows, multiplies by
the same BF16 matrix, then sums the FP32 results. Both default to
FP32 graph attention. Use `projection+sdpa+ff`, for example
`split+mpp+wideout`. SDPA accepts `bf16`, `fp32` or `mpp`. The latter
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
| Denoiser arena, all variants | 219.94 | 831.94 | 2884.69 |
| State, caption, base, times, gates, phases, latent pair, noise and velocity | 23.37 | 68.37 | 219.31 |
| Extra for wideout | 25.88 | 97.88 | — |
| Extra for split | 232.88 | 880.88 | — |
| Extra for MPP SDPA | 109.97 | 415.97 | — |
| Decoder A, B and scratch | 512 | 2048 | 7200 |
| Spatial QKV and context | 32 | 128 | 450 |
| RGB result | 3 | 12 | 42.19 |
| Retained decoder and statistics weights | 189.29 | 189.29 | 189.29 |

For U = 12,288 × (image tokens + text slots) bytes, the arena holds
17 U across modulated state, Q/K/V, context, two branch outputs,
6 U expansion, 3 U hidden and updated state. Full wideout adds 2 U,
split adds 18 U. MPP attention adds 2.5 U plus 144 bytes per query-key
pair in one band. Decoder planes cost 2,048 bytes per pixel. The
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
`denoiser` or `trajectory`. Set `RESUT_FLUX_PRODUCTS` for the developer
variant. `sweep pear 'wideout split'` runs the five captured evaluations
per choice. Timings and measurements are under `build/sw6`.
The two controls share a manifest and are reused across choices.

As in Rust N1, isolated replays use FP32 captures, including the recorded
time pair. For text, denoiser and scheduler compare Swift and Rust as
served against both strict Swift and exact MLX. Report N1 distances too.
For the all-FP32 decoder and free trajectory compare both engines against
N1 directly. No Qwen decoder allowance applies. The exact MLX run is
reported independently. All three deciding metrics must pass at every
selected stage. The script binds success to the actual report, controls,
PNG where applicable, script, variant, binaries, assets catalog, fixture,
capture files, manifests and frozen limits.
