# SW6 · FLUX 3 Image Klein · block decision pending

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
authenticating a complete cache. Generation is disabled. The nominal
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
for every isolated stage and trajectory stage. No GPU results yet.

## Memory and reuse

Keep authenticated isolated mappings across jobs. Bind only the active
component under pressure. The language and denoiser active ranges occupy
7.24 and 9.76 GB respectively. The decoder uses its own 198 MB of FP32
weights and statistics. Never widen a whole component. Reuse the Qwen
arena and transient heaps across drained stages. Budget decoder bands
from the actual FP32 channel widths and halos. The 1024² spike should
fit in roughly 16 GiB including mapped transformer shards and two sets
of intermediates. This is a planning estimate. Target single-digit GiB
owned at 1024² for the integrated path, to be measured against Rust's
19.4 GiB.

Reuse Qwen causal attention and RMS with width 2560, the padded key mask
and eight taps through block 31. Reuse Klein's adjacent-pair rotary,
the FLUX.2 decoder topology with native FP32 coefficients and arithmetic,
and the existing service and verification harness. New work after the
block decision is roughly 500–800 production lines for the two time
embedders, stream-specific modulation, early and joint graphs, output
head, integration and stage capture. Evidence tooling is additional.
