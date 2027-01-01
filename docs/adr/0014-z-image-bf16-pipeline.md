# ADR 0014 — Z-Image-Turbo BF16 pipeline

> **Written for the Rust Engine.** Where it names Rust crates, Cargo or MLX, read it as history. [ADR 0038](0038-native-swift-engine.md) describes the Swift Engine.

## Context

G6b implements the pinned Z-Image-Turbo profile against the G3a BF16
handoff and the sanitized R1 contracts. The model store already
publishes the six verified inference shards under conversion revision 2.

## Decision

`resut-z-image` owns the tokenizer template, spatial and patch layouts,
refiners, joint transformer, scheduler, and decoder input and image
boundaries. `resut-flux` retains its existing interfaces and profile.
Both use `resut-model-mlx`, an internal model-layer crate that owns
the common tensor operations, coefficient loading, Qwen3 blocks and
VAE decoder blocks. The shared block APIs receive the tap indices or
optional input projection from the calling profile. None of these
crates is a public CLI or IPC contract.

Require a caller-verified store and explicit realized FP32 noise.
The pipeline evaluates the fixed guidance-zero path serially for one
image. It uses BF16 weights and activations at component boundaries.
Qwen phase arithmetic and VAE group reductions use FP32. Z-Image
forms the rotary angles from FP64 tables, evaluates sine and cosine
in FP64, then rounds the phases to FP32. Pair rotation uses FP32
before restoring the head dtype. The R1 phase fingerprints match
an alternative with FP32 angles before phase construction, but the
isolated G3a experiment with that alternative widened the boat
deviation and increased the miss count. The pipeline uses the
original angle path.

Time features are constructed in FP32 before casting to the
activation dtype. Single-row biased denoiser maps widen the operands
for FP32 accumulation and cast back once after bias. Batched maps
use MLX addmm. The R1 timestep vector provided a lead on rounding.
The G3a bisect measured separate timestep, modulation and batched
affine changes. The two affine groups are retained together with
the original rotary path because the combined G3a run preserves
all pear and pitcher gates and reduces the boat excesses. See the
[variant table](../validation/RESULTS.md#g6b-bisect-and-final-verification).
The scheduler sample, signed velocity, schedule and Euler arithmetic
stay FP32. Decoder normalization rounds the input and quotient to BF16, using the FP32
divisor `0.3611`. The addend `0.1159` is rounded to BF16 before the
addition, whose result is BF16. The captured final FP32 solver sample
reproduces the recorded decoder input exactly in each fixture case.
Normalized RGB is FP32.

Z-Image acceptance compares the Engine trajectory with the BF16 capture.
The matched-noise FP32 file is the witness. The Z-Image and FLUX tests
share the same metrics and can run serially from one selection, using
the FLUX comparison already established in G5b. Z-Image denoiser step 8
is measured with its per-case diagnostic bars. It has a zero Euler
multiplier. The frozen teacher-forced gates use the approved proposals
from 1.25 times the largest measured deviation per stage and metric
across the three cases. This includes the fixed-input denoiser step 8.
The scheduler limits are exactly zero.

## Consequences

The internal pipeline handles the recorded input contract. Generation
through the public daemon and CLI, seeded noise generation, guidance
and admission are outside this milestone. The user owns changes to
frozen tolerances and decides the teacher-forced bounds.

The first denoiser call is also replayed with the captured frame and
time and the trajectory's caption. This isolates differences due to
conditioning from differences in the replay path. The opt-in FP32
diagnostic invokes the same denoiser using original FP32 transformer
shards and the witness inputs. Numerical gates continue to use the
BF16 capture. [Review measurements](../validation/RESULTS.md#g6b-review-follow-up).

The selected candidate matches every recorded BF16 decoder input.
The R1 fingerprints remain secondary diagnostics. The FP32
fused-versus-explicit attention replay sets a measured scale for
the kernel-order effects and leaves a larger witness residual on
boat and pitcher as an open research question.

On 2026-12-06 the user approved “Widen both, freeze all.” Schema 5
raises boat’s first denoiser maximum absolute bound from
`0.269504189491272` to `0.3418` and the first scheduler bound from
`0.012250244617462158` to `0.01554`. The two bounds round up from
1.25 times their measured values. The user also froze the round-3
teacher-forced limits. [Decision and verification](../validation/RESULTS.md#g6b-schema-5-decision-and-acceptance).

## Shared decoder memory (P3 and P4)

Evaluate each full-resolution residual SiLU before its convolution. In
the first such block, evaluate the first gain cast before widening the
input, the variance before normalization and the first convolution before
the second normalization. This separates the largest temporary buffers
without changing arithmetic, precision, cache limits or the output head.
The six SiLU waits alone increased physical memory. The three additional
waits restored the original physical peak in the
[variant E replay](../validation/P3-decoder-peak.md#physical-footprint-experiment).

## P5 · Shared BF16 pointwise operations

Klein, Z-Image and Qwen-Image use the same compiled SwiGLU and pair
rotation. Widen the gate to FP32 for SiLU, round to BF16, then multiply
by the value. Split adjacent pairs as views, widen each component, do
the products and sum or difference in FP32, and round each component
before interleaving. Moving a cast across these layout operations does
not move a rounding point across arithmetic.

Keep one shapeless closure per operation per calling thread. The pinned
Rust binding allocates a fresh compile ID on construction and erases its
cache entry on drop. Pass every tensor as an argument so the closure
captures no weights or request state. The BF16 language MLP and packed
models share these operations on BF16 activations. FP32 SwiGLU and
standalone SiLU retain their original paths, including FLUX 3 and the
decoder.

Keep the synchronous block and attention waits. In the [P5 comparison](../validation/P5-fused-denoisers.md)
one successor in flight did not give a reliable 2% job improvement.
The admission and worker checkpoint contracts are unchanged.
