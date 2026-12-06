# ADR 0014 — Z-Image-Turbo BF16 pipeline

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
Qwen phase arithmetic and VAE group reductions use FP32. Z-Image forms
the rotary angles from FP64 tables, rounds the angles to FP32 before
forming the complex phases, and rotates
pairs in FP32 before rounding to the head dtype. The time MLP uses FP32
sinusoidal features rounded to BF16 at its input. Biased denoiser maps
accumulate the bias with the product before the output cast. The pear
R1 phase and timestep digests distinguish these precision boundaries.
The scheduler sample, signed velocity, schedule and Euler arithmetic
stay FP32. Decoder
normalization rounds the input and quotient to BF16, using the FP32
divisor `0.3611`. The addend `0.1159` is rounded to BF16 before the
addition, whose result is BF16. The captured final FP32 solver sample
reproduces the recorded decoder input exactly in each fixture case.
Normalized RGB is FP32.

Z-Image acceptance compares the Engine trajectory with the BF16 capture.
The matched-noise FP32 file is the witness. The Z-Image and FLUX tests
share the same metrics and can run serially from one selection, using
the FLUX comparison already established in G5b. Z-Image denoiser step 8
is measured with its per-case diagnostic bars. It has a zero Euler
multiplier. Teacher-forced proposals use 1.25 times the largest measured
deviation per stage and metric across the three cases.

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

The reviewed candidate matches every recorded BF16 decoder input and
the R1 embedded-input and phase fingerprints. R1 first-refiner outputs
still differ. Whole-stage FP32 replay and sampled host attention
comparisons did not demonstrate another operation-order change.
The revised run missed 40 frozen pear metrics and six boat metrics,
so G6b is stopped for the user's decision with updated teacher-forced
proposals.
