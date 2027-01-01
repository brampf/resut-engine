# R2 — Z-Image FP32 witness gap and decoder-shift spec

## Finding

MLX's default Metal execution permits TF32 matrix kernels for FP32
tensors on the reference M5 Pro. Disabling TF32 in a fresh diagnostic
process resolves the bulk of the G6b witness gap with the same Engine
revision, original FP32 transformer shards, frame, caption, timestep
and rotary construction. The first large discrepancy appears in the
image and caption projections, before attention. This is an effective
precision difference even though the arrays on both sides are FP32.

| Case | Default RMSE | TF32 disabled RMSE | RMSE decrease | Default cosine distance | TF32 disabled cosine distance |
| --- | ---: | ---: | ---: | ---: | ---: |
| pear | 2.0361e-3 | 9.5130e-6 | 214× | 5.2851e-7 | 1.4061e-11 |
| boat | 2.3505e-3 | 3.3555e-6 | 700× | 8.9531e-7 | 2.0343e-12 |
| pitcher | 5.5340e-3 | 1.9124e-5 | 289× | 4.8422e-6 | 5.8966e-11 |

Use an isolated `MLX_ENABLE_TF32=0` process for the FP32 witness
diagnostic and record the setting alongside tensor dtypes. On the
three fixed inputs, this measured a first-output RMSE of at most
`1.92e-5` and maximum absolute error of at most `3.16e-4`. These are
observations for the pinned diagnostic, with the current Engine
rotary construction, on one host. The reference outputs were
byte-identical across the tested replays. Changes to the production kernel
policy or frozen tolerances require a separate decision and
verification. [G6b attention control](RESULTS.md#fp32-attention-kernel-order-control).

## Fixed-input localization

Only the first denoiser evaluation was replayed. Each case used its
own G3a FP32 frame, caption conditioning and FP32 model time, with
guidance zero. On PyTorch MPS, the traced and untraced calls each
reproduced the stored output byte-for-byte in all three cases. This
fixes the input side of the comparison and isolates the denoiser
from the text encoder, Euler trajectory and decoder. The default MLX
replay reproduced the G6b fused-witness RMSE and maximum absolute
error for every case.

Relative L₂ below is the error norm divided by the reference norm
over the complete tensor. Values are default MLX / TF32 disabled.
The image and caption entries are the aligned projections at the
refiner input. Block indices are zero-based.

| Boundary | pear | boat | pitcher |
| --- | ---: | ---: | ---: |
| Image projection | 4.09e-4 / 0 | 4.08e-4 / 0 | 4.06e-4 / 0 |
| Caption projection | 3.34e-4 / 1.61e-7 | 3.37e-4 / 1.86e-7 | 3.44e-4 / 1.56e-7 |
| Joint block 0 input | 1.82e-4 / 2.90e-7 | 1.83e-4 / 3.97e-7 | 2.42e-4 / 3.02e-7 |
| Joint block 20 output | 1.36e-4 / 3.92e-7 | 1.52e-4 / 4.45e-7 | 6.02e-4 / 2.11e-6 |
| Joint block 29 output | 8.16e-4 / 2.98e-6 | 1.14e-3 / 2.23e-6 | 6.00e-3 / 1.96e-5 |

Fixing each first refiner and first joint block to the reference
state, mask eligibility, phase and, where used, timestep embedding
also isolates computation inside the block. The image-refiner
attention input differs by less than `8e-8` relative L₂ in all
three default MLX replays. The subsequent output of the attention
branch before residual normalization differs by `1.48e-3` to
`1.57e-3`. With TF32 disabled the corresponding range falls to
`2.32e-7` to `4.51e-7`. The branch measurement includes its
projections. Both the upstream projection and fixed-input branch
comparisons show the precision effect independently.

Substituting reference phases alone with default MLX changes the
first-output RMSE to `4.180e-3`, `1.868e-3` and `6.822e-3` for
pear, boat and pitcher, respectively. Substituting both reference
phases and the final timestep embedding leaves RMSE between
`2.176e-3` and `6.895e-3` with TF32 enabled. With TF32 disabled,
the same substitution leaves RMSE between `3.410e-6` and
`2.075e-5`. The target phase construction is a separate verified
contract. The substitutions do not identify it as the cause of the
large residual.

The G6b attention control varies the fused versus explicit attention
calculation while holding the rest of the denoiser fixed. Its
`9.89×` boat and `4.06×` pitcher cosine ratios do not cover matrix
precision differences at other boundaries. A separate PyTorch MPS
control omitting the all-true mask gives byte-identical outputs in
all cases. Explicit FP32 attention in query tiles of 128, with full
key and value spans, also matches pear and boat byte-for-byte and
differs by `9.05e-6` RMSE on pitcher. This gives another measured
scale for arithmetic order. It does not bound every cross-backend
source of remaining error. Re-running the independent G6b test
binary with TF32 disabled reproduced the fused results in the
first table. On that run the fused-versus-explicit RMSE was
`2.56e-6` for boat and `8.30e-6` for pitcher, compared with
fused-versus-witness RMSE of `3.36e-6` and `1.91e-5`.

## Reference dtype observations

The BF16 and FP32 phase tables match byte-for-byte at the three
stream boundaries, including the three R1 pear fingerprints.
Coordinates are as specified for the aligned single-item streams.
The BF16 operator trace observes FP64 frequency and angle formation
on the CPU, an FP32 angle cast before phase construction, and
complex64 phase storage. The multiplication of Q and K pairs uses
complex64 on MPS before conversion to the head dtype. All aligned
keys, including the caption placeholders, are eligible.

The trace observes FP32 time features on MPS, followed by BF16
inputs and outputs at both timestep affine maps and the intervening
SiLU. BF16 modulation outputs, gate values and scale offsets remain
BF16 at their operation boundaries. The same timestep and
modulation results are observed in all three first-call captures.
Replaying the time and modulation maps alone at all nine times
covers two timestep maps, two image-refiner maps, 30 joint maps and
the final modulation map per evaluation.

With the same stored BF16 inputs, weights and biases, comparing
against FP32 affine evaluation followed by one BF16 rounding yields
171 differing values out of 4,469,760. Rounding the product to BF16
before bias gives 1,096,218 differences. At evaluation zero, the
two timestep maps have 0 versus 307 differences out of 1,280.
These comparisons characterize rounding at the exposed boundaries.
The operator trace records operand and result dtypes, while the
affine probes measure agreement with the rounding alternatives.
Internal accumulator precision is not exposed by the trace.

| Case | Final decoder input words | Rounded BF16 shift mismatches | FP32 shift mismatches |
| --- | ---: | ---: | ---: |
| pear | 16,384 | 0 | 601 |
| boat | 20,480 | 0 | 670 |
| pitcher | 262,144 | 0 | 9,997 |

The decoder comparison starts with each captured final FP32 Euler
sample and changes only the precision of the shift operand. The
[Z-Image spec](../specs/z-image-turbo.md) records the verified
normalization and the reference timestep, modulation and phase
boundaries. The BF16 trajectory was not rerun with a modified phase
or precision policy. The G6b trajectory experiment already reports
the sensitivity of that path to early phase rounding.

## Handoff and verification

- [FP32 block data](../../tests/fixtures/r2/fp32-blocks.tsv) covers both
  image and caption refiner outputs, all 30 joint block outputs, first
  block inputs and branch boundaries for each stream, time
  conditioning, phases and the denoiser output. The hashes and
  samples refer to the reference values in logical row-major order,
  with each FP32 word stored little-endian for hashing and printed
  as eight hexadecimal digits in scalar word order. Phase cosine
  and sine lanes are listed separately in `[tokens,64]` order.
  `NA` marks boundaries outside the corresponding probe.
  Fixed-input columns rerun the first block of each stream against
  its own reference block input.
- [FP32 first-evaluation controls](../../tests/fixtures/r2/fp32-first-evaluation.json)
  identifies the G3a input files by digest and gives the output
  differences, phase fingerprints and control runs. Phase fingerprints
  hash the interleaved real and imaginary lanes in
  `[1,tokens,64,2]` row-major order. Cosine distance is
  `1 − dot(x,y)/(norm(x)·norm(y))` using FP64 reduction.
- [BF16 boundary data](../../tests/fixtures/r2/bf16-boundaries.json)
  gives per-evaluation, per-map mismatch counts, timestep feature
  and embedding samples, and decoder shift examples. The flat indices
  use row-major order. Hexadecimal words preserve the original bits.

The opt-in model diagnostics ran on the reference Apple M5 Pro,
64 GiB, arm64 macOS 27.2.1 (26B131), with PyTorch 2.10.0
(`449b1768410104d3ed79d3bcfe4ba1d65c7f22c0`), Diffusers 0.37.1
and MLX 0.32.2 via mlx-rs 0.34.0. Reference calls used MPS,
deterministic algorithms and CPU fallback disabled. All model
runs held the shared GPU lock. The Engine observation used only a
detached research copy of `e8d4555` and external diagnostics. The
reference assets and G6a store were opened read-only. CPU-side
checks verified the input manifest, phase fingerprints, decoder
words and fixture contents. No crate or tolerance changes are in
the handoff. [Provenance](../provenance/sessions.md).

## Round 2 — TF32-disabled FP32 residual

The scope is the first denoiser evaluation of the same G3a pear,
boat and pitcher inputs. The frame, caption conditioning, timestep and
original FP32 transformer parameters come from the pinned handoff.
The three captured streams use 256, 320 and 4,096 image tokens,
respectively, and 32 aligned caption tokens each. The actual caption
lengths are 23, 24 and 28.

### FP32 comparison design

The stored native PyTorch MPS output is the common anchor. The
separate retained G3a replay matches its first-call inputs and output
byte-for-byte in all three cases. This provides a repeatability check
for one pinned configuration. The other arms measure differences
between valid FP32 computations:

- Native PyTorch CPU execution evaluates the same denoiser in FP32
  using the same weights and inputs.
- Explicit MPS attention uses FP32 query-key products, score scaling,
  softmax and weight-value products. Query tiles preserve the full
  key and value spans.
- Split affine evaluation sums two FP32 partial dot products and
  adds the same bias. A separate arm also partitions the attention
  keys into two groups, using a common maximum for the exponentials
  and combining both sums and weighted numerators before division.
- A fixed-input joint block probe also splits the FP32 sum of
  squares across two feature groups for the RMS norms.

For full evaluations, each arm propagates its own activations.
For fixed-input block replays, each arm starts from the same
captured block input, phases, mask eligibility and conditioning.
The measured reference radius is the greatest observed distance to
native MPS among the reference arms. The reference diameter is the
greatest pairwise distance among those arms. Both exclude the Engine.
These are workload-specific measurements on the reference Mac,
with no implication of a universal cross-backend error limit.

### Output bound

The Engine with TF32 disabled falls within the measured
reference radius for both metrics in all three original cases.
The controls that set each radius can differ by metric.

| Case | Engine RMSE | Reference RMSE radius | Engine maximum absolute error | Reference maximum absolute radius |
| --- | ---: | ---: | ---: | ---: |
| pear | 9.513e-6 | 1.192e-5 | 9.501e-5 | 1.218e-4 |
| boat | 3.355e-6 | 3.814e-6 | 4.487e-5 | 4.974e-5 |
| pitcher | 1.912e-5 | 2.197e-5 | 3.154e-4 | 3.372e-4 |

CPU versus MPS for pitcher gives `1.114e-5` RMSE and
`3.262e-4` maximum absolute error. Changing attention alone on MPS
gives `9.047e-6` RMSE. Changing the affine reduction alone gives
`2.080e-5` RMSE, and changing both gives `2.197e-5`. This explains
why an attention-only comparison understated the observed FP32
spread. The bound is based on independent arithmetic orders and
devices. It requires no run-to-run variation of the native witness.
Both native CPU executions also match one another byte-for-byte.

### First local differences

The first exceedance in the free runs is in the image rotary phase
lanes. All measured reference order arms reuse the same phases.
The Engine's different angle rounding gives cosine-lane RMSE of
`6.31e-8` to `1.51e-7`. The round-1 phase substitution left a
first-output gap of comparable magnitude.

With the same phase and block inputs, the first exceedance is the
image refiner block 0 input to attention, after RMS normalization
and modulation. Its RMSE is `1.32e-7` to `1.35e-7` versus
`8.38e-8` to `8.39e-8` for the largest measured local reference
control. The raw MLP output in that block also exceeds the MPS
controls. Fixing the MLP input gives bit-identical first two affine
projections to native MPS and a SwiGLU relative L₂ error below
`2.88e-8`. Fixing the SwiGLU result as well isolates the
10,240-term output projection. That output matches PyTorch CPU
byte-for-byte in all three cases and differs from native MPS by
about `7.1e-3` RMSE, or `1.07e-6` relative L₂. The largest
projection difference in each case occurs at feature 1,238, at
native MPS magnitudes of about 83,500 to 110,100. An FP64 dot
product at each of those coordinates confirms that MPS is closer
there. The saved probe identifies an early affine
reduction-order difference shared by the Engine and the CPU
reference.

The table gives the first **block outputs** strictly exceeding
the largest reference control measured at that boundary. Free
and fixed comparisons are separate. A crossing compares sampled
orders at one boundary and may be as small as a few FP32 words.

| Case | Free RMSE | Free maximum absolute | Fixed-input RMSE | Fixed-input maximum absolute |
| --- | --- | --- | --- | --- |
| pear | joint 8 | joint 10 | joint 2 | joint 2 |
| boat | joint 14 | joint 19 | joint 2 | joint 2 |
| pitcher | image refiner 1 | joint 11 | caption refiner 1 | joint 0 |

For example, the first free pitcher block-output RMSE crossing is
`1.964e-7` versus `1.899e-7`. The later amplification is much
larger in absolute terms. Some intermediate outputs exceed the
measured local controls even when the final output is inside the
full-evaluation bound.

### Depth and concentration

Pitcher's cumulative error grows unevenly. Its joint-block output
RMSE goes from `1.955e-5` at block 19 to `4.041e-5` at block 20
and `7.732e-5` at block 21. The CPU replay shows a similar jump
from `1.600e-5` to `4.24e-5` and `7.97e-5`. At joint block 21
the largest errors in both paths occur at image token 1,282,
feature 85, where the reference activation is about 1,049.
That single token accounts for 86% of the squared Engine error at
the block output. The caption span accounts for about 0.5%.
The profile then spreads across more features by the last joint
block. Large activations alone are insufficient to predict error.
The three cases have similar maximum reference magnitudes at
block 21, around 6,770 to 6,810, while pitcher has a much larger
error concentrated at a different location.

Resetting to the captured input at every block reduces the Engine's
pitcher RMSE at blocks 20 and 21 to `2.933e-6` and `3.982e-6`.
That is 14× and 19× below the corresponding cumulative errors.
With a reset at block 29, RMSE is `8.469e-6` instead of
`1.580e-4`. Fixing the final layer's hidden state and timestep
gives `4.268e-7` RMSE on the image patch projection. Applying
the native PyTorch final layer only to the image span reproduces
the corresponding projection from the full joint span byte-for-byte.

In the fixed-input block 20, Engine Q and K relative L₂ errors
are `2.42e-7` and `2.40e-7` after head normalization and
`2.46e-7` and `2.44e-7` after pair rotation. Holding the rotated
Q and K and the V inputs byte-identical still produces an attention
context RMSE of `6.999e-7`. The reference branch with explicit
attention and the same block input gives context RMSE of `7.201e-7`.
The fixed-input SwiGLU relative L₂ error is `3.96e-7`; the
split-affine control gives `1.34e-6`. The Engine's large raw MLP
output error is concentrated in large-magnitude caption values.
With the MLP input pinned, its output RMSE is `1.781e-4`
against a reference tensor RMS of 191, with 99.8% of the squared
error in the caption span. The ensuing RMS-normalized output
differs by `2.51e-6` relative L₂ on the fixed-input block,
compared with `2.39e-6` in the split-affine arm. These probes
show small errors at several operations and amplification when
blocks propagate their own inputs.

### Key count and case sensitivity

The attention length probe uses four sampled heads and 16 fixed
queries from pitcher joint block 20. It compares native and
explicit attention against a CPU FP64 calculation rounded to FP32.
The prefix series takes progressively more of the recorded keys
and values. In the repeated series every one of the first 256
keys and values has the same multiplicity, so the exact softmax
weighted average is invariant. From 256 to 4,096 repeated keys,
Engine RMSE against the FP64 calculation increases from
`3.08e-7` to `1.29e-6`. Native PyTorch MPS increases from
`3.30e-7` to `1.31e-6`, and the explicit MPS arm ends at
`3.18e-7`. A 16× increase in key count can therefore raise
accumulation error in this isolated calculation, with the
observed increase depending on the selected kernel.

Full denoiser error varies nonmonotonically with token count. Crop
probes take the top-left portion of pitcher's stored latent and
keep its caption and timestep. The caption swap keeps the original
pitcher frame and timestep and uses pear's captured conditioning.
The swap preserves the 32 aligned caption positions.

| Pitcher probe | Image tokens | Engine RMSE vs native MPS | Split-affine MPS RMSE vs native MPS |
| --- | ---: | ---: | ---: |
| 256 × 256 | 256 | 4.513e-5 | 5.154e-5 |
| 320 × 256 | 320 | 4.011e-5 | 3.678e-5 |
| 512 × 512 | 1,024 | 1.454e-5 | 2.071e-5 |
| 768 × 768 | 2,304 | 2.820e-5 | 2.633e-5 |
| 1,024 × 1,024 | 4,096 | 1.912e-5 | 2.080e-5 |
| 1,024 × 1,024, pear caption | 4,096 | 9.734e-6 | 4.718e-6 |

Both smallest crops have more Engine error than the original
full-frame pitcher. The caption swap roughly halves the error
at the same total token count. The concentration in specific image
features and the crop and caption controls support sensitivity
to the particular activations in pitcher, with length-dependent
rounding as one contributor. The crop series uses one reference
order variant and probes sensitivity. The output bound above
covers the three original fixtures.

### Recommendation and handoff

The measured first-output spread supports accepting the TF32-disabled
diagnostic residual for the three original G3a inputs. The block
probes did not isolate a structural or mathematical correction that
would account for the remaining gap. The comparisons are limited
to evaluation zero on the pinned stack. Later trajectory steps,
other input cases and other hardware have no measured bound here.
The decision to accept the residual for G6 remains with the user.

- [Round 2 block comparisons](../../tests/fixtures/r2/fp32-round2-blocks.tsv)
  give the complete free and fixed block-output series and the
  selected operation comparisons. `fixed-joint20` measures
  operations within block 20 with a shared block input.
  `pinned-joint20` also fixes the immediate inputs to the named
  branch or attention operation. `pinned-image0-mlp` uses the
  recorded input to the image refiner MLP, with an additional
  fixed SwiGLU result for its output projection. `fixed-final`
  uses the captured final hidden state and timestep. `NA` denotes
  a field outside the recorded probe. Flat indices use row-major order. Error
  fractions are squared error in the named span, token or feature
  divided by total squared error.
- [Round 2 output and length controls](../../tests/fixtures/r2/fp32-round2-summary.json)
  give the pairwise output distances, the native-MPS-centered radii
  and reference diameters, the first image-refiner output projection
  digests and FP64 samples, and the attention length probe.

Model-tier checks ran on the same reference Apple M5 Pro as round 1
with the same pinned PyTorch, Diffusers and MLX versions. The CPU
reference used eight PyTorch threads and the MPS reference used
one, with deterministic algorithms requested on both. The
instrumented MLX output matched its unobserved replay byte-for-byte
for all three cases. Pure checks verified the fixtures and handoff
digests. [Provenance](../provenance/sessions.md).

## Milestone record

Moved verbatim from `PLAN.md` on 2026-12-07 (last full version at commit
`9330b49`); only heading levels and relative links were adjusted. Requirement
IDs, decisions, candidates and review wording are unchanged.

### R2 — Z-Image FP32 witness gap and decoder-shift spec (G6b research follow-up)

- **Status:** done (round 2: Claude sanitization review 2026-12-06 approved; merged to `main`); the measured residual was accepted by the user 2026-12-07 · **Role:** Codex research session (separate from every implementation session) · **Branch:** `r/r2-zimage-fp32-gap`
- **Outcome:** an explanation of the residual FP32 difference between the Engine and the
  G3a FP32 witness for boat and pitcher (G6b: 9.89× / 4.06× the attention kernel-order
  control in cosine), or evidence that it is within reference nondeterminism; plus the
  spec facts the G6b bisect established.
- **Do:** (1) record the verified BF16 decoder-shift rounding in `docs/specs/z-image-turbo.md`;
  (2) capture G3a timestep, modulation and phase boundaries with operation dtypes, to
  establish when the R1-observed rounding applies; (3) block-level FP32 captures for boat
  and pitcher (and pear as control) at the first denoiser call, localizing where the
  witness diverges, delivered as sanitized fixtures/spec facts the implementer can
  compare against; (4) a conclusion: a documented structural difference for the
  implementation to fix, or a measured bound that supports accepting the gap.
- **Acceptance:** Claude sanitization review (math, contracts and data only; no code,
  pseudocode transliteration or copied comments); provenance entry in
  `docs/provenance/sessions.md`; no product code changes; does not touch G6c work.
- **Stop:** tolerance changes are the user's decision; a finding that requires product
  changes goes back to the coordinator as a follow-up, not into this session.
- **Candidate:** `f61eea8997779094dceaded444c17770964b2e3e`.
- **Result:** the default MLX Metal FP32 path permits TF32 matrix kernels. The
  first substantial divergence appears in the input projections. Disabling
  TF32 cuts first-output RMSE about 700× for boat and 289× for pitcher.
  The G3a reference replays are byte-identical to their witnesses.
  [Findings and fixture index](R2-zimage-fp32-gap.md).
- **Checks:** reference Mac model tier for G3a fixed-input BF16 and FP32 replays,
  MLX block captures with TF32 enabled and disabled, and the independent G6b
  attention comparison with TF32 disabled. Pure checks verified all 171 block
  rows, schedule summaries, decoder normalization and provenance digests.
  Measurements cover the first FP32 denoiser evaluation and the BF16 affine
  boundaries across all nine times. Runtime policy and tolerance decisions
  remain with the coordinator and user.
- **Claude review (2026-12-06), candidate `3ddf921` (handoff `f61eea8`):** sanitization
  **approved**. The spec changes are prose and equations (decoder normalization with
  explicit rounding, timestep/modulation operation dtypes, rotary phase construction);
  the findings file and fixtures (120 KiB) are measurements, digests and samples; links
  go only to the model card, configs and public Diffusers docs; no code, pseudocode,
  copied comments or source pointers; no crate, tensor-role or tolerance changes
  (the crates' `include_str!` inputs are untouched). Raw evidence (8.17 GiB) stays in
  `research/r2` with a SHA-256 inventory. Conclusion for the G6 closure condition: the
  FP32 witness gap is explained by MLX's default TF32 matrix kernels on FP32 tensors;
  with `MLX_ENABLE_TF32=0` the first-output residual is at most 1.92e-5 RMSE, about
  1.3× (boat) and 2.3× (pitcher) the fused-versus-explicit attention control. Accepting
  that residual is the user's decision. Implementation follow-up if accepted: run the
  Engine's FP32 witness diagnostic with TF32 disabled and record the setting.
- **Round 2 candidate:** `ca218026200d9b5e33c5de44a0e2280f8cf5c828`.
  The user requested further investigation after the approved round-1 merge
  (`c3491e0`). With TF32 disabled, first-output RMSE and maximum absolute error
  fall within the measured native-MPS-centered reference radii for pear, boat
  and pitcher. The pinned early MLP output projection matches PyTorch CPU
  byte-for-byte, and fixed-input late blocks show amplification through the
  free trajectory. Pitcher RMSE is `1.912e-5` against a reference radius of
  `2.197e-5`. The bound covers evaluation zero on the pinned stack and the three
  original G3a inputs. The user's G6 decision remains pending.
  [Round 2 findings](R2-zimage-fp32-gap.md#round-2--tf32-disabled-fp32-residual).
- **Round 2 checks:** reference Mac model tier for native CPU and MPS, alternative
  FP32 reduction orders, TF32-disabled MLX and fixed-input block replays. Pure
  checks verified the 1,482 comparison rows, output bounds, repeatability and
  handoff hashes.
- **Claude review, round 2 (2026-12-06), candidate `fe64a92` (handoff `ca21802`):**
  sanitization **approved**: findings, block series and summary fixtures are
  measurements, digests and protocol prose; no code, pseudocode, copied comments or
  source pointers; no crate, tensor-role or tolerance changes; 2.58 GiB raw evidence
  stays in `research/r2/round2` with an inventory. Conclusion: with TF32 disabled,
  the Engine's first-evaluation output lies inside the measured spread of valid FP32
  reference computations (CPU vs MPS, attention and affine reduction-order arms) for
  pear, boat and pitcher on RMSE and max-abs (pitcher 1.912e-5 vs radius 2.197e-5,
  3.154e-4 vs 3.372e-4); no structural or mathematical correction was found; error is
  carried forward and amplified through the joint blocks, concentrated in specific
  activations. Limits: evaluation zero, three G3a inputs, one host. Optional follow-up
  (not required for G6): the Engine's rotary angle rounding differs slightly from the
  spec'd FP64→FP32 angle construction (cosine-lane RMSE ≤1.5e-7); round 1 showed it is
  not the cause of the gap.
