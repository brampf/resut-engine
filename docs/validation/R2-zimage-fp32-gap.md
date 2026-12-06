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
detached research copy of `69b4383` and external diagnostics. The
reference assets and G6a store were opened read-only. CPU-side
checks verified the input manifest, phase fingerprints, decoder
words and fixture contents. No crate or tolerance changes are in
the handoff. [Provenance](../provenance/sessions.md).
