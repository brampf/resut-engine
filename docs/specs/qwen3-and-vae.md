# Shared Qwen3 and VAE block contracts

These contracts cover the two pinned P0 text-to-image bundles. The model
specs supply prompt handling, solver geometry and latent normalization.
The exact-name tensor tables describe checkpoint shapes in storage order,
including components that are inactive on this path. [FLUX](flux2-klein-4b.md),
[Z-Image](z-image-turbo.md).

## Notation

An affine map acts on the final feature axis as `W x + b`, with weights
stored in output, input order. For convolutions the stored axes are
output channel, input channel, kernel row, kernel column. The equations
use column-vector notation for one sample or feature token.

For a feature vector `x`, RMS normalization is
`g ⊙ x / sqrt(mean(x²) + ε)`. Layer normalization first subtracts the
feature mean, then scales by the inverse square root of the feature
variance plus ε. An affine-free layer normalization has unit gain and
zero bias. Group normalization performs the centered normalization on
each group of channels and all spatial positions of one sample, with
learned gain and bias per channel. Variances are population means.
`SiLU(x) = x · sigmoid(x)`.

A rotary pair `(a,b)` at angle θ becomes
`(a cos θ − b sin θ, a sin θ + b cos θ)`. One axis of width `d`
at coordinate `p` uses angle `p · base^(−2j/d)`, for
`j = 0 … d/2 − 1`. Pair selection depends on the model. Attention
uses a softmax over eligible keys for each query, weights the values
with that distribution, and scales logits by `1/sqrt(head_width)`.

## Qwen3 conditioning

Both bundles have a width-2560 token embedding with 151936 rows and
36 decoder blocks. The fixture masks are right-padded. Position numbers
are absolute token slots starting at zero. The effective attention
mask combines causal eligibility `key_index ≤ query_index` with
key validity from the supplied tokenizer mask. No sliding window is
configured. Use the recorded effective mask for isolated block
comparisons. FLUX consumes the states at the padded query positions as
well as the valid positions.

Within a block, the first residual term is the output of attention on
an RMS-normalized state. The second residual term is the output of the
MLP on the RMS-normalized result of the attention residual. Both
normalizers have learned gains and ε = 10⁻⁶.

- The query projection produces 32 groups of width 128. Key and value
  each produce eight groups of width 128. Query head `h` attends to
  key/value head `floor(h/4)`. Consecutive query heads share each KV head.
- Learned RMS gains of length 128 are applied to each projected query
  and key before rotation. Values have neither of these transforms.
  Qwen3 uses base 1,000,000 over a 128-wide head, pairing element `j`
  with `j+64`. The reference constructs phases in FP32 and casts the
  sine and cosine to the hidden-state dtype. The RMS reduction widens
  to FP32 and the normalized features round to the input dtype before
  gain multiplication. The attended 4096 features are projected back
  to 2560.
- The bias-free MLP has width 9728. Its intermediate state is
  `SiLU(W_gate x) ⊙ (W_up x)`, projected back to 2560 by `W_down`.
  The attention projections are bias-free and inference dropout is zero.

Numbering blocks from zero, FLUX taps outputs of blocks 8, 17 and 26
and concatenates features in that order. Z-Image taps the output of
block 34 and retains only positions selected by its tokenizer mask.
The reviewed oracle executes the loaded Qwen3 model. Blocks beyond the
last tap and the final text-model RMS have no influence on the published
conditioning. The FLUX causal-language-model wrapper can compute
logits with a tied embedding and has no separate head tensor in the
bundle. Logits are outside the conditioning path.
[R1 provenance](https://github.com/brampf/resut-engine/blob/80d4d4f26e75ce8aa910667b29e450e4df78ea5e/docs/provenance/sessions.md#2026-12-06--r1-block-contracts).

## VAE decoder

The two decoders share a spatial architecture with different latent
channel counts. The contracts cover the image-decoder path. The decoded stream has shape `[B,C,h,w]`.

- Entry for FLUX is a learned biased 1 × 1 post-quantization
  projection on 32 channels, followed by a biased 3 × 3 convolution
  to 512 channels. Entry for Z-Image is a biased 3 × 3 convolution
  from 16 to 512. The G3a teacher-forced decoder inputs are after the
  model-specific unpacking and latent normalization, before these
  entry convolutions.
- The middle stage has two 512-channel residual blocks with one
  residual attention block between them. The attention normalizes
  in 32 groups, flattens the spatial positions in row-major order,
  and uses a single 512-wide attention head across all positions
  with biased Q, K, V and output projections. There is no rotary
  position transform. Its projected spatial result adds to the
  input with residual scale one.
- The decoder has four up stages with output widths 512, 512, 256,
  128, each with three residual blocks. The first three stages
  double both spatial axes by nearest-neighbor expansion followed
  by a learned biased 3 × 3 convolution. The last stage preserves
  spatial size. These operations produce an 8× linear expansion
  from the latent grid.
- A residual block adds its shortcut to the branch described by
  `C₂(SiLU(GN₂(C₁(SiLU(GN₁(x))))))`. The two learned
  3 × 3 convolutions have stride one, symmetric zero padding of one,
  and bias. The shortcut is the input itself at constant width
  or a learned biased 1 × 1 convolution at a channel transition.
  Residual scale is one. The block has no time-conditioning input in
  the two pinned text-to-image decoders.
- Output is a 32-group normalization on 128 channels, SiLU and a
  biased 3 × 3 convolution to three RGB channels. The group
  normalizers use ε = 10⁻⁶. The model-specific pipeline spec defines
  the conversion from raw RGB to the image boundary.

The tensor maps identify VAE encoder tensors, the FLUX encoder-side
moment projection, and the FLUX BatchNorm training counter as unused
for text-to-image decode. FLUX uses the packed BatchNorm mean and
variance at its latent boundary. The R1 provenance entry records the pinned reference inputs.

## Checkpoint and verification coverage

- [FLUX checkpoint mapping](flux2-klein-4b-tensor-roles.tsv) covers
  967 tensor entries across the component shards and the separate
  publisher-format transformer export.
- [Z-Image checkpoint mapping](z-image-turbo-tensor-roles.tsv) covers
  1163 tensor entries across its component shards.
- Table states are `active`, `unused` for text-to-image, or
  `alternate` for the FLUX transformer already supplied in the
  Diffusers layout. File and tensor name together form the key.
  The shape and dtype are read from the pinned Safetensors headers.
  Roles identify mathematical coefficients, including tensor kind
  and branch. No weight values appear in the tables.
- The [block fixture index](../../tests/fixtures/r1/block-inputs.json)
  supplies isolated block inputs and expected outputs with member
  names, logical shapes and dtypes, and file and tensor digests.
