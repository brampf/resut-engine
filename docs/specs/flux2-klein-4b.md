# FLUX.2 Klein 4B distilled text-to-image reference

Scope is one prompt and one image per request, under MOD-004, NFR-002 and §14.1.
The weight and tokenizer bundle is
`black-forest-labs/FLUX.2-klein-4B@e7b7dc27f91deacad38e78976d1f2b499d76a294`.
The oracle uses the Diffusers component layout and the distilled pipeline
identified in its index. Model family variants and image conditioning are
outside these fixture cases. [Publisher card][card], [component index][index].

| Boundary | Contract |
| --- | --- |
| Prompt | Render one user message with the bundled chat template, assistant generation prefix enabled and thinking disabled. Tokenize with the bundled Qwen tokenizer, padding/truncating to 512 tokens for the fixture. The input IDs and attention mask cover all 512 positions. |
| Text conditioning | Qwen3 has 36 transformer blocks with hidden width 2560. Concatenate hidden-state tuple entries 9, 18 and 27 along the feature axis at each token. The result is a `[B,512,7680]` tensor, including the padded positions. Text position IDs are `(0,0,0,l)` for token index `l`. |
| Image token grid | The VAE latent has 32 channels at 1/8 image resolution. Each 2 × 2 group of spatial cells contributes four values per latent channel, ordered by channel and then row and column within the group. For image height `H` and width `W`, the packed grid is `h=floor(H/16)`, `w=floor(W/16)`. Image tokens are row-major with IDs `(0,r,c,0)` and the model boundary shape is `[B,h*w,128]`. Reference dimensions are aligned to 16. |
| Initial noise | Sample a standard normal for the `[B,128,h,w]` grid using the seeded CPU generator and reference conditioning dtype. The fixture serializes the packed `[B,h*w,128]` tensor in little-endian contiguous order. |
| Denoiser | 24 heads of width 128, four rotary axes of width 32 at base 2000, five image/text dual-stream blocks, and twenty joint-stream blocks. The result at the fixture boundary is a velocity tensor on the image token grid. The distilled checkpoint uses one positive-conditioned prediction per step, with no CFG duplication or learned guidance input. The fixture invocation sets guidance scale 1. |
| Decode | In the packed feature domain, invert the VAE normalization per feature with `u = x * sqrt(running_variance + 0.0001) + running_mean`. Undo the spatial packing before decoding the 32-channel latent. The raw decode is NCHW RGB. Image postprocessing maps RGB from the decoder domain with `clamp((rgb + 1)/2, 0, 1)` and exposes NHWC floats for this fixture. |

The default four denoising evaluations use raw positive sigmas equally spaced
from 1 through 1/4. More generally, for step count `N` and packed token count
`S=h*w`, define the empirical coefficients

- `m10(S) = 0.0000873809524 * S + 1.89833333`
- `m200(S) = 0.00016927 * S + 0.45666666`

For `S <= 4300`, the shift is the affine interpolation or extrapolation of
`m10` and `m200` at `N=10` and `N=200`. Above 4300, the shift is `m200`.
For a raw sigma `s`, the shifted value is
`σ = exp(shift) / (exp(shift) + (1/s - 1))`. The discrete schedule uses
`t = 1000σ`, and the Euler solver has an additional terminal sigma of zero.
The denoiser time input is the scheduler timestep cast to the latent dtype
and divided by 1000. The transformer time embedding uses a scale of 1000.
Exact fixtures specify the actual floating-point representations.

Euler integration uses `x_next = x + (σ_next - σ) * v` with the raw
denoiser output `v` as velocity. In the BF16 MPS reference, the FP32 scalar
sigma difference multiplied by the BF16 velocity produces a BF16 term.
The addition to the widened sample is FP32, and the returned update is
rounded to the velocity dtype. The FP32 witness retains FP32 at all three
boundaries. Model tensors, the scheduler boundary and the raw decode remain
separate verification stages. The
[G3 report](../validation/G3-reference.md) records measured precision and
comparison scope. [Transformer config][transformer], [VAE config][vae],
[scheduler config][schedule], [scheduler API][euler].

[card]: https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/blob/e7b7dc27f91deacad38e78976d1f2b499d76a294/README.md
[index]: https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/blob/e7b7dc27f91deacad38e78976d1f2b499d76a294/model_index.json
[transformer]: https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/blob/e7b7dc27f91deacad38e78976d1f2b499d76a294/transformer/config.json
[vae]: https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/blob/e7b7dc27f91deacad38e78976d1f2b499d76a294/vae/config.json
[schedule]: https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/blob/e7b7dc27f91deacad38e78976d1f2b499d76a294/scheduler/scheduler_config.json
[euler]: https://huggingface.co/docs/diffusers/v0.37.1/en/api/schedulers/flow_match_euler_discrete

## FLUX denoiser blocks

This section covers the 4B distilled text-to-image checkpoint. The
[shared contracts](qwen3-and-vae.md) define normalization, attention,
rotation, Qwen3 and the VAE. The [tensor-role table](flux2-klein-4b-tensor-roles.tsv)
records exact stored names and shapes.

### Token, head and time representations

Image and caption projections map 128 and 7680 features, respectively,
to width 3072. A head is a contiguous 128-feature group, with 24 heads
per token. Q and K are RMS-normalized per head with separate learned
gains and ε = 10⁻⁶ before rotation. V is projected directly.
For a head, the four coordinate axes each occupy 32 contiguous features.
Within an axis the pairs are adjacent elements. The base is 2000.
Use text coordinates followed by image coordinates where attention
operates on joint sequences. The image and caption share all attention
keys within this fixture. The Qwen key-validity mask stays in Qwen3.

The conditional time vector `e` is a bias-free MLP over
256 trigonometric features. With `u` the model-facing time,
the angles are `1000u · 10000^(−j/128)`, `j=0 … 127`.
The first half of the input is cosines and the second half sines.
The two weight shapes are `[3072,256]` and `[3072,3072]`, with
SiLU between them. In the BF16 path the multiplication by 1000 uses
the latent dtype, followed by the FP32 sinusoidal calculation and
rounding at the time MLP input. The reference forms MPS rotary phases
and rotated features in FP32 before rounding to head dtype. Guidance embedding weights are absent in this variant.

### Dual and joint stream operators

Define `M(x;s,a) = (1+a) ⊙ LN(x) + s`, with affine-free feature
LayerNorm and ε = 10⁻⁶. Denote the two residual gates as `g_A` and
`g_F`. A separate linear map of `SiLU(e)` for each stream yields
two consecutive triples, in attention and MLP order. Each triple is
shift, scale, gate in that order and each vector has 3072 features.
These six vectors are shared across the five dual-stream blocks
within a denoiser evaluation. The gates are linear and signed.

For each dual stream, joint attention feeds its separately modulated
input through its own Q, K and V projections. Caption and image heads
enter the same attention softmax. The image and caption slices of the
attended sequence have separate output matrices. For each stream let
`A` be its corresponding projected attention result and
`F(z) = W_out[SiLU(a) ⊙ b]` for the consecutive 9216-wide halves
`a,b` of `W_in z`. The residual relation is

```math
y = x + g_A \odot A, \qquad
x' = y + g_F \odot F(M(y; s_F,a_F)).
```

The joint stream spans 20 blocks over caption then image tokens. Its
shared projection of `SiLU(e)` produces one shift/scale/gate triple.
A single 27648-row matrix acts on the modulated input. Contiguous
groups of rows are Q, K, V of width 3072 each, followed by the two
width-9216 SwiGLU halves, with the first half carrying SiLU. Attention
and the 9216-dimensional SwiGLU result operate in parallel on the
same normalized input. The final matrix takes concatenated
3072-feature attention output and 9216-feature SwiGLU output, in that
order. Its 3072-feature result is gated and added as the sole
residual. These operations have no affine biases.

The output keeps the image tokens. The final modulation projects
`SiLU(e)` to scale then shift, in two 3072-wide halves.
Apply the same LayerNorm modulation relation and project to 128
velocity features. No final activation follows the projection.


### Separate publisher transformer export

The single-file checkpoint `flux-2-klein-4b.safetensors` is the
alternate packaging. Its dual-stream attention Q/K/V rows are fused
in query, key, value order. The single-stream `linear1` and
`linear2` fields correspond to the same joined input/output matrix
roles described above. The publisher-format final modulation has shift rows followed by
scale rows. The Diffusers form reverses these two 3072-row groups. The component-shard
layout is the R1 implementation handoff baseline.
