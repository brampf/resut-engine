# Z-Image-Turbo text-to-image reference

Scope is one prompt and one image per request, under MOD-004, NFR-002 and §14.1.
The weight and tokenizer bundle is
`Tongyi-MAI/Z-Image-Turbo@f332072aa78be7aecdf3ee76d5c247082da564a6`.
The oracle uses the pipeline and components identified by its index.
The fixture uses the distilled operating point of nine evaluations with
guidance scale 0. [Publisher card][card], [component index][index],
[Z-Image paper, §4.1][paper].

The reference uses BF16 parameters in the transformer, text encoder and VAE.
Round the original transformer tensors from their stored FP32 values to BF16
at load. The FP32 witness shares the realized noise and uses FP32 parameters
throughout. [Precision decision](../validation/G3-reference.md#decision-z-image-reference-precision).

| Boundary | Contract |
| --- | --- |
| Prompt | Render one user message with the bundled chat template, assistant generation prefix enabled and thinking enabled. The fixture tokenizes to 512 positions with padding and truncation. Pass the tokenizer mask as a boolean tensor to Qwen3. |
| Text conditioning | Qwen3 has hidden width 2560 and 36 transformer blocks. Use the penultimate entry of the returned hidden-state tuple and retain only positions selected by the attention mask. The per-image tensor is `[L,2560]`, where `L` is the count of valid tokens. |
| Initial noise | The solver grid is `[B,16,h,w]`, where `h=2*floor(H/16)` and `w=2*floor(W/16)` for image height `H` and width `W`. The fixture uses dimensions aligned to 16. Noise is sampled from a standard normal using the seeded CPU generator in FP32, serialized directly in contiguous NCHW order. |
| Transformer boundary | The denoiser consumes one `[16,1,h,w]` tensor per image, cast to the transformer execution dtype (BF16 in the reference). The singleton axis denotes a frame. Spatial patches cover 2 × 2 cells, so the unpadded image token count is `(h/2)*(w/2)`. Each patch holds 64 features in within-patch row, column, then channel order. The denoiser returns the unpatchified tensor in the same `[16,1,h,w]` layout. |
| Backbone | Separate image and text refiners each have two blocks. Image features precede caption features in the joint stream of 30 blocks, with width 3840 and 30 attention heads of width 128. Three rotary axes have widths 32, 48 and 48 with base 256. Valid caption tokens carry positions `(l+1,0,0)` and valid image tokens carry positions `(L_p+1,r,c)`, where `L_p` is the caption length rounded up to a multiple of 32. The backbone separately pads image and text sequences to multiples of 32 using learned padding features. |
| Velocity and guidance | With scale 0, one positive-conditioned prediction is used. Squeeze the frame axis, convert the result to FP32 and negate it at the Euler boundary. If the optional positive guidance path is enabled the pre-negation combination is `positive + scale * (positive - negative)`; the G3 fixture exercises scale 0. |
| Decode | Apply the decoder input normalization below. The decoder yields NCHW RGB. Postprocessing exposes NHWC floats mapped by `clamp((rgb + 1)/2, 0, 1)`. |

Let `R_B` denote round-to-nearest-even BF16 and `R_F` denote
round-to-nearest-even FP32. For the BF16 decoder, normalize the final
FP32 Euler sample `z` as
`R_B(R_B(R_F(R_B(z) / R_F(0.3611))) + R_B(0.1159))`.
The divisor is FP32, and the quotient, shift operand and sum are BF16
at their observable boundaries. This reproduces the captured decoder
input exactly for pear, boat and pitcher. The FP32 witness normalizes
with FP32 operands and results.

The nine-step schedule uses equally spaced base sigmas including 1 and 0.
The configuration sets a static shift of 3, giving
`σ = 3s / (1 + 2s)` for base sigma `s`. The scheduler time in training
units is `t = 1000σ`. It appends a terminal sigma of zero, so the final
reference evaluation at sigma zero has a zero Euler step. The Engine
omits that evaluation. Requests and effective settings report nine steps
by default. Progress and timing cover eight evaluations.
The denoiser time input is `(1000 - t) / 1000` in FP32. The time
embedding scales that value by 1000. The schedule for a fixed step count
is resolution-independent.
The fixture defines the actual floating-point representations.

Euler integration uses `x_next = x + (σ_next - σ) * v` with FP32 sample
and velocity. Negation of the raw denoiser output occurs before this update.
The [G3 report](../validation/G3-reference.md) records measured precision and
comparison scope. [Transformer config][transformer], [VAE config][vae],
[scheduler config][schedule], [pipeline API][pipeline].

[card]: https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/blob/f332072aa78be7aecdf3ee76d5c247082da564a6/README.md
[index]: https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/blob/f332072aa78be7aecdf3ee76d5c247082da564a6/model_index.json
[paper]: https://arxiv.org/html/2511.22699v5#S4.SS1
[transformer]: https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/blob/f332072aa78be7aecdf3ee76d5c247082da564a6/transformer/config.json
[vae]: https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/blob/f332072aa78be7aecdf3ee76d5c247082da564a6/vae/config.json
[schedule]: https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/blob/f332072aa78be7aecdf3ee76d5c247082da564a6/scheduler/scheduler_config.json
[pipeline]: https://huggingface.co/docs/diffusers/v0.37.1/en/api/pipelines/z_image

## Z-Image denoiser blocks

See the [shared contracts](qwen3-and-vae.md) for normalization, Qwen3 and
VAE math and the [tensor-role table](z-image-turbo-tensor-roles.tsv) for
exact stored names, shapes and dtypes. The G3a and R1 BF16 reference
observations use the load-time cast specified above. The denoiser receives
BF16 caption features and BF16 image features at the recorded boundary.

### Modality alignment and time

The image patch's 64 features project to width 3840. Caption features
first pass through a learned 2560-wide RMS normalization, then project
to 3840. Both projection biases are learned. Round each modality
length up to a multiple of 32. Replace each added feature after the
projection with its own modality's learned padding vector.

For right-padded Qwen input, remove masked encoder positions before
this alignment. Caption positions in the aligned sequence, including
the learned placeholders, start at `(1,0,0)` and increase the first
axis by one. An actual image patch at row `r`, column `c` uses
`(L_p+1,r,c)`, where `L_p` is aligned caption length; an image
alignment placeholder has zero coordinates. The included positions
participate in attention, including modality alignment placeholders.
Outer padding solely to equalize batch item lengths has a separate
key-validity mask. The single-item fixture's aligned spans are fully
eligible. The learned placeholders do not contribute image patches
to the output.

The timestep MLP uses the angles `1000u · 10000^(−j/128)` with
`j=0 … 127` and `u=(1000−t)/1000`. Input features are cosine then
sine, built in FP32. The two biased maps have shapes `[1024,256]`
and `[256,1024]`, with SiLU between them. The 256-vector is shared
conditioning across the image refiner and the joint stream. The
scaled time, frequency grid, angles, and sine and cosine features are
FP32 on the reference device. Before the first map, cast the features to
the parameter dtype. The affine inputs, weights, biases and results,
the SiLU input and result, and the shared conditioning vector are BF16
in the BF16 reference and FP32 in the FP32 witness.

### Attention, modulation and residuals

Each token has 30 heads of width 128. The bias-free Q, K and V
projections and the output map each have 3840 input and output
features. Before rotary embedding, Q and K use distinct learned
RMS gains over each head and ε = 10⁻⁵. Consecutive rotary axes have
widths 32, 48, 48, base 256 and coordinate limits 1536, 512, 512.
Within each axis, rotate adjacent pairs of Q and K. Let
`a = p · 256^(−2j/d)` for coordinate `p`, axis width `d` and pair
index `j`. The reference computes the frequency and angle on the CPU
in FP64, rounds the angle to FP32, and constructs the phase
`cos(a) + i sin(a)` from that FP32 angle. Phase lanes are FP32.
The same phase table is used for both execution dtypes. On the device,
the Q and K pairs are converted to FP32 for complex multiplication,
then restored to the head dtype.
The MLP is the bias-free 10240-wide SwiGLU
`W₂[SiLU(W₁ x) ⊙ W₃ x]`.

A block has four learned feature RMS gains across 3840 channels
with ε = 10⁻⁵, one on the input and one on the output of each
attention or MLP branch. For the image refiner and joint stream,
each block's biased conditioning map produces four 3840-wide
groups in the order attention scale, attention gate, MLP scale,
MLP gate. Let `A` denote self-attention and `F` the SwiGLU MLP.
The modulation maps take one row of 256 features. Their weights, bias,
outputs, scale offsets and gate activations use the activation dtype
at the recorded operation boundaries. In BF16, the timestep and
modulation affine results are consistent with adding the bias before
rounding the result, with small kernel-order differences against a
widened FP32 control. The BF16 product rounded before bias produces
substantially more differing values. The observed rounding applies
to the single-row maps of the recorded schedule, including the final
modulation. See the [R2 measurements](https://github.com/brampf/resut-engine/blob/swift-migration-evidence/docs/validation/R2-zimage-fp32-gap.md).
The residual equations are

```math
y=x+\tanh(g_A)\odot N_{A,o}\bigl(A((1+s_A)\odot N_{A,i}(x))\bigr),
\qquad
x'=y+\tanh(g_F)\odot N_{F,o}\bigl(F((1+s_F)\odot N_{F,i}(y))\bigr).
```

The two caption refiner blocks have the same residual structure
with both scale multipliers and both branch gates set to one.
They have no time projection. The image refiner has two conditioned
blocks. The 30 conditioned joint blocks concatenate the aligned image
span before the caption span and apply bidirectional self-attention
with the same positional phases and eligibility mask.

Final output applies affine-free feature LayerNorm with ε = 10⁻⁶,
multiplies by one plus a biased projection of `SiLU(e)`, and
uses a biased map from width 3840 to 64 patch features. Keep the
actual image patch span and invert the 2 × 2 packing to produce the
raw velocity prediction. The sign conversion remains outside the
denoiser.
