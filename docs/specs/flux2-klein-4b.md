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
