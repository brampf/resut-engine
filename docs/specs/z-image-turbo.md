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
| Decode | Cast the final sample to the decoder dtype and apply `z / 0.3611 + 0.1159`. The decoder yields NCHW RGB. Postprocessing exposes NHWC floats mapped by `clamp((rgb + 1)/2, 0, 1)`. |

For `N=9` evaluations, base sigmas are equally spaced including 1 and 0.
The configuration sets a static shift of 3, giving
`σ = 3s / (1 + 2s)` for base sigma `s`. The scheduler time in training
units is `t = 1000σ`. It appends a terminal sigma of zero, so the final
evaluation at sigma zero has a zero Euler step. The denoiser time input is
`(1000 - t) / 1000` in FP32 and its time embedding scales that value by
1000. The schedule for a fixed step count is resolution-independent.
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
