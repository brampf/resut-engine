# R3 candidate weight quantization

Proposed for FLUX.2 Klein 4B (distilled) and Z-Image-Turbo under MOD-005.
The profiles cover text-to-image at the checkpoint revisions in
[checkpoint-assets.json](checkpoint-assets.json). Both modes use the same
tensor selection. The [R3 evidence](../validation/R3-quantization-bars.md)
applies to that selection and numerical mode.

## Representation

Use groupwise, weight-only affine quantization. For a linear weight with
canonical shape `[output, input]`, each group contains 64 consecutive input
weights from one output row. Every group stores an independent BF16 scale
`s` and BF16 additive offset `β`. Code `q` represents the real weight
`s·q + β`. The implied real zero-point is `−β/s` when `s ≠ 0`. The
format carries the floating offset directly and has no integer zero-point
field. The published MLX description illustrates affine quantization with
`(max − min)/(2ᵇ − 1)` and an origin at the group minimum. Treat scale as
signed and preserve the returned offset. For a synthetic signed group,
the R3 MLX 0.32.5 probe returned a negative scale and an origin at the
group maximum. Use the versioned quantizer for byte-compatible conversion.
The ideal min/max illustration leaves byte-level rounding, signed scale
selection and degenerate groups unspecified.
[MLX affine quantization API](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantize.html)

| Mode | Unsigned codes | Codes per U32 word | Packed shape | Each metadata shape | Weight payload per group |
| --- | --- | ---: | --- | --- | ---: |
| 8-bit | 0–255 | 4 | `[output, input/4]` | `[output, input/64]` | 68 bytes |
| 4-bit | 0–15 | 8 | `[output, input/8]` | `[output, input/64]` | 36 bytes |

Within each word the earliest input occupies the least significant bits.
The group boundary aligns to a word. Payload covers the packed words,
scale and offset. Container overhead is separate. Eligible weights have
input dimensions divisible by 64. Store each matrix and its metadata in
logical row order with no group padding. The matrix operation consumes the packed
weights with BF16 activations and returns BF16 outputs at the affine
boundary. A layer's original additive bias is distinct from the group
offset and remains BF16. [MLX packed matrix multiplication API](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantized_matmul.html)

A synthetic BF16 group with the eight values −7, −5, −3, −1, 1, 3, 5, 7
repeated eight times produced the following first words on MLX 0.32.5
Metal. The offset is 7 in both cases. Constant groups at 0, 2 and −2
produced all-zero codes and reconstructed their input exactly.

| Mode | First packed word | BF16 scale | Codes in that word, in input order |
| --- | --- | --- | --- |
| 8-bit | `0x92b7dbff` | −0.0546875 | 255, 219, 183, 146 |
| 4-bit | `0x02579bef` | −0.875 | 15, 14, 11, 9, 7, 5, 2, 0 |

## Tensor selection

| Model | Quantize | Keep at baseline precision |
| --- | --- | --- |
| FLUX.2 Klein 4B | Linear weights inside the repeated dual-stream and single-stream denoiser blocks. This includes attention projections and feed-forward linear weights, including combined projections where stored together. | Image and text input projections, timestep path, shared stream modulation, output normalization and projection, norm weights and additive biases. |
| Z-Image-Turbo | Linear weights inside both denoiser refiner stacks and the joint transformer stack, including eligible per-block adaptive modulation projections, attention projections and feed-forward weights. | Patch and caption input embeddings, outer timestep path, learned padding vectors, final projection and final modulation, norm weights and additive biases. |

Keep the entire text encoder, token embeddings, VAE and scheduler at their
baseline precision. This includes the FP32 quantities defined by the
baseline scheduler. Leave other nonselected weights and any linear whose
input width is incompatible with the group at baseline precision. Z-Image
conversion starts from the BF16 casting of the pinned transformer, whose
original storage is FP32. That casting order is part of the measured
profile. The model roles and checkpoint precision are described in the
[FLUX contract](flux2-klein-4b.md), [Z-Image contract](z-image-turbo.md) and
[G3a verification](../validation/G3-reference.md).

Published MFLUX documentation establishes 8-bit and 4-bit operating modes
for these model families. The tensor selection above is R3's candidate
profile. MFLUX's public mode flags alone leave exact tensor coverage and
artifact compatibility undetermined.
[MFLUX quantization documentation at release 0.24.0](https://github.com/mflux-community/mflux/blob/8a7fd0a486635f670ef90e02efe1c051ed3f133c/src/mflux/models/common/README.md#quantization)

A conversion record needs the model revision and source hashes, mode and
group size, scale and offset dtypes, packing and orientation, the included
and excluded tensors, and the conversion algorithm revision. Changing
coverage, group size, affine format, or preconversion dtype changes the
profile supported by the R3 evidence.
