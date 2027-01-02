# 0038 How the Swift Engine calculates, and how we judge it

Decided by the owner between 2026-12-30 and 2027-01-01. Replaces the Rust Engine on MLX.
[Measurements and failed attempts](../validation/SW-swift-engine.md)

## Parts

- **Swift 6, Metal and MPSGraph**, without packages. MPSGraph does attention, large multiplications
  and convolutions. It was as fast as or faster than our own kernels and MLX in
  [the first tests](../validation/SW-swift-engine.md#decision--go-for-the-sw1-denoiser).
- **Own Metal kernels** do small steps, and decoder steps where a fixed memory limit matters.
- **Not used:** the convolution in Metal Performance Primitives, because its results were wrong, and Core ML
  and Core AI, because they had no established way to read these BF16 files in place.
- **No MCP server.** No client used it. The Engine reports an empty `mcp_tools` list.

## Precision

BF16 is the published 16-bit format, FP32 has 32 bits.

| Model | Calculation |
| --- | --- |
| Z-Image | Large products and attention in BF16. Running sums, normalization and modulation in FP32 |
| FLUX.2 klein | As Z-Image, with text encoder, time, velocity, sample and Euler update in FP32. The sample is rounded once for the decoder |
| Qwen, both | As FLUX.2 klein, with the decoder in FP32 as well |
| FLUX 3 | FP32 throughout, with the rule below |

The FP32 text encoders widen BF16 weights one layer at a time. FLUX.2 klein and Qwen Turbo round the
result once to BF16 for the denoiser. 40-step Qwen and FLUX 3 keep it in FP32.

**Why these choices.** They come from measurements, made after we saw the results. They are fixed for each model and never depend on
the prompt. Until 0.7.1, Turbo read the prompt in BF16, because FP32 had looked worse in a single test. Over
[nine pictures](../accuracy.md#what-came-out) FP32 is better. Handing the unrounded text to Turbo gave about the same average (seven
pictures), but missed the accuracy rule on one of them (boat). FLUX.2 klein showed no clear difference, so it uses the simpler form. Z-Image gained nothing.

FLUX.2 klein uses the exact step time, keeps the sample in FP32 and rounds Q and K only after rotation. The same kind of change lowered the average for
Z-Image, so it was not made there. [All attempts](../validation/V1-more-pictures.md#attempts-that-cost-no-time)

**FLUX 3.** The GPU's fast FP32 products come out slightly too small. Up to 2,088,960 pixels
(1920 × 1088) the Engine measures this on synthetic numbers and corrects it. If a second check does not
confirm the gain, it uses exact products. Larger images use *split* products: two products with BF16 inputs, added in FP32,
and exact attention. Results report `accelerated_fp32_products` or `split_bf16_products`.

## Accuracy rule

The owner approved the full replay rule on 1 January 2027. Recordings from the development of 0.7 had already shown that
the Engine would probably meet it, so it is not a blind test. It protects against getting worse.
Until 0.7.1, the rule compared with Rust 0.5.1. [Record](../validation/SW-swift-engine.md)

1. **Exact checks:** tokens, schedule and sizes match bit for bit. FLUX 3 and Qwen also regenerate the
   reference's noise from the seed. FLUX.2 and Z-Image use their own generator, which
   [CPU tests check separately](../validation/verification-strategy.md#1-two-kinds-of-checks).
2. **Full replay.** For each recorded distance stage, calculate the root mean square error (RMSE)
   of the Engine and the BF16 recording against the same independent FP32 witness. All values must
   be finite. Every stage must satisfy `engine_rmse <= reference_rmse`.
3. **FLUX.2 klein** must also meet the frozen limits in
   [tolerances.toml](../validation/tolerances.toml). Its separate `--stage isolated` check keeps
   the [single-stage limits](../validation/verification-strategy.md#2-what-the-tools-check-today).

Report `accuracy_bits = log2(reference_rmse / engine_rmse)` when both errors are positive.
Zero Engine error passes the RMSE check. Zero reference error requires zero Engine error.
Only a complete replay gets a verdict. The reference records a ninth step for Z-Image that does
not change the picture. The Engine skips it, so there is nothing to compare.

Even when all limits hold, losing more than 0.5 bits at any stage against the last release stops the check (`WORSE`). Someone must
explain the loss, and the owner decides whether the new values are accepted.
The same alarm applies to each stage run alone on the witness's inputs (`--stage stages`), unless its RMSE is at most `1e-6`.

[What to run after a change](../validation/verification-strategy.md#5-after-a-change)

## Seeds

Noise comes from Threefry for FLUX.2 klein and Z-Image, and from the generator of the reference for Qwen and
FLUX 3. A seed repeats a picture on the same Mac, Engine and macOS. It does not promise the same picture in another program.
