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
| FLUX.2 klein, Z-Image | Large products and attention in BF16. Running sums, normalization and modulation in FP32 |
| Qwen Turbo | As above, with time, velocity, sample, Euler update and decoder in FP32 |
| Qwen, 40 steps | As Turbo, but the prompt is read in FP32 |
| FLUX 3 | FP32 throughout, with the rule below |

Turbo reads the prompt in BF16 because FP32 failed one of its trajectory tests. The choice comes from
measurements, made after we saw the results. It is fixed for each model and never depends on the prompt.

**FLUX 3.** The GPU's fast FP32 products come out slightly too small. Up to 2,088,960 pixels
(1920 × 1088) the Engine measures this on synthetic numbers and corrects it. If a second check does not
confirm the gain, it uses exact products. Larger images use *split* products: two products with BF16 inputs, added in FP32,
and exact attention. Results report `accelerated_fp32_products` or `split_bf16_products`.

## Accuracy rule

The reference is an independent calculation in FP32, the *witness*.

1. **Exact checks:** tokens, schedule and sizes match bit for bit. FLUX 3 and Qwen also regenerate the
   reference's noise from the seed. FLUX.2 and Z-Image use their own generator, which
   [CPU tests check separately](../validation/verification-strategy.md#1-two-kinds-of-checks).
2. **Distance:** at every recorded stage of every case, Swift must be at least as close to the
   witness as Rust 0.5.1 was. This holds for mean absolute error, RMSE and cosine distance separately.
   Largest error and channel errors are reported.
3. **FLUX.2 klein** also keeps its frozen limits for the whole run in
   [tolerances.toml](../validation/tolerances.toml). The verifier compares the full run with one FP32 recording.
   Rule 2 is also checked for each stage alone, with `--stage isolated`.
4. **One exception:** the isolated decoder of both Qwen models also passes at or below 0.001 of its frozen
   limit. Both engines calculate it in FP32, and differences around 0.0000003 decided the result.

Earlier limits compared with the 16-bit reference. They rewarded repeating its rounding, even when Swift was closer
to the witness. The owner approved rules 2 and 4 **after** seeing results, so they are not
blind tests. A missing or outdated measurement counts as a failure.

Comparing with Rust again needs the `swift-migration-evidence` tag.
[What to run after a change](../validation/verification-strategy.md#5-after-a-change)

## Seeds

Noise comes from Threefry for FLUX.2 klein and Z-Image, and from the generator of the reference for Qwen and
FLUX 3. A seed repeats a picture on the same Mac, Engine and macOS. It does not promise the same picture in another program.
