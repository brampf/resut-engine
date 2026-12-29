# 0033 Qwen-Image-2.1 inference and discovery

Q3 candidate, 2026-12-21. Extends [0032](0032-qwen-image-inputs.md),
[0031](0031-hugging-face-cache.md) and [0027](0027-flux3-inference.md).
[Validation and resource analysis](../validation/Q3-qwen-image-inference.md).

## Discovery

Append the pin to the shared catalog and typed adapter registry. Use the
existing dimension limits, 32-pixel multiple, area ceiling and fixed step
range. Omit the guidance range. Q4 aligns fixed counts with FLUX 3 and
the advertised range. An omitted count and an explicit 40 select the
same profile. Reject any other count and any guidance before queueing.
Effective guidance zero denotes inactivity. Report 8,205 rendered
tokens and check 8,191 retained tokens under the tokenizer lease. Use
`qwen_image_euler` for the fixed 40 updates.

The manifest and acquisition plan carry the license, but neither is part of
a model-list row or capability. Both closed response types need the notice
even for absent weights. Add one optional `license` message to each and
reuse the pinned manifest text. Omit it on the earlier models. Keep request,
manifest, evidence and persistence formats unchanged. As with E5 before
publication, refresh the five affected revision 1 schema documents and
strict clients for 0.4.0. An older closed reader can reject the added field
in a response that includes Qwen. [Migration](../../schemas/README.md#model-readiness-and-ownership).

## Arithmetic and lifetimes

[ADR 0037](0037-staged-direct-weight-reads.md) updates staged weight
loading. The inference arithmetic below still applies.

Use the [Q1 mixed-precision profile](../specs/qwen-image-2.1.md).
The handle retains a verified source, tokenizer and decoder statistics.
Evaluate the retained language tap before releasing language weights.
Within one request, each text block sees its causal text prefix and the
same time-zero modulation. By induction the input to each text block is
independent of every image prediction. Cache its rotated keys and unchanged
values once. Compute fresh image queries, keys and values on every step.
Keep every visible key when partitioning queries. The other language
profiles still issue their original unpartitioned attention call.

Keep the sigma difference and widened velocity in FP32 through the
product. Round the product to BF16 before the FP32 addition, then round
the next state to BF16. This follows the [corrected Q1 solver check](../validation/Q1-qwen-image-reference.md#solver-precision-check).
Use the supplied BF16 model times only for conditioning. Release
the transformer and prefix after the final evaluated update. Decode FP32
with full spatial attention, then evaluate the last local convolutions
in overlapping rows with their complete receptive fields. Keep only the
interior of each band. No independent latent tiles, blending or geometric
changes. Preserve clamped RGBA for comparison and emit the first three
channels as RGB with nearest-even byte rounding.

## Admission and evidence

Charge all active weights throughout the request, including mapped bytes.
Add the Q2 temporary, 512 MiB fixed overhead, 2,560 bytes per pixel,
768 KiB per retained token and the shared 384 MiB allocator cache.
Use maximum retained length for discovery. The 48 GiB default stands.
Validate the estimates against MLX and physical peaks before qualification.

Compare fixed primary boundaries to the BF16 run and whole trajectories
to the FP32 witness. Apply Q1's proposed limits only to trajectory
distances. Report teacher distances without limits or verdicts while
their limits are pending. A numerical proposal is never a freeze.
