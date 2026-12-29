# 0034 Scoped accelerated FP32 products for FLUX 3

Accepted 2026-12-29. After comparing images, the decision owner selected
accelerated FP32 products for FLUX 3 Image Klein. This supersedes the
fidelity-over-latency choice, the startup precision mechanism and the
full-precision learned product description in [ADR 0028](0028-flux3-fp32.md).
The staged lifetime, storage formats, FP32 array and accumulation dtypes,
scheduler and frozen limits continue to apply.

FLUX 3 permits MLX to use reduced-precision products on FP32 arrays in the
text encoder, denoiser and decoder. Other pipelines keep exact FP32
products and their existing BF16 and packed kernel choices. The diagnostic
process-wide setting affected the Qwen FP32 decoder without speeding it up.
See the [P6 validation record](../validation/P6-flux3-accelerated.md).

Build a single MLX 0.32.2 with a pinned [patch](../../tools/native/mlx-fp32-products.patch).
Its atomic defaults to exact and has a C setter. MLX consults it while
encoding eligible operations. Native setup verifies the patch digest and
includes it in the native input lock. The cached environment variable in
upstream MLX cannot select a mode for each request.

The daemon's sole generation worker runs each dispatch to completion before
taking the next job. FLUX 3 enables acceleration around synchronous generation
through pixel evaluation and PNG encoding. A guard drains the scoped MLX
stream on exit, restores exact products and releases its process-wide
occupancy. Nested and concurrent scopes are invariant violations.

Report `accelerated_fp32_products: true` in the existing effective
`optimizations` map. The precision rows give array and accumulator dtypes.
Telemetry marks the three learned stages with the same optimization name.
No request parameter changes. The frozen replay defaults to accelerated
products and also has an exact test variant for comparison.
