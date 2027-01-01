# 0034 Scoped accelerated FP32 products for FLUX 3

Accepted 2026-12-29. After comparing images, the decision owner selected
accelerated FP32 products for FLUX 3 Image Klein. This supersedes the
fidelity-over-latency choice, the startup precision mechanism and the
full-precision learned product description in [ADR 0028](0028-flux3-fp32.md).
The staged lifetime, storage formats, FP32 array and accumulation dtypes,
scheduler and frozen limits continue to apply.

FLUX 3 permits MLX to use reduced-precision products on FP32 arrays in the
text encoder, denoiser and decoder through 2,088,960 pixels (1920×1088)
at any aspect ratio. Larger images use exact FP32 products. The decision
owner set the limit after one of three pairs at 2560×1440 lost a fine
detail with acceleration. Other pipelines keep exact FP32 products and
their existing BF16 and packed kernel choices. The diagnostic process-wide
setting affected the Qwen FP32 decoder without speeding it up.
See the [P6 validation record](../validation/P6-flux3-accelerated.md).

Build a single MLX 0.32.2 with a pinned [patch](https://github.com/brampf/resut-engine/blob/swift-migration-evidence/tools/native/mlx-fp32-products.patch).
Its atomic defaults to exact and has a C setter. MLX consults it while
encoding eligible operations. Native setup verifies the patch digest and
includes it in the native input lock. The cached environment variable in
upstream MLX cannot select a mode for each request.

The daemon's sole generation worker runs each dispatch to completion before
taking the next job. FLUX 3 applies the effective product mode around
synchronous generation through pixel evaluation and PNG encoding.
A guard drains the scoped MLX
stream on exit, restores exact products and releases its process-wide
occupancy. Nested and concurrent scopes are invariant violations.

Accelerated jobs report `accelerated_fp32_products: true` in the existing
effective `optimizations` map. Telemetry marks the three learned stages
with the same name. Exact jobs report an empty map and FP32 arithmetic
telemetry. The precision rows give array and accumulator dtypes.
The default frozen replay uses the same area rule, with explicit
accelerated and exact variants for comparison.
