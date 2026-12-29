# 0015 · Two-model daemon serving and residency

**Status** Proposed for G6c review.

The daemon serves both pinned BF16 reference profiles from one local model
store. The model and revision in a generation request select the profile.
Each model adapter owns its geometry, precision, seed mapping, scheduler and
shape-dependent activation allowance. The shared model code encodes PNGs
and reads MLX telemetry. Transport and job persistence handle opaque output
bytes and the existing public contracts.

The worker owns at most one handle per model and executes one job at a time.
Admission takes the full converted weight bytes from the leased manifests,
adds the selected model's activation estimate and a 512 MiB allocator cache
allowance, and checks the daemon budget. When the original residency permits,
it charges the full weight bytes of the other model and keeps both. When
only the requested model fits, the worker finishes the previous dispatches,
drops the other handle and clears the allocator cache before loading or
running the requested model. When the requested peak alone exceeds budget,
the daemon returns `resource_refused` before allocating or queuing. The
refusal includes the cost with and without the other model.

The G6c reference Mac envelope allowed 10,000 bytes per requested image location
plus a fixed 1 GiB for FLUX or 2 GiB for Z-Image. These allowances were in
addition to the resident weights and allocator cache. They covered the measured
workspace with a margin on the tested sizes. [Verification results](../validation/RESULTS.md#g6c-two-model-daemon-serving).

The worker recomputes and persists its plan at FIFO dispatch because intervening
jobs can change residency. The decision uses an additive nullable SQLite column
so revision 1 job records remain readable by earlier builds. A successful job
exposes the charged weight bytes,
the estimate and its headroom, plus `retained_other_model_bytes` and
`unloaded_other_model_bytes`. These fields describe the decision in bytes
from the manifests. The allocator separately reports active and cached bytes
and the job's high-water mark spanning the initial residency, model load and
inference. Cold jobs verify the selected store entry and finish lazy weight
reads before publication as resident. Load cancellation discards any
partially materialized handle. A completed unload remains effective if the
next load is cancelled. Interrupted jobs are reconciled on the next launch.

FLUX retains its CPU seeded normal draw cast to BF16. Z-Image draws FP32
normal samples on the MLX CPU stream using the request's 64-bit hexadecimal
seed. G3a comparisons use the frozen serialized noise and schema 5
tolerances. The public repeatability promise is scoped to the pinned
profile and tested Engine build. [FLUX seed decision](0012-flux-memory-and-seed.md).

## P4 geometry and activation allowance

Both adapters allow 256 through 2560 per side in multiples of 16, with
a separate 4,194,304-pixel ceiling. Check the product after bounding
both sides and before planning, queuing or loading. Report `invalid_input`
with the pixel bound when the pair exceeds it. Cap square discovery by
the integer square root of the area bound before checking the plan.

With the [P4 decoder schedule](0014-z-image-bf16-pipeline.md#shared-decoder-memory-p3-and-p4),
reserve 7,168 bytes per pixel for BF16. Keep 10,000 for U8 and U4.
Add 1 GiB plus 5 MiB for Klein or 2 GiB for Z-Image. All plans charge
the full converted files and the current 384 MiB allocator cache.
[Residency and pressure policy](0023-pressure-aware-residency.md) still applies.

[Calibration and measured headroom](../validation/P4-qhd.md#how-the-allowance-was-chosen).
