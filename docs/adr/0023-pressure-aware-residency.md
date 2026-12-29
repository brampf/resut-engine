# 0023 Pressure-aware model residency

G9d, RUN-004/005/007. Updates the residency and pressure rules in
[0012](0012-flux-memory-and-seed.md) and [0015](0015-two-model-serving.md).

The admission budget remains 75% of unified memory by default. Combined
residency must also fit within half of unified memory by default. On the
64 GiB reference Mac this gives a 48 GiB solo budget and a 32 GiB combined
ceiling. The full weights, activation allowance and allocator cache reserve
still count. This leaves extra host headroom for switches and keeps the
default solo size envelope. An explicit `RESUT_MEMORY_BUDGET_BYTES` sets
both ceilings, with host pressure checks still in force.

At FIFO dispatch the worker recomputes the plan. If the other model must
be unloaded, the worker verifies under the job mutex that no queued job
needs it, publishes `unloading`, drops the handle, clears the MLX cache
and waits 100 ms before checking pressure. If protected weights make the
dispatch infeasible, the job ends with `resource_refused`. Admission and
`admissible_max_square` use the memory plan with earlier work assumed
complete. Dispatch checks the queue and residency again.

When a submission sees elevated or unreadable pressure, it wakes the worker
and rechecks at most 100 ms apart for up to two seconds. If the worker is
between jobs, it releases unprotected residents in registry order, Klein
then Z-Image. When a running job reaches a pressure checkpoint, only the
other model is eligible. The worker purges cached allocator bytes, polls
for normal pressure at 100 ms intervals for up to two seconds per
checkpoint, and observes cancellation and the execution deadline. A
queued job protects its model until dispatch, cancellation or expiration.
The worker uses the same mutex for queue changes and eviction decisions.

Persistent or unreadable pressure returns the existing `resource_refused`
code, as a submission error before creating a job or as a terminal outcome
after dispatch. A load aborted for pressure leaves the verified conversion
available for retry. Model query states reflect real handle transitions.
The dispatch measurements report the actual retain or unload decision.
After a pressure-triggered unload they preserve the estimated high-water
mark for the dispatch because both models may already have contributed.
Wire contracts and stored record formats remain at their existing revisions.

P4 changes the [geometry and BF16 workspace estimate](0015-two-model-serving.md#p4-geometry-and-activation-allowance).
Apply both limits to square discovery for each installed precision.
The solo budget, combined ceiling, switch accounting, queue protection
and pressure checkpoints above remain in force.
