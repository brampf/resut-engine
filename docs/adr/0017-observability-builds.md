# 0017 Compile-time observability and per-job measurements

> **Written for the Rust Engine.** Where it names Rust crates, Cargo or MLX, read it as history. [ADR 0038](0038-native-swift-engine.md) describes the Swift Engine.

Requirements OBS-001–009. See [build commands and runtime settings](../validation/engine-development.md#observability).

The source build selects a cumulative Cargo feature set. `telemetry`
enables daemon counters and typed pipeline boundaries. `profiling` adds
host evaluation spans and model residence timing. `diagnostics` adds
metadata and finite summaries from evaluated arrays. Features propagate
through both model adapters and the shared MLX crate. Minimal compiles
without these modules, calls or state and shares the same scheduler, model
loading, inference, PNG encoder and durable job lifecycle. Queue deadlines,
resource checks, cache configuration and cancellation remain operational
logic. The selected native MLX dependency retains its internal allocator
accounting in all variants.

The daemon reads the collector settings at startup. Sampling is deterministic
over dispatched jobs, starts with the first dispatch, and restarts with each
daemon. A sampled job has one capped event list. New entries are discarded once
the list is full. A folded entry that cannot be retained counts every uncovered
observation it would have represented. The fixed-size drop and failure counters are appended even
when the list is full. Cap the event list at 128 entries to fit the complete
result in the existing 64 KiB terminal event frame. Legacy Standard memory and cache counters are another
fixed-size group. Collector read failures produce unavailable values and
leave generation running.

Store sampled successful runs in the existing job record and expose them in
its existing `measurements` array. The enclosing result binds every
measurement to the job ID, output artifact IDs and digests, producer build
and effective settings. Effective settings identify the model revision, Metal
execution path, scheduler, precision and optimization settings. Observable
adds the worker's actual residency decision and cache cap. Stage identifiers
are stable within a job. Completed denoising stages are numbered from 01.
No wire types, enum values, schema files or private SQLite record shapes change.
Revision 1 readers that validate closed objects can still decode these results.

Standard durations use the host monotonic clock. Queue wait spans enqueue
through the transition to running. Run time starts after dispatch and ends
after successful output publication. Load includes store integrity verification,
configuration and materialization. Text starts at pipeline entry. Denoising
steps end at the evaluated scheduler update. VAE ends at the evaluated decoder
output. Pixel materialization and PNG encoding have separate intervals. The
first text span and completed step spans can include required pipeline bookkeeping
and intervening cancellation or resource checkpoints. The span set is partial
and should not be added to reconstruct run time. A resident cache hit has no
load span. Shader compilation has no separate measurement in the serving adapter.

Observable operation spans time host work through the existing MLX evaluation
boundaries. They can include graph construction, CPU work, dispatch and waiting.
Model residence duration covers the interval from successful materialization
to explicit eviction, and represents an ownership scope for model weights.
Timestamped Metal kernel activity and individual allocator block lifetimes
are unavailable through this serving interface. Device and allocator lifetime
metrics therefore carry explicit unavailable observations. Max RSS is a
lifetime process high-water mark, separate from the external daemon physical
footprint and MLX allocator counters.

Research requires explicit opt-in for tensor diagnostics. Each boundary can
record dtype, dimensions and mean, minimum and maximum of up to 256 finite
values borrowed from evaluated, readable storage. Only the aggregate and
sample count survive. A result cannot carry raw tensors, prompt copies or
image copies in its measurements. Serving has no reference tensor input,
so the delta is unavailable. The opt-in model suites compare against the
frozen reference tensors independently. Measurements retain the job's
authorization and pruning rules under ADRs 0002 and 0007. There is no
diagnostic file export or additional listener.

The existing build identity fields carry the variant and effective compiled
collector flags. The executable computes its own binary digest. Observed
collector sources and the measurement harness invocation identify runtime
settings separately. All build variants generate without an MCP process.

## G9e repeated denoising observations

When Research diagnostics are enabled, each repeated operation folds consecutive
step observations with matching dtype and dimensions. Each pending range holds
the dtype and shape, a sum of the enabled host operation spans, and aggregates
from the same up-to-256-element sample inspected at each evaluated boundary.
Memory holds one pending range per repeated operation. A step gap or a change
in dtype or shape flushes that range. The first post-loop boundary flushes all
remaining ranges. The supported adapters have fixed per-operation shapes and
dtypes within a job.

A stage such as `denoiser_steps_01_to_09` identifies the operation and inclusive
one-based range. `operation_elapsed_total_ns` sums that range's host operation
spans. The tensor dtype and dimensions describe every observation in the range.
`tensor_summary_elements` counts all elements in usable samples, and the mean
weights each usable sample by its element count. Minimum and maximum span those
same elements. One unusable value invalidates its boundary sample as before.
A range with mixed availability includes `tensor_summary_unavailable_steps`.
If every sample is unavailable, the range has an unavailable `tensor_mean`
with the same reason as a standalone observation. Unnumbered tensor boundaries
and completed-step stage durations keep their existing measurements.

If an entry is dropped, coverage is charged per original measurement. A lost
dtype, dimension or operation total counts once per represented step. A lost
sample statistic counts once per usable boundary sample. A lost unavailable
entry counts once per unavailable boundary sample. Together these rules keep
the loss counter comparable to the unfurled trace when capacity is one. The
new identifiers use the existing measurement shape, method, units and sources.
The 128-entry cap, 64 KiB terminal frame and runtime defaults stay in effect.
[Capacity bounds and measurements](../validation/G9e-research-trace.md).
