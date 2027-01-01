# 0017 Build variants and measurements

Requirements OBS-001–009. [How to build each variant](../install.md#build-variants).

Measuring costs time and adds code, so it is chosen when building. Swift package traits add
`Telemetry`, `Profiling` and `Diagnostics` on top of each other. The minimal build contains none of
them. All variants draw with the same code. Memory checks, deadlines and cancelling are always included.

| Setting, read at daemon start | Default | Effect |
| --- | --- | --- |
| `RESUT_TELEMETRY` | 1 | Times and memory for each job |
| `RESUT_PROFILING` | 1 if built in | Time of single stages and operations |
| `RESUT_DIAGNOSTICS` | 0 | Type, shape, mean and range of samples of intermediate results |
| `RESUT_TRACE_EVERY` | 1 | Measure every n-th job |
| `RESUT_TRACE_CAPACITY` | 128 | Entries kept for one job. Dropped entries are counted |

- Measurements are part of the job's result and name their source, unit and method. A value that
  cannot be read is `unavailable` with a reason, never zero.
- Times come from the host's monotonic clock. Stage times can contain waiting, and their sum is not the run time.
- Results never contain whole tensors, prompts or extra copies of images.
- The build identity names the variant, so results from different variants are not mixed up.
