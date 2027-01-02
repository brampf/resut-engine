# 0023 Memory budget and loaded models

Requirements RUN-004/005/007.

**Budget.** A job on its own may use up to three quarters of the Mac's memory.
To keep other models loaded, the new job's estimated peak plus their weights must fit
within half the Mac's memory. `RESUT_MEMORY_BUDGET_BYTES` replaces both limits.

**Plan.** Before a job is accepted, the Engine adds up weights, working memory, prompt and reserve.
It counts mapped files too, although macOS could drop them. If the plan does not fit, the job is
refused with `resource_refused` before any model is loaded. The plan is calculated again when the job starts.

| Model | Plan |
| --- | --- |
| FLUX.2 klein | 14.08 GB weights + the larger of 2.5 GiB for the FP32 text encoder and (2 GiB + 3,072 bytes per pixel) |
| Z-Image Turbo | Loaded weights + 2 GiB + the larger of 4,096 bytes per pixel and the buffered transformer files. Add 32 MiB for conversion unless already converted |
| Qwen, both | Decoder + the largest of its three stages + 768 KiB per prompt token |
| FLUX 3 | 17.19 GB weights + 13 GiB + 3,584 bytes per pixel + 512 KiB per prompt token, in steps of 80 tokens + 384 MiB |

When originals must be read into memory instead of mapped from disk, FLUX.2 budgets 15.96 GB
for weights and adds 168 MB of workspace. FLUX 3 and Qwen use the same estimate either way.
The exact numbers are in
`ModelSource.swift`, `QwenMemory.swift` and `FluxThree.swift` in `swift/Sources/ResutEngine`. They are upper estimates
taken from measured peaks. **Measure again before you change the order of operations, precision or the size limits.**

**Changing models.** A model that no waiting job needs is unloaded if the next one would not fit
beside it. A model that a waiting job needs stays.

**Memory pressure.** If macOS reports pressure, the Engine frees idle models and waits up to two
seconds, checking every 100 ms. If the pressure stays or cannot be read, it refuses the job or ends
it with `resource_refused`.

**Discovery.** `admissible_max_square` is the largest square that fits with the longest prompt. The
decision for a job uses its real size and prompt.
