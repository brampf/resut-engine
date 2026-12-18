# G9b physical qualification budgets

Frozen on 2026-12-18 before physical measurements. Scope is the M5 Pro
reference Mac with 64 GiB unified memory and the retained BF16, 8-bit and
4-bit stores. The existing numerical tolerances and public error contracts
apply. GiB and MiB use binary units.

| Limit | Budget |
| --- | --- |
| Standard stress admission | Default 48 GiB for dual residence. For the eviction epoch use 28 GiB (BF16), 21 GiB (8-bit) or 18 GiB (4-bit), each above the two solo 512² estimates and below the corresponding combined estimates. |
| Stress memory high-water | Each reported MLX job peak at or below its dispatch estimate and configured budget. Daemon sampled RSS and lifetime physical footprint each at or below 40 GiB in dual residence and 28 GiB in eviction. |
| Stress memory trend | At matched steady-state jobs for the same model and residency, final minus first end-of-job MLX active bytes at most 64 MiB, cache at most 512 MiB and RSS at most 512 MiB. Compare endpoints after both models have run and also retain the intervening samples for trend inspection. |
| Host memory and swap | Sample actual host pressure and swap at baseline, at least once per second during active physical trials, and during recovery. Pressure must stay normal outside the intentional pressure case and return to normal within 60 seconds of release. Stop at swap growth above 128 MiB over the cohort baseline or above 64 MiB between consecutive samples. Swap may finish at most 64 MiB above baseline after 60 seconds of recovery. The counters are host-wide. |
| Thermal and throttling | Sample Foundation `ProcessInfo.thermalState` (nominal/fair/serious/critical) at least once per second and record power-management limits from `pmset -g therm` where exposed. Start at nominal, stop at serious or critical, or at an observed CPU speed or scheduler limit below 100%. Record unavailable indicators explicitly. No root-only temperature or device-frequency claims. |
| AT-17 runs | Per precision, one dual-residence and one eviction epoch. Each runs 12 serial 512² pear jobs in Klein, Klein, Z-Image, Z-Image order repeated three times. Use four steps for Klein, nine for Z-Image and the pinned fixture seeds. Time limit 12 minutes per epoch, 90 seconds per job. Verify model identity, residency and repeatable PNG digests within each model and precision. |
| Fault repetitions and limits | One demonstrated application outcome and recovery per prescribed fault. Generation, export and import each receive their own full-volume trial on a disposable image of at most 3 GiB. Keep generation's prior committed control artifact and reclaim the test filler before post-fault checks. Check stored receipts, SQLite integrity and prior output bytes after each trial. Cap a fault trial at five minutes, excluding explicit read-only full rehashes (ten minutes per store). |
| Intentional pressure | At most 8 GiB touched by one owned helper, 128 MiB per allocation step with at least one second between steps, and at most 90 seconds from helper start to exit. Apply the same swap and thermal stops and release the helper at the first successful pressure refusal or any critical pressure. Observe admission at normal pressure before the ramp and recovery after release. If a warning cannot be reached inside these limits, record that physical refusal was not qualified. |
| NFR-009 overhead | Same-build BF16 512² cohort for each model, with Standard vs Minimal and Research vs Minimal in separate ABBA comparisons. Each epoch has one cold job and five warm jobs, with the same trace capacity of 128, all jobs sampled and diagnostics enabled in Research. Compare pooled warm CLI medians and the maximum daemon lifetime footprint of the two epochs. Standard ceilings are +3% and +2%. Research readings are diagnostic. Cap each epoch at five minutes and each job at 90 seconds. |
| NFR-009 loss | Minimal has no measurement payload. At capacity 128, Standard and Research report zero drops and collector failures. Three additional consecutive jobs per variant at capacity 1 must finish with matching PNG hashes. Standard and Research must report intentional drops, at most one retained trace event per job and zero collector failures. |

The workloads and timing sample count follow the
[G7b instrumentation cohorts](RESULTS.md#g7b--instrumentation-build-variants-and-telemetry)
and [G8c mode measurements](RESULTS.md#g8c--production-4-bit-qualification).
G8c's solo estimates bound the lower end of each eviction budget. Adding the
other model's resident weight charge gives the upper end. The
[G6c dual-model runs](RESULTS.md#g6c-two-model-daemon-serving) observed
approximately 35.24 GB allocator high-water at 256² and 20–25 GB peak RSS.
The [G8a envelope](RESULTS.md#g8a-bf16-memory-reduction) and G8c solo
footprints leave room for the larger 512² workspace and combined residence
under these caps. The cache trend allowance is the documented 512 MiB
reserve. The active and RSS allowances permit minor bookkeeping variation
while screening for sustained growth on repeated identical work.

G7b observed normal pressure and stable swap in its instrumentation
cohorts. G6c serving ended with lower swap, and its combined numerical
replay showed about 1.28 GiB of host-wide growth. The small swap allowances
cover sample variation while stopping well before a repeat of that growth.
The pressure ramp and thermal limits are protective choices for the shared
reference Mac. The +3% and +2% instrumentation ceilings carry forward the
G7b paired comparison limits. Research overhead remains diagnostic as in
G7b. Any budget miss, corruption or unsafe recovery stops qualification
for a user decision.
