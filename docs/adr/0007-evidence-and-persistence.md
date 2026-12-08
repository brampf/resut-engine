# 0007 Evidence, measurement and durable records

Requirements DAT-001–005, MCP-005 and OD-09.

The daemon owns the mutable store. Use an Engine-owned SQLite index for job
state, revision and references. Persist the original request, effective
settings once known, status, build identity and artifact provenance in all
builds. Publish large files via content-addressed objects under the private
store. Write to a temporary file in the same filesystem, sync and rename,
then commit the database row and references in one transaction. Synchronize
parent directories before treating published files as durable. After a
crash, expose only committed references and clean unreferenced staging
objects under the store lock. Migration is explicit and transactional.
Backup before incompatible migration and keep the supported rollback
boundary visible. Engine builds reject unknown store revisions rather than
opening them writable.

Default managed retention is 30 days and a 10 GiB output/evidence budget,
excluding the separately managed model cache. At the budget, prune expired
or oldest eligible unpinned terminal records. Preserve admitted jobs,
in-progress temporary files, pinned records and objects referenced by
retained records. Use a single ownership transaction for refcount changes.
If pruning cannot free enough space, refuse additional work and report an
actionable resource failure. Exports outside the managed store are never
pruned. Physical crash recovery and disk-full behavior are runtime tests.

An exchange bundle is an immutable directory with a root `bundle.json` and
the files listed in its `outputs`. The exporter assigns `run_id` to a
measurement run and `trial_id` to a measured attempt within that run.
`suite` identifies the workload and metric definitions, and `suite_revision`
identifies the definition used for the trial. These fields apply to both
producer kinds along with the model revision and environment.

Revision 1 records the Engine build in `engine` and the daemon job ID in
`job_id`. In revision 2 the Engine producer case carries the build
identity and the required `producer.job_id` returned by the daemon.
The external producer case carries a provider name, version and any
available identity digests. External bundles omit `job_id` and use the run
and trial IDs. Each revision has its own schema.
[Published schemas and fixtures](../../schemas/README.md#external-evidence).
Each output contains a logical ID, media type, size and lowercase SHA-256
of the file's exact bytes. Paths use portable ASCII slash-separated segments
with no leading or trailing dots in a segment, maximum 240 characters,
and no traversal or backslashes. Reject case-insensitive collisions,
duplicate IDs, Windows device basenames and a reference to the manifest
itself when checking the bundle as a whole. Check authorization at open and
verify byte length and digest before serving an artifact. Missing,
substituted or altered files produce `integrity_failed`. The digest checks
integrity, while producer authentication requires an independent trust path.
A producer publishes complete directories atomically on the same filesystem.

Measurements carry a metric name, optional stage, unit, source and observation.
Defined units are nanoseconds for durations, bytes for storage or memory
(1 byte = 8 bits), unitless count and unitless ratio, where 1.0 corresponds
to 100%. UTC Unix milliseconds label events for display and correlation.
Host durations use monotonic elapsed time. Device durations come from a
declared device time source and use synchronization where the metric
requires completed work. Never subtract times from different clocks.

`instant` describes one observation. `sum` and `mean` cover the declared
metric scope and include the actual sample count. A `sampled_peak` is the
maximum of the actual samples inside that scope. Report sample count and
the target interval in nanoseconds. Irregular scheduling can miss spikes.
`high_water` is a source high-water counter or an explicitly estimated
high-water value across the stated scope. Record the source and clock for
each method. `measured` contains an observed numeric value including zero.
`estimated` contains a numeric value and the reason or estimator
description. `unavailable` contains null and a reason. Producers identify
the instrument and scope through the suite's revisioned metric definitions.
The reader preserves unknown metrics and their metadata without assuming
comparability.
