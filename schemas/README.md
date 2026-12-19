# Resut Engine public schemas

The Engine owns these self-contained JSON Schema Draft 2020-12 documents.
An independent producer or client can copy the required schema files and
validate them with a standard Draft 2020-12 implementation. No network
resolution or Engine imports are needed.

| Contract | Revision 1 documents |
| --- | --- |
| Version and discovery | [Build identity](v1/build-identity.schema.json), [capabilities](v1/capabilities.schema.json), [client hello](v1/client-hello.schema.json), [server hello](v1/server-hello.schema.json) |
| Commands and structured errors | [IPC request](v1/ipc-request.schema.json), [IPC response](v1/ipc-response.schema.json), [structured error](v1/structured-error.schema.json) |
| Generation | [Request](v1/generation-request.schema.json), [submission](v1/job-submission.schema.json), [result](v1/generation-result.schema.json), [event](v1/job-event.schema.json) |
| State and persistence | [Job snapshot](v1/job-snapshot.schema.json), [job transition](v1/job-transition.schema.json), [model manifest](v1/model-manifest.schema.json), [model transition](v1/model-transition.schema.json), [daemon status](v1/daemon-status.schema.json), [daemon transition](v1/daemon-transition.schema.json) |
| External evidence | [Evidence bundle revision 1](v1/evidence-bundle.schema.json) |

Each [fixture file](fixtures/) contains an array of cases for its matching
schema. Validate each case's `instance` and compare against `valid`.
`label` names the case. `exit_code` is the expected CLI status when present.
The compatible client hello cases include a `selected_ipc` expectation
against the revision 1 capabilities fixture. A null selection means that
there is no common revision even though the hello itself is well formed.
Fixtures use synthetic data. To assemble the valid external bundle, write
the `external-measurements` instance to `bundle.json` and pair it with the
[fixture artifact](../tests/fixtures/contracts/evidence/outputs/notes.txt) at
`outputs/notes.txt` relative to the manifest. Its byte length and digest
match the example. Other artifact metadata in the fixtures exercises
document conformance.

## External evidence

Select the evidence schema using `bundle_revision` before decoding the
manifest. [Revision 1](v1/evidence-bundle.schema.json) retains the
original mandatory Engine identity and its [fixtures](fixtures/evidence-bundle.json).
[Revision 2](v2/evidence-bundle.schema.json) uses the mandatory `producer`
object. The Engine case contains `provider`, the standard `build`
identity and the required `producer.job_id` returned by the Engine daemon.
The external case contains `provider`, `version` and an optional map of
SHA-256 `digests`. Omit `job_id` for external bundles. Name digests for
the identified item, such as `binary` or `package`. Report unrecognized
revisions as unsupported.

For both producer kinds, the exporter assigns `run_id` to the measurement
run and `trial_id` to one measured attempt within that run. `suite`
identifies the workload and metric definitions, and `suite_revision`
identifies the revision used for the trial. The run and trial IDs identify
external trials. An Engine trial also links to the daemon's job through
`producer.job_id`. Revision 1 carries that Engine job ID at the root.

The [revision 2 conformance fixtures](../tests/fixtures/contracts/evidence/revision-2.json)
contain accepted Engine and external manifests and rejected forms of each.
Validate each `instance` and compare the result to `valid`. The accepted
instances also work with the same `outputs/notes.txt` artifact as
revision 1.

Refresh revision 1 schema copies for G7a's optional `admissible_max_square`
and `measurement_lease` fields and the `measurement_lock` IPC command.

- [CLI and socket protocol](../docs/adr/0001-local-ipc-and-cli.md)
- [Local paths and permissions](../docs/adr/0002-paths-and-permissions.md)
- [Resource limits and deadlines](../docs/adr/0003-runtime-limits.md)
- [Compatibility and revision negotiation](../docs/adr/0004-compatibility.md)
- [Schema generation and conformance](../docs/adr/0006-schema-conformance.md)
- [Portable artifacts, checksums and measurements](../docs/adr/0007-evidence-and-persistence.md)
- [State machines and lifecycle](../docs/adr/0008-lifecycle.md)

To regenerate after an authorized contract change, update the defining
Rust types and regenerate into the applicable revision directory:

```sh
cargo run --locked -p resut-contracts --features schema --example export_schemas -- schemas/v1
cargo run --locked -p resut-contracts --features schema --example export_schemas -- schemas/v2 2
cargo test --locked -p resut-contracts
```

## Model management

```sh
resut model download https://huggingface.co/black-forest-labs/FLUX.2-klein-4B --plan --json
resut model download black-forest-labs/FLUX.2-klein-4B --offline --precision bf16 --events jsonl
resut model download black-forest-labs/FLUX.2-klein-4B --precision bf16 --precision u8 --precision u4 --events jsonl
resut model inspect black-forest-labs/FLUX.2-klein-4B --revision e7b7dc27f91deacad38e78976d1f2b499d76a294 --rehash --events jsonl
resut model remove black-forest-labs/FLUX.2-klein-4B --revision e7b7dc27f91deacad38e78976d1f2b499d76a294 --precision u8 --json
```

A source can be an `owner/name`, an HTTPS Hugging Face repository URL, or
a URL with `/tree/REVISION`, `/blob/REVISION/PATH` or `/resolve/REVISION/PATH`.
Repository URLs and links with revision `main` use the pinned commit and set
`revision_defaulted`. An explicit revision must match the pinned commit.
Query strings and fragments are ignored on these URLs. File links select
the full Engine bundle. Repeating `--precision` selects multiple conversions. The
default is `bf16`. `u8` and `u4` are the 8-bit and 4-bit modes.
`model convert` accepts a single `--precision` plus the existing `--q8` and
`--q4` spellings. Packed conversion uses Metal.

`--plan --json` returns the [download plan](v1/model-download-plan.schema.json)
offline. It lists the license, pinned files, sizes and digests, and the planned
transfer, cache reuse and staged bytes for each file and in total. Partial
prefixes count provisionally toward staged bytes and the completed file must
still pass SHA-256. `conversion_bytes_needed` estimates missing conversions
with header and manifest allowance. `required_free_bytes` estimates peak
additional disk space across transfer, import and conversion. It charges an
import copy for sources on another device or when the store volume lacks
advertised clone support. Same-volume clones share blocks, so a transfer
and its imported clone count once. If an unexpected copy fills the disk,
import stops before publishing the originals. `original_bytes_needed`
still reports the full logical size of missing originals. `free_bytes` is
measured on the selected store volume. If all requested precisions are
installed, the plan reports zero transfer, original and conversion bytes needed even after
originals-only removal. Cache lookup uses `HF_HUB_CACHE`, then `HF_HOME/hub`,
then `~/.cache/huggingface/hub`. A download checks the estimate before transfer.
Its [JSON result](v1/model-download-result.schema.json) contains the preflight
plan and the final IPC-style model response for the last requested precision.

`--offline` verifies and installs from staged downloads, the read-only
Hugging Face cache and committed originals, in any combination. It never
starts curl or opens a network connection. If a required file has no
verified local copy, the command returns `download_required` before
publishing any changes. The daemon must be stopped for installation.
`--offline` and `--plan` are mutually exclusive.

`--events jsonl` is an alternative to `--json` for model commands. The
[model operation event](v1/model-operation-event.schema.json) uses the
same revision and event envelope style as job events. For example:

```json
{"event_revision":1,"event":{"type":"progress","phase":"download","file":"tokenizer/tokenizer.json","completed_bytes":24,"total_bytes":32}}
```

Progress is sampled at most five times per second per process, so short
files or phases can finish between samples. Counters are for the current
file and phase. Import, conversion and rehash report source bytes read.
After progress starts, the terminal `event.type` is `result`, with
`result.status` set to `succeeded` or `failed` and an `output` or `error`
respectively. A failure before the first event emits the standalone
structured error. SIGINT or SIGTERM produces `cancelled` (exit 6) when
observed at an operation boundary. Repeating the command resumes partial
transfers and completes the remaining work. Each file has a connection and
stall timeout. A failed transfer pauses for one second before retrying,
and three consecutive attempts with no progress end the transfer.

| Error code | Context | Client action |
| --- | --- | --- |
| `invalid_input` | `field: "/source"` for malformed links | Supply a catalog source. |
| `unsupported_capability` | `supported_models` lists pinned IDs and revisions | Select a supported repository and revision. |
| `unavailable` | `resource: "daemon_running"` or `"store_in_use"` | Stop the serving daemon or wait for store access, then repeat. Verified downloads remain staged until publication. |
| `unavailable` | `resource: "download_failed"` | Repeat to resume after a transfer failure. |
| `unavailable` | `resource: "download_required"` and the affected asset in `field`, when known | Make a verified local copy available or explicitly request an online download. |
| `resource_refused` | `resource: "disk_space"` | Inspect the plan and make space on the selected volume. |
| `integrity_failed` | `field` identifies the affected asset | A mismatching completed download is discarded. Repeat to fetch that asset again. |
| `not_found` | `resource: "originals_required"` | Download or import the originals before making a new conversion. |

`model list`, `model inspect` and `capabilities` add optional
`installed_precisions`, `original_bytes` and `partial_bytes` fields.
Each installed row includes `precision`, `profile`, `state` and
`store_bytes`. Capabilities add `admissible_max_square` to each row.
The existing capability arrays include the installed profiles and
precisions. Their first entries and the top-level admissible square
describe the primary conversion. The inspect manifest shows that same
conversion. A single-conversion store keeps its existing primary
precision and manifest. Generation selects `reference` with BF16
(default precision) or `optimized` with explicit `u8` or `u4`.

`model remove MODEL --revision SHA` removes the entire bundle and its
partial data. Use `--precision PRECISION`, `--originals` or `--partial` for
a targeted removal. Only one selector is accepted. Originals-only removal
keeps installed conversions and their verified tokenizer. `store_bytes`
reports committed logical asset bytes, including any retained tokenizer.
`partial_bytes` reports staged file bytes separately. APFS clones share
blocks, so reported sizes can exceed the space freed by deletion.

See the [plan fixtures](fixtures/model-download-plan.json),
[download result fixtures](fixtures/model-download-result.json),
[event fixtures](fixtures/model-operation-event.json) and
[structured error fixtures](fixtures/structured-error.json).

## Image dimensions

Validate width and height independently against their inclusive bounds
and multiples. When a model advertises a non-null `max_image_area`, also
require `width × height <= max_image_area`. This geometry limit applies across
precisions. `admissible_max_square` estimates a square side under the
current memory plan. The daemon checks the requested rectangle itself.

P4 adds the optional pixel bound before first publication. Clients that
ignore extra response fields continue to work. Strict readers must refresh
both revision 1 capabilities and server-hello schemas and any generated
types. [Compatibility](../docs/adr/0004-compatibility.md).
