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

## Warnings

A successful result can carry `warnings`, a list of texts. Each begins with a stable code, a colon and a space, such as
`prompt_truncated: This model reads only …`. Check the code and not the sentence, and ignore codes you do not know.

| Code | Meaning |
|---|---|
| `prompt_truncated` | FLUX.2 klein or Z-Image ignored the end of a description that was too long |

## Prompt count

[`prompt-count`](v1/prompt-count.schema.json) is the answer of `resut prompt count`. It reads only the model's tokenizer,
so a client can call it while the user types. It takes about 0.2 seconds.

| Field | Meaning |
|---|---|
| `tokens` | Tokens of the description, without the words that the Engine always adds for the model |
| `max_tokens` | How many of them the model allows. The 512, 8,192 and 8,205 tokens elsewhere include the added words |
| `over_limit` | `ignored`: the model ignores the end of a longer description. `refused`: the Engine refuses it |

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

- [CLI and socket protocol](../docs/adr/0001-local-ipc-and-cli.md)
- [Local paths and permissions](../docs/adr/0002-paths-and-permissions.md)
- [Resource limits and deadlines](../docs/adr/0003-runtime-limits.md)
- [Compatibility and revision negotiation](../docs/adr/0004-compatibility.md)
- [Schemas and code must agree](../docs/adr/0006-schema-conformance.md)
- [Portable artifacts, checksums and measurements](../docs/adr/0007-evidence-and-persistence.md)
- [State machines and lifecycle](../docs/adr/0008-lifecycle.md)

**To change a format,** get the owner's approval, then edit the schema, the Swift type in
`swift/Sources/ResutContracts` and the fixtures together. The contract tests compare all three.
An incompatible change needs a new revision.

## Model management

```sh
resut model download https://huggingface.co/black-forest-labs/FLUX.2-klein-4B --plan --json
resut model download black-forest-labs/FLUX.2-klein-4B --offline --precision bf16 --events jsonl
resut model inspect black-forest-labs/FLUX.2-klein-4B --revision e7b7dc27f91deacad38e78976d1f2b499d76a294 --rehash --events jsonl
resut model remove black-forest-labs/FLUX.2-klein-4B --revision e7b7dc27f91deacad38e78976d1f2b499d76a294 --precision u8 --json
```

A source can be an `owner/name`, an HTTPS Hugging Face repository URL, or
a URL with `/tree/REVISION`, `/blob/REVISION/PATH` or `/resolve/REVISION/PATH`.
Repository URLs and links with revision `main` use the pinned commit and set
`revision_defaulted`. An explicit revision must match the pinned commit.
Query strings and fragments are ignored on these URLs. File links select
the full Engine bundle. Download and conversion accept `--precision bf16`
and default to it. A request for `u8` or `u4` returns
`unsupported_capability` at `/precision`. The removed `--q8` and
`--q4` options return a usage error. Generation rejects `u8` or `u4`
at `/parameters/precision` without fallback.

`--plan --json` returns the [download plan](v1/model-download-plan.schema.json)
offline. It lists the license, pinned files, sizes and digests, and the planned
transfer, cache reuse and staged bytes for each file and in total. Partial
prefixes count provisionally toward staged bytes and the completed file must
still pass SHA-256. `conversion_bytes_needed` estimates missing conversions
with header and manifest allowance. A verified Hub snapshot supplies
BF16 directly at zero conversion cost. `original_bytes_needed` counts
missing logical blob bytes, including any resumable prefix.
`required_free_bytes` covers remaining transfer and conversion. Across
volumes it uses the larger of that amount and the missing blob bytes,
and `free_bytes` uses the smaller free-space reading. This conservative
check may refuse an asymmetric pair of volumes. Existing conversions
need no originals for reuse. The [JSON result](v1/model-download-result.schema.json)
includes preflight and the final IPC-style reply for BF16.

Only an explicit download can publish new cache entries. It takes the
Hub blob lock, publishes verified files without replacement and adds
relative links at the pinned revision. It never creates or updates refs.
A detached snapshot can disappear during `hf cache prune`. A conflict
requires repair by the cache owner. `--offline` may publish from local
staging or verified repository blobs. It never goes online. A missing
input yields `download_required` before publication. FLUX 3 and both
Qwen pins require a complete authorized local snapshot or existing Engine
assets and refuse online acquisition. `--offline` and `--plan` are
mutually exclusive. Stop the daemon for private store changes, including
conversion and targeted removal.

The daemon inherits `HF_HUB_CACHE`, then `HF_HOME/hub`, then the default
user Hub cache. Live commands keep using that root until restart. A
download or offline inventory operation uses the invoking environment.
`model list` and `model inspect` run offline when the daemon is stopped
or when given `--store-root`, `--events jsonl` or `--rehash`. Use the
event stream to report and cancel initial verification. A matching
private receipt skips subsequent hashing unless `--rehash` is set.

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
| `unavailable` | `resource: "daemon_running"` or `"store_in_use"` | Stop the serving daemon or wait for store access, then repeat. Shared downloads may already have completed. |
| `unavailable` | `resource: "download_failed"` | Repeat to resume after a transfer failure. |
| `unavailable` | `resource: "download_required"` and the affected asset in `field`, when known | Make a verified local copy available or explicitly request an online download. |
| `resource_refused` | `resource: "disk_space"` | Inspect the plan and make space on the selected volume. |
| `integrity_failed` | `field` identifies the affected asset | Retry a failed transfer. Repair an existing conflicting shared file with the cache manager. |
| `not_found` | `resource: "originals_required"` | Download or import the originals before making a new conversion. |

### Model readiness and ownership

Model summaries and capabilities can carry an optional `license` message.
Display the notice even when the model is absent. Both Qwen-Image-2.1 models carry
the agreement name, research and evaluation restriction and pinned link.
Earlier model entries omit the field. Strict readers upgrading from
before 0.4.0 should refresh
`capabilities`, `server-hello`, `ipc-response`, `model-download-result` and
`model-operation-event` for this field. The formats have not changed since 0.4.0.
Turbo appears as its own model and revision.

Read the desired `installed_precisions` row for each pin. Its `state`
shows readiness and its optional `source` is `engine_store` or
`hugging_face_cache`. A row in `available` or `resident` state can serve
that precision subject to admission. The top-level state summarizes all
modes. An absent row means the mode is unavailable. An incomplete or
corrupt cache with no installed rows yields `error` in inventory and a structured failure
on inspection. Removing the entire snapshot yields `absent`.

| Field | Meaning |
| --- | --- |
| Model `store_bytes` | Committed private assets, including originals or retained runtime files. Also optional in capabilities. |
| Model `cache_bytes` | Optional logical size of the selected verified shared snapshot. Zero when no cache source is selected. |
| Precision `store_bytes` | Bytes owned by this conversion. Zero for shared BF16. |
| `original_bytes`, `partial_bytes` | Private originals and separately reported staging, respectively. |

#### Distinguishing missing and incomplete cache inputs

Use `reply.models[]` from `model list --json` or `models[]` from
`capabilities --json` for the pinned `model` and `revision`. Suggested
client messages when no usable precision is present follow.

| Signal | Suggested message |
| --- | --- |
| `state: "absent"` | “No pinned snapshot found.” |
| `state: "error"` with no installed rows and a cache verification failure | “The cached snapshot is incomplete or could not be verified.” |
| `state: "error"` with only retired private rows | “Retired precision. Cannot generate.” Inspect BF16 separately. |
| Inspection fails with `code: "integrity_failed"` and `context.field` | “Check this file in the Hugging Face cache.” Show the field and the returned `message`. |
| Inspection fails with `permission_denied`, `unsafe_path` or `execution_failed` | “The Engine could not read the cached model.” Show the returned `message`. |

For details use `model inspect MODEL --revision SHA --json`. A missing
required file in an existing snapshot produces, for example,
`model_index.json: required file is missing`. A missing snapshot returns
a successful inspection with `reply.model.state: "absent"`. Use structured
fields for decisions and display diagnostics verbatim. Never infer absence
from zero inventory `cache_bytes` or infer shared partials from
`partial_bytes`. The latter counts only private staging.

For a missing BF16 row, `model download MODEL --precision bf16 --plan --json`
can quantify reusable files. Request this on demand with the daemon's
cache configuration. It is offline but may hash large files. Positive
plan `cache_bytes` with positive `original_bytes_needed` means “Some files
are cached. More verified files are required.” Each `files[]` entry has
`file`, `size_bytes`, `cache_bytes`, `staged_bytes` and `transfer_bytes`.
A reusable file has `cache_bytes == size_bytes`. Report `transfer_bytes`
as the proposed network amount only for supported online models.
For FLUX 3 and both Qwen-Image-2.1 models, `supported: false` on a BF16 plan means
“Supply the complete authorized snapshot locally.” The Engine never
downloads these pins.

Plan counts can include loose repository blobs for FLUX.2 and Z-Image.
They cannot establish readiness or distinguish all missing links from
missing snapshots. In ambiguous cases show “BF16 unavailable.” A zero-byte
plan alone does not establish that the cache is empty.

A verified Engine BF16 conversion takes precedence over the shared BF16
snapshot. Capabilities, `model list` and `model inspect` report earlier U8
and U4 versions in `installed_precisions`, including versions in the
legacy `converted/` slot.
The Engine leaves them in place until explicit removal. Their
`store_bytes` count the logical bytes in the private conversion
directory, including its manifest. A retired row looks like this:

```json
{"precision":"u8","profile":"optimized","state":"error","store_bytes":128,"source":"engine_store"}
```

Show “Retired precision. Cannot generate.” for an Engine-store
`u8` or `u4` row in state `error`. The model-level state is `error`
if only retired versions remain, and follows BF16 when that row is ready.
If inspection succeeds with a retired row, use the row to explain
retirement rather than inferring a cache error from the model-level state.
Inspection shows the BF16 manifest when BF16 is available and can otherwise
return the old conversion manifest. Capabilities report the same retired
inventory rows as list and inspect. The `profiles` and `precision` arrays
describe `reference` and BF16, and the model-level `admissible_max_square`
comes from BF16. Retired rows omit `admissible_max_square`. Generation
results report enabled FLUX 3 acceleration as
`accelerated_fp32_products: true` or `split_bf16_products: true` in effective optimizations.

IPC, CLI document, discovery and model manifest schemas remain at
revision 1. Strict 0.4.0 readers accept the retired row's existing
`error` state. The `optimized` profile, U8/U4 values and grouped quantization metadata
remain valid in older manifests, results and evidence. See [ADR 0035](../docs/adr/0035-full-models-only.md).

A socket hello only recognizes previously verified identities within
the handshake deadline. Send `model_list` or `model_inspect` to verify
new assets and reconnect to read refreshed capabilities. The CLI
`capabilities` command performs this sequence. Generation can also
trigger first verification. Strict revision 1 readers should refresh
`capabilities`, `server-hello`, `ipc-response`, `model-download-result`
and `model-operation-event`. Older responses can omit the new fields.
See [ADR 0031](../docs/adr/0031-hugging-face-cache.md).

`model remove MODEL --revision SHA` removes only Engine files. Target
one subset with `--precision PRECISION`, `--originals` or `--partial`.
Use `--precision u8` or `--precision u4` to remove a retired private
version while preserving the other installed versions. Originals-only
removal retains the runtime assets used by conversions.
A cache-backed model stays available. Logical bytes can exceed freed
space when clones share blocks.

See the [plan fixtures](fixtures/model-download-plan.json),
[download result fixtures](fixtures/model-download-result.json),
[event fixtures](fixtures/model-operation-event.json) and
[structured error fixtures](fixtures/structured-error.json).

## Image dimensions

Validate width and height independently against their inclusive bounds
and multiples. When a model advertises a non-null `max_image_area`, also
require `width × height <= max_image_area`. This geometry limit applies across
precisions. The model's `admissible_max_square` estimates the largest square
side in pixels that fits the current memory budget with the longest prompt,
even before you download the model. Zero means no supported size fits.
The daemon checks the requested rectangle itself.

Both Qwen-Image-2.1 models require multiples of 32. Omit `steps` or send
the sole advertised count (8 for Qwen Turbo, 40 for Qwen base, 16 for
FLUX 3). Omit `guidance`. Qwen's
`max_prompt_tokens` of 8,205 counts the whole rendering. Refusals report
the retained count after removing the 14 system rows.
