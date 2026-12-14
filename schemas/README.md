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
| Releases | [Release manifest](v1/release-manifest.schema.json), [publisher pin](v1/release-key.schema.json) |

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
- [Release metadata and trust](../docs/adr/0021-release-manifest-and-trust.md) and [signed verification fixtures](fixtures/release/)

To regenerate after an authorized contract change, update the defining
Rust types and regenerate into the applicable revision directory:

```sh
cargo run --locked -p resut-contracts --features schema --example export_schemas -- schemas/v1
cargo run --locked -p resut-contracts --features schema --example export_schemas -- schemas/v2 2
cargo test --locked -p resut-contracts
```
