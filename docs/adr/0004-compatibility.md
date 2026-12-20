# 0004 Engine SemVer and interface revisions

Requirements API-004, MCP-005, DAT-003, REL-002/003.

| Engine series | CLI machine contract | IPC | External evidence | MCP tool contract |
| --- | --- | --- | --- | --- |
| 0.1.x foundation | 1 | 1 | 1 | 1 for builds that expose MCP tools |
| G7a candidate | 1 | 1 | 1, 2 | — |

Effective support comes from the running build's capability advertisement.
Engine source releases carry their schemas, fixture labels and supported
revisions with the Engine SemVer. Schema
identifiers are stable per revision. Contracts are distributable as files
without requiring a checkout, Rust library or client repository.

A consumer pins an Engine SemVer range in its own deployment and an inclusive
revision range per interface it consumes. For the CLI, inspect
`resut --version --json` and `resut capabilities --json` before submitting work.
The persistent daemon reports its own running build identity and actual
features in capabilities. Discovery revision 1 is the bootstrap document.
For a direct socket connection, the hello declares an IPC range. Select the
highest common supported revision; disjoint or inverted intervals never
negotiate a session. An inverted interval is an invalid input. A compatible
range still requires the advertised model revision, task, profile, parameter
limits and features. Unknown request revisions return `incompatible_version`
before parsing version-specific fields. Unknown keys within a supported
closed request shape return `unsupported_field`; known capabilities that
are not enabled return `unsupported_capability`. Invalid types or omitted
required fields return `invalid_input`.

Before 1.0, bump the Engine minor for any breaking public change and include
migration instructions. Bump patch for compatible fixes. Use normal public
SemVer rules after 1.0. Closed shapes and enumerations make new members or
values breaking where older readers would reject them. Introduce a new
interface revision for an incompatible wire or persisted format. Retain the
previous schema and fixtures alongside any still-supported revision.
Compatibility tables and a changelog accompany contract changes. Evidence
readers dispatch from the declared revision and reject unrecognized revisions
as unsupported before interpreting their body. Revisions are discriminators
inside one Engine release.

For the unpublished G7a contracts, the user approved the optional
`admissible_max_square` and `measurement_lease` fields and the
`measurement_lock` command within revision 1 on 2026-12-08.
Clients refresh their schema copies.

## Source builds

The first source release advertises CLI 1, IPC 1 and discovery 1.
Evidence and MCP revisions come from their own contracts. Clients configure
an explicit CLI path and negotiate against the build running at that endpoint.
[Source-release policy](0024-source-releases.md).

## P4 pixel limit before first publication

As with G7a, the approved addition applies to the unpublished revision 1
contracts. A model can advertise an optional positive `max_image_area` in
capabilities, including the copy in the server hello. Absent or null
means no separate area bound is advertised. Readers that ignore unknown
members continue to decode both forms. The pre-P4 schemas and generated
strict decoders reject the additional property under [ADR 0006](0006-schema-conformance.md).
Refresh both schema copies and use matching CLI and daemon builds.
An optional field alone would not preserve a published closed contract.

## N4 long prompts before first publication

[ADR 0029](0029-flux3-prompt-length.md) extends the unpublished
revision 1 contracts. The CLI, IPC and discovery revisions stay at 1.
Both evidence revisions are unchanged.

| Revision 1 documents | Change | Reader action |
| --- | --- | --- |
| Capabilities, server hello | Optional positive `max_prompt_tokens` per model, including rendering delimiters | Accept omission or null for models without an advertised token limit |
| Generation request, IPC request and response, job snapshot, model download result and operation event | Shared `Prompt` maximum grows from 16,384 to 65,536 Unicode scalars | Accept the wider field wherever the request type occurs, including nested snapshots |

Existing requests remain valid. Old strict readers can reject the
additional discovery field or longer stored prompts. Refresh schema
copies and generated readers and use matching CLI and daemon builds
before submitting long prompts. The encoded frame bounds still apply.
