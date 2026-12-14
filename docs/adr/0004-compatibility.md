# 0004 Engine SemVer and interface revisions

Requirements API-004, MCP-005, DAT-003, REL-002/003.

| Engine series | CLI machine contract | IPC | External evidence | MCP tool contract |
| --- | --- | --- | --- | --- |
| 0.1.x foundation | 1 | 1 | 1 | 1 for builds that expose MCP tools |
| G7a candidate | 1 | 1 | 1, 2 | — |

This table identifies the G4 contract baseline. Effective support comes from
the running build's capability advertisement. This milestone has no
installable binary release. Subsequent Engine releases carry their schemas,
fixture labels and supported revisions with the Engine SemVer. Schema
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

## Release metadata

E2 adds release manifest revision 1 and publisher pin revision 1 alongside
the existing revision 1 documents. Engine 0.1.x packages staged by E2
advertise CLI 1, IPC 1 and discovery 1. See [the release contract](0021-release-manifest-and-trust.md)
for independent verification, selection and the build matrix. Evidence
and MCP interface revisions continue to come from their own contracts.
