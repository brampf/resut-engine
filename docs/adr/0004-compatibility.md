# 0004 Versions and compatibility

Requirements API-004, MCP-005, DAT-003, REL-002/003.

The Engine version follows SemVer. The public formats have their own revision numbers:

| CLI output | Socket protocol | Discovery | Evidence bundle |
| --- | --- | --- | --- |
| 1 | 1 | 1 | 1 and 2 |

**What a client does.** It sets a range of Engine versions it accepts and a range of revisions for
each format it uses. It reads `resut --version --json` and `resut capabilities --json` before it
submits work. On the socket, both sides pick the highest revision they share. If there is none, no
session starts. A matching revision is not enough: the model, its revision, limits and features must
be advertised too.

**Errors.** If the client and service share no socket revision, the error is `incompatible_version`.
A generation request with a revision other than 1 returns the same code and lists the
`supported_revisions`. A wrong type or a missing required field returns `invalid_input`. An unknown field returns `unsupported_field`. A known but unavailable feature
returns `unsupported_capability`.

**Changing a format.** Objects and value lists are closed, so a new field or value breaks strict
readers. Since the formats are published, an incompatible change needs a new revision. The old
schema and its fixtures stay as long as the revision is supported. Before 1.0 a breaking change
raises the minor version and comes with migration notes in the [changelog](../../CHANGELOG.md).

**Old names.** `cargo_lock_sha256` in the build identity holds the SHA-256 of `Package.swift`.
`mcp_tools` is always empty. Both stay so that revision 1 readers keep working.
