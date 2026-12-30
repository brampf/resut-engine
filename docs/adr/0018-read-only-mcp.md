# 0018 Read-only MCP over stdio

**Superseded for the Swift Engine from 0.7.0 by [ADR 0038](0038-native-swift-engine.md), 2026-12-30.** Rust 0.5.x retains this server.

Requirements MCP-001–006, OBS-001/002/008 and REF-16.

`resut-mcp` is a separately built and launched process. It implements
[MCP 2025-11-25](https://modelcontextprotocol.io/specification/2025-11-25)
with UTF-8 newline-delimited JSON-RPC 2.0, initialize/initialized, ping
and the tools capability. It advertises only that revision. A client
offered an unsupported revision can close stdin. The transport caps
requests at 64 KiB including the newline and recovers at the next
newline after a size violation. The tools accept up to 128 calls per second
per connection. Standard output carries protocol messages
in server mode. EOF shuts down the connection.

Use a small synchronous implementation for this fixed surface. The
existing strict object decoder rejects duplicate keys, and clients
discover five read-only tools with closed input schemas. A general SDK
would add an async runtime and transport/protocol surface for features
this process does not use. The standalone Cargo member reuses
`resut-contracts`, `serde_json`, `rustix` (descriptor-relative file
access) and `sha2` (artifact integrity), with `tempfile` for tests.
All already exist in the workspace lockfile. Neither the CLI nor
the daemon depends on the new member.

## Authorization and publication

The launcher assigns a logical alias to each explicit absolute root.
Use the canonical spelling and user-owned directories with no group
or world write permission. Open the absolute path component by
component from the root directory with no-follow flags, then keep
the authorized directory handle open. All queries resolve logical
entry IDs below that handle with no-follow opens. Reject traversal,
symlinks, non-regular files, multiply-linked files and untrusted
ownership or mode in evidence directories. A renamed root remains
bound to the handle opened at launch. Tool errors contain stable
codes and omit host paths, raw decoder errors and file contents.

For Engine evidence, use a terminal `resut job status ID --json` reply
in `ID/job.json`. Have the exporting process stage it beside the
destination and rename it into place after the CLI succeeds. Export
to a private directory because the CLI reply includes the original
request. The reader validates the revision 1 IPC response and matches
its job ID to the entry. It projects build identity, non-sensitive
request parameters, effective settings, terminal state, recorded
measurements and output metadata. It withholds prompts, paths,
warnings, error messages and compiler flags. A job that predates MCP
can be exported by the same CLI when its retained record is available.
MCP never opens the daemon socket, job database or model store. Atomic
publication lets concurrent readers finish with the old or the new
snapshot. A reader never takes a writer's lock.

For external evidence, authorize either one immutable directory or
a collection of immediate bundle directories. Decode `bundle.json`
using the explicit revision and the G7a contracts. A future revision
returns `unsupported_revision` with its discriminator. Validate
portable paths, unique IDs, case-insensitive collisions, reserved
basenames and manifest self-references before exposing any run data.
Run and metric queries validate the manifest, while output integrity
is checked on the requested artifact page. Verify file type,
ownership, exact byte length and SHA-256 using the authorized
directory handle. Return metadata and integrity state. No file
byte retrieval, resource URI resolution or user-supplied path tool
is available. Bundle fields are producer assertions. Roots must be
authorized for evidence disclosure and the launcher must trust the
producer to keep sensitive strings out of metadata.

## Query semantics

`list_runs` sorts by root alias and entry, and can filter by either
root or producer run ID. External trials share run IDs and preserve
their separate trial and, where present, Engine job IDs. Engine
snapshots use the job ID as the run ID. External trial names are
locators without ordering semantics. Inspect and page using the
returned root and entry. Run cursors resume after the last scanned
entry. A filtered page can be empty with a continuation. A launch
has up to 32 roots. Each run page decodes up to 200 manifests and
caps the result by item count and bytes.

`list_stages` summarizes named stages actually recorded in the
measurements. `list_metrics` pages matching observations in recorded
order. It preserves value, units, source, stage and measurement
method or unavailability reason. A filter with no matching records
explicitly reports unavailable with null value. A measured zero
retains its numeric value. Artifact and metric pages use offsets
within the selected snapshot and filter. Use the same filter while
paging. Immutable exports give a stable traversal, while catalog
entries can be added between calls. Pages accept up to 50 items and
the structured payload is capped at 24 KiB. An oversized individual
record reports a limit error.

Evidence revisions 1 and 2 have neither a request field nor a
standard baseline/treatment or cold/warm marker. Show the recorded
suite revision, build and model identities, environment, trial and
artifact metadata, and report missing inputs explicitly. A report
can correlate by job ID where an Engine snapshot is available. The
reviewer owns any performance interpretation and follow-up
experiment. No inference, profiling, diagnostic sampling or other
write operation is exposed.
