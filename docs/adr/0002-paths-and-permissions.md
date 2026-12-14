# 0002 Local paths, authorization and permissions

Requirements API-001/006/007/009, DAT-004, MCP-003/005, NFR-005, REL-013.

Use `~/Library/Application Support/de.brampf.resut.engine/` for persistent
per-user data and settings. Managed versions live below `versions/<SemVer>/<variant>/`
with binaries and their resources together. Managed launchers can follow a
`current` link switched atomically within the managed root. Explicit external
CLI paths remain supported and unmanaged. Shared model, evidence and settings
directories live outside version directories. Activation, verified migration
and rollback remain subject to the release lifecycle gate.

Use the macOS per-user temporary directory returned by
`confstr(_CS_DARWIN_USER_TEMP_DIR)`, with a direct child
`de.brampf.resut.engine` and socket basename `s`. Canonicalize the OS-provided
base and check the full pathname actually fits `sockaddr_un.sun_path` including
the terminator. A bad or overlong location is actionable and fails closed.
Reserve the directory at mode 0700 and the socket, daemon lock and private
data files at 0600. Validate ownership and type before use, reject symlinks
for Engine-owned socket/lock paths, and authenticate the effective UID on
both sides of the socket using peer credentials. Transient state stays under
the user's UID. There is no shared socket or remote listener.

Request and CLI filesystem arguments are UTF-8 absolute paths. Treat each as
one literal argument or value. Never expand shell syntax, use a shell, or
infer authorization from path spelling. Daemon file operations are restricted
to configured model import/export roots, Engine-managed private data, or
explicitly configured user output roots. CLI request-file parsing is a local
user action. Model path inputs identify data files; the Engine never runs
model-supplied code and only explicit acquisition can use the network.

For managed or exported artifact access, resolve relative paths beneath an
authorized directory handle using no-follow checks through every component,
including final opens and temporary-file creation. Reject traversal, escapes,
symlinks, special files and untrusted roots. Check actual ownership where the
Engine is the owner, and check regular-file type after open. Use descriptor-
relative operations and exclusive temporary files so a rename or symlink swap
cannot bypass the checks. Artifact IDs resolve only through authorized
committed indexes. MCP takes configured evidence roots and logical artifact
IDs and never accepts arbitrary file opens through its tool calls.

Exports use exclusive creation with no overwrite of existing user files.
Default exchange bundles omit prompt and diagnostics contents, credentials and
absolute private paths. Error context carries field pointers and logical IDs.
A shell metacharacter in an otherwise authorized path is literal. Filesystem
authorization and process behavior will be exercised when their callers exist.

## Artifact export authorization (E3)

For `artifact_export`, the absolute `directory` in the request configures
one output root for that request. The daemon opens each component from
the filesystem root with directory and no-follow flags, rejects dot
components and checks the final directory descriptor's UID against the
effective UID established by socket authentication. The directory must
already exist. The daemon uses the verified descriptor for all writes,
even if the original pathname is renamed during the operation.

The daemon opens the PNG through the committed artifact index and checks
its recorded size and SHA-256. It copies into an exclusively created
mode 0600 file in a private staging directory on the destination
filesystem. A staging directory with an inherited ACL is refused. The
daemon syncs the file and verifies its size and SHA-256 by reading it back
before publishing it with a descriptor-relative, no-replace rename.
The destination filesystem must support that operation. The daemon
syncs the destination directory after publication. A crash before
publication can leave a hidden staging directory. A failure syncing the
destination or a lost reply after publication can leave a complete file.
A retry always refuses an existing target.

The revision 1 reply is `artifact_export` with the original artifact
metadata and a `path` relative to the supplied directory, named
`<artifact-id>.png` for current managed PNG artifacts. Errors use the
published codes. Destination errors carry `context.field` set to
`/command/directory` and the stable reason in `context.resource`.
Unknown or corrupt artifact errors carry the artifact ID as the resource.
An existing target is `invalid_input` with resource `export_target_exists`.
The request, reply and error schemas stay at revision 1.

## Managed release layout (E2)

Use the existing per-user data root with the following Engine-owned paths.

| Relative path | Contract |
| --- | --- |
| `versions/<SemVer>/<variant>/` | Immutable verified archive payload, including matching sibling binaries and resources |
| `current` | Relative symlink to one complete version directory, changed by atomic rename on the same filesystem |
| `current/bin/resut` | Stable managed CLI path. MCP clients use `current/bin/resut-mcp` when the selected variant supplies it |
| `receipts/<SemVer>/<variant>/` | Verified manifest, signature and local installation record for recovery |
| `release-policy.json` | Local policy and accepted version/sequence checkpoint |
| `activation/` | Exclusive installer transaction directory, including previous and proposed link targets for recovery |

Staging, versions, receipts and the active pointer are user-owned. Create
private directories, fail on unexpected file types or symlinks, and never
overwrite a version directory. Use one managed transaction lock for install,
switch, rollback or removal. Clients using a managed launcher defer commands
during an activation transaction. Direct version-specific CLI paths remain
usable with a deliberately selected runtime root. Every managed client uses
one dedicated managed endpoint, distinct from the ordinary default endpoint
and from user-configured external endpoints. Set `RESUT_RUNTIME_ROOT`
for managed calls to the Engine-owned `de.brampf.resut.engine.managed`
directory in the canonical per-user temporary directory, subject to the
socket length bound. Keep endpoint configuration consistent between the
installer, CLI and daemon. External CLI paths and processes stay unmanaged.

Inspect the verified current daemon identity before requesting drain. A
measurement lease defers the operation. Drain closes admission, then wait
until the active slot and queue are empty. Acquire the daemon's idle
maintenance lease before activation. Stop requests are deferred by that
lease. Under the continuing installer lock, release and reap the old lease
holder while the old daemon stays drained, then stop the old daemon and
confirm it is stopped before switching `current`. Start through the new
path, check the CLI identity and authenticated daemon health against the
signed digests and revisions, commit the checkpoint, then release the
installer lock. A managed client must never reuse the old CLI or MCP
process after the switch. Close managed MCP sessions before changing
versions. If a distinct or unrecognized daemon responds, stop the transaction
and leave that process alone.

Retain the previous verified version and receipt. After a failed activation
restore its link and health under the same installer lock, or leave
activation closed for explicit recovery. A process crash releases its
daemon lease. A remaining transaction directory prevents cooperating
launchers from continuing. Recover under exclusive ownership using the
saved link targets, the actual current pointer, receipt and authenticated
daemon status. Restore the last healthy version if the candidate did not
become healthy. Preserve the highest accepted version and sequence. A
local rollback is an explicit switch to a retained, previously verified
installation within a known compatible data/schema boundary. No E2 data
migration is introduced. Defer a cross-schema rollback unless a reviewed
reversible migration and backup restore have been qualified. Model cache,
job evidence, settings and the release checkpoint stay outside the version
tree. Uninstall removes only known managed binaries and launch paths.
