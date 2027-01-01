# 0002 Local paths, authorization and permissions

Requirements API-001/006/007/009, DAT-004, MCP-003/005, NFR-005, REL-013.

Use `~/Library/Application Support/de.brampf.resut.engine/` for persistent
per-user data and settings. Source builds live in user-selected directories
with their executables and Metal library together. External clients configure
an explicit path to the CLI. Model, evidence and settings directories stay
outside the checkout and build output by default.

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

## Switching source builds

Stop the running daemon before changing the client's CLI path. Keep each
version's CLI, daemon and Metal library together. Keep the optional MCP
executable with the build that supplied it. The same per-user endpoint and
data root are used by default. See the [source release policy](0024-source-releases.md)
and [README](../install.md#where-your-data-lives) for version and data handling.
