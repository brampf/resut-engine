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
