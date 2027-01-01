# 0001 Local IPC and CLI output

Requirements API-001–009, RUN-002/003.

The CLI is canonical. IPC revision 1 uses a stream Unix domain socket. Each
frame is a four-byte unsigned big-endian payload length followed by exactly that
many bytes of UTF-8 JSON. Frame lengths exclude the prefix. A JSON document has
one object, unique member names, and no BOM. Socket framing carries no newline
separator. The decoder rejects a zero or excessive length before allocation,
and treats a partial frame as a broken connection. The socket is local. The
optional HTTP adapter is deferred.

The client sends a [hello][client] before sending a command. Normally the [server hello][server]
includes capabilities and either the selected IPC revision or an incompatibility error.
A malformed hello or a full server can instead produce an [error response][response]
without capabilities as the first frame. On either error, the connection closes.
A client sends one [request][request] on a compatible connection and half-closes its write
side after transmitting it. The daemon sends one [response][response] or a
sequence of event responses. A connection carrying a maintenance lease remains
open for the lease lifetime and the client keeps its write side open. Pipelines
and concurrent RPCs use multiple connections.

Machine stdout uses one UTF-8 JSON document with a trailing LF, or compact
JSONL with one event object per LF. Diagnostics go to stderr. Before a stream
starts, command errors emit the structured error document. Once the first
event is sent, stdout contains events exclusively. It ends with a result event
for normal completion, cancellation or failure. Broken transport may truncate
the stream. A consumer reconnects with the known job ID using `resut job wait`
or `status` for the durable state.

| Command family in machine mode | Successful stdout |
| --- | --- |
| `--version --json`, `capabilities --json` | Build identity, capabilities respectively |
| `prompt count --model MODEL --revision SHA --json` | [Prompt count](../../schemas/v1/prompt-count.schema.json). The description comes on standard input, because other processes can see arguments. Needs no running service |
| `generate --request FILE --detach --json` | Submission acknowledgement with job ID |
| `generate --request FILE --json`, `job wait ID --json` | Terminal generation result |
| `generate --request FILE --events jsonl`, `job wait ID --events jsonl` | Job event objects |
| `start\|stop\|status --json` | Daemon status, including CLI-synthesized `stopped` status using the invoking build identity |
| `maintenance` commands and `measurement lock` with `--json` | Daemon status |
| `model download --json` | Download plan with `--plan`, otherwise a download result |
| Other `model` commands, `hardware`, `job list\|status\|cancel`, `artifact` with `--json` | IPC response with the matching reply |

`--detach` and `--events jsonl` are mutually exclusive. Model inspect, convert, import and remove
require a model ID and `--revision`. Download takes a model ID or URL and rejects `--revision`.
A URL may name the pinned revision. With no revision or with `main`, the catalog supplies it.
Import takes `--directory`. List operations take `--limit` and optional opaque `--cursor`.
Artifact inspect/export take an artifact ID, with `--directory` for export.
Maintenance exposes `status`, `drain`, `resume`, `lock`, and `health`.
The accompanying IPC schema lists command arguments and reply shapes.

| Exit | Stable codes or outcome |
| --- | --- |
| 0 | Completed success, or acknowledgement when the invoked operation only submits or requests work |
| 2 | `invalid_input`, `unsafe_path` |
| 3 | `unsupported_field`, `unsupported_capability`, `incompatible_version` |
| 4 | `unavailable`, `not_found`, `permission_denied` |
| 5 | `execution_failed`, `integrity_failed`, `deadline_exceeded` |
| 6 | `cancelled`, `interrupted` |
| 7 | `queue_full`, `resource_refused`, `size_limit_exceeded` |

For command errors, `retryable` describes whether repeating the operation can
succeed after recovery. It does not certify that automatic resubmission is
safe, especially after a disconnected submission acknowledgement. User-facing
messages can change across patches. Clients branch on the stable code and
structured context. Future unavailable telemetry results use
`unsupported_capability` or omit optional measurements. Essential events remain
available in every build.

[client]: ../../schemas/v1/client-hello.schema.json
[server]: ../../schemas/v1/server-hello.schema.json
[request]: ../../schemas/v1/ipc-request.schema.json
[response]: ../../schemas/v1/ipc-response.schema.json
