# 0003 Wire limits, queue bounds and deadlines

Requirements API-006–008, RUN-002/003, NFR-005.

| Bound | Revision 1 |
| --- | --- |
| Client hello and command frames | 65,536 bytes each |
| Server hello and ordinary response frames | 1,048,576 bytes each |
| Event frames, including the IPC event envelope | 65,536 bytes each |
| Standalone CLI request JSON or JSONL event payload | 65,536 bytes, including any surrounding CLI file whitespace or excluding the JSONL line terminator, respectively |
| Persisted external evidence manifest | 16 MiB |
| Default connections | 32 per daemon |
| Default generation queue | 16 waiting jobs plus one active slot |
| Default list page | 25 records, maximum 100, further shortened if the response would exceed its byte limit |

Byte bounds apply to encoded UTF-8, before parsing or allocation from a peer
length. Optional telemetry must fit the response budget or be omitted, with
essential result fields and warnings preserved. Output metadata must fit the
applicable terminal event budget. Large traces and images use artifact IDs
and authorized exports. The format allows 65,536 Unicode scalars (individual text values).
FLUX.2 klein and Z-Image reject prompts above 16,384 scalars. A token is a word or part of one.
FLUX.2 klein and Z-Image use only the first 512 tokens, roughly 350 to 400 English words.
The model's template counts toward the limit. The Engine ignores the rest and adds the warning `prompt_truncated` to the result.
FLUX 3 rejects prompts above 8,192 tokens and Qwen above 8,191.
Typed field limits are in the schemas. The daemon checks the actual
IPC envelope length as well as the request document length. Queue or connection
saturation refuses new work. When a structured response is possible, report
`queue_full` for a full waiting queue or `resource_refused` for a connection
limit. A trusted connection with an oversized document receives
`size_limit_exceeded` if a response is possible, then closes.

Serialize admission and persist the job before acknowledging. FIFO is the
persisted admission sequence, independent of OS arrival timing. One job
owns execution. Model mutations share the execution exclusion boundary.
New model work or generation during drain is refused with `unavailable`.
Settings may lower connection/queue bounds. Advertise effective limits.

| Clock or budget | Default and action |
| --- | --- |
| Negotiation | 5 s total from connect/accept, then close |
| Read/write of one frame | 5 s total after frame transfer begins, then close; no idle read timeout while watching a job |
| Ordinary RPC | 30 s; long operations use asynchronous job submission where supported, or explicitly documented operation-specific waits for model operations |
| Daemon startup | 30 s to become available, then report unavailable |
| Queued job | 60 min from durable admission, then fail with `deadline_exceeded` if it has not started |
| Running job | 30 min from first execution, then stop at a safe boundary and fail with `deadline_exceeded` |
| Maintenance drain | Switch to draining and return status immediately |
| Stop | Wait up to 60 s for work to finish. On timeout, return `deadline_exceeded` and keep draining |
| Job wait/event stream | Bounded by job lifecycle; interruption of a watcher detaches the watcher immediately |

Durations use a monotonic clock. The timeout for an executing request cannot
preempt an in-flight GPU dispatch. An ordinary RPC timeout does not imply
its mutation failed to commit. A disconnect never cancels admitted work,
with or without `--detach`. Slow subscribers have at most 16 pending events
per connection and are disconnected on overflow. They can query the persisted
job and resume observing current state through a new connection. Model operations have a 30-minute deadline for local work.
Each network transfer suspends that deadline. A fresh 30 minutes begins when the attempt ends.
Partial work remains uncommitted. No timeout authorizes killing another process or deleting committed data.
