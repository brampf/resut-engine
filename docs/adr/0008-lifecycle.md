# 0008 Job, model and daemon lifecycle

Requirements RUN-002/003, API-005/007/008, DAT-001/003, REL-014.

Transition schemas describe changes, so an observation of the same state is
a snapshot rather than a transition. A new accepted job starts queued.
Queued work can start, fail admission-time execution checks or queue-expire,
be cancelled immediately, or become interrupted on daemon recovery. For a
running job an explicit cancellation moves to cancelling. At a safe
boundary it becomes cancelled; a crash before that boundary interrupts it.
A running job otherwise becomes succeeded, failed or interrupted. All four
terminal job states are immutable. Never replay orphaned nonterminal jobs
after restart. Commit the terminal record before sending a terminal event.
On success, all listed outputs are finalized and their provenance has been
recorded before the durable terminal transition.

Each event stream starts with the job's queued event for a fresh accepted job.
The first sequence number is zero. Emitted events for a given job have
strictly increasing sequence numbers. Progress reports an indeterminate
stage or completed/total steps, with completed at most total.
A terminal transition is followed by the result event, which ends normal
streaming. Status or wait on an existing job can start at its current
available record or later observations. Sequence values identify events
within a job, and are not an event replay guarantee. Live subscribers and
stored snapshots share the same job ID and outcome.

A model becomes available only after validated assets commit. Loading
starts from available, becomes resident, returns to available on orderly
abort, or enters error. Resident resources unload through unloading. Errors
can be repaired to available after validation or cleared to absent by
removal. Mutations never race with generation. A fresh daemon reconstructs
availability from the committed model store; runtime residency is scoped
to one daemon epoch.

Only `resut start` starts the daemon. A daemon holds an exclusive kernel
file lock behind the per-user endpoint for its lifetime. Before replacing
a stale socket, the starter must have the lock, verify endpoint ownership
and type, and confirm no trusted peer is listening. Keep the lock inode
stable, including across restart. A second starter either observes the
ready daemon, waits for startup or gets unavailable. It never signals
a PID taken from a lockfile. The CLI launches the matching daemon
executable directly from its chosen build.

## Maintenance and measurement leases

`resut maintenance drain --json` closes admission and lets queued and
active work finish. `resut maintenance resume --json` reopens admission
when there is no lease or pending shutdown. A maintenance client acquires
`resut maintenance lock --json` when the queue is empty and no job is
active. This idle lease closes job admission and reserves activation for
its holder. An occupied daemon returns retryable `unavailable`. Use
`resut maintenance health --json` to query the authenticated peer and its
build identity. `maintenance status` and `status` expose the same live
lifecycle state.

`resut measurement lock HOLDER --ttl-seconds N --json` acquires an
exclusive coordination lease while the daemon is ready. Job submission
and processing continue. The holder is an identifier supplied by the
measurement harness. The TTL is an integer from 1 to 3600 seconds. Both
leases defer a competing lifecycle lock, drain, resume and stop with
retryable `unavailable`. The endpoint's `measurement.lock` protects the
measurement lease. Since [E4](0025-model-management.md), offline store
mutations reserve the stopped endpoint through `daemon.lock`, including
for alternate stores invoked against the same runtime root. The
daemon's independent model-store read lock also protects the serving
store against mutations from other endpoints.

Both CLI lock commands print one successful status JSON line and stay
running to own the lease. A harness keeps the process alive while it
runs jobs through other connections. Terminate and reap the holder
process to release early. Process exit, socket disconnect or measurement
expiry releases ownership automatically. Measurement expiry uses elapsed
monotonic time. The status includes `maintenance_locked` for the idle
lease and, when held, `measurement_lease` with `holder`,
`acquired_unix_ms` and `expires_unix_ms` for the measurement lease.

A socket client negotiates IPC 1 and sends one framed
`maintenance_lock` or `measurement_lock` command. The measurement
command has `holder` and `ttl_seconds` fields. On grant the server sends
a `daemon` reply with current status. Keep both sides of that connection
open without sending more frames. Closing the client write side releases
the lease. The server closes the connection when the lease expires.
An idle maintenance lease consumes one normal connection slot. After the
measurement lease is granted, its socket is counted separately so the
ordinary connection limit still applies to jobs and status requests.
Maintenance clients sharing the endpoint can acquire the idle lease for
maintenance requiring exclusive access and defer if acquisition fails.

`stop` drains, transitions to stopping once idle, then releases resources.
Stop never kills a busy daemon, including after a deadline. An unexpected
exit from any live phase returns the observed process state to stopped.
Restart reconciles durable records before becoming ready.
