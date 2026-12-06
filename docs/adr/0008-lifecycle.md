# 0008 Job, model and daemon lifecycle

Requirements RUN-002/003, API-005/007/008, DAT-001/003.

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
executable directly from its chosen installation.

`maintenance drain` closes admission and lets queued and active work finish.
`maintenance resume` reopens admission when shutdown is not pending and no
maintenance lease is held. A maintenance lock grants an idle daemon lease
on its connection, stops new work, and releases on connection close. The
lease consumes a connection slot. An occupied daemon reports unavailable
when asked for a lease. An installer defers activation while work or another
owner's lease exists. `stop` drains, transitions to stopping once idle,
then closes and releases resources. `health` checks the peer and build
identity and reports current daemon status. Stop never kills a busy daemon,
including after a deadline. An unexpected exit from any live phase returns
the observed process state to stopped. Restart reconciles durable records
before becoming ready.
