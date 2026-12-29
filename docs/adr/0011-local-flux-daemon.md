# 0011 Local FLUX daemon and job ownership

Requirements RUN-001/002/003/007, API-001/002/006/007/008, DAT-001,
OBS-009. Implements ADRs 0001–0004 and 0007–0009 for the first public
generation path.

- `resut` launches a sibling `resutd` explicitly. The daemon holds the
  stable per-user endpoint lock and a separate lock on the job data
  root. It authenticates effective UID peers. Socket recovery unlinks
  only a private socket that refuses a connection while the endpoint
  lock is held. An isolated endpoint may be selected with
  `RESUT_RUNTIME_ROOT`, subject to the same mode, ownership and length
  rules. Runtime diagnostics go to the private `daemon.log`.
- One worker owns the MLX pipeline through the typed `resut-flux` service.
  The transport and durable jobs use the shared contract types. IPC handlers serialize durable
  admission, create jobs in FIFO order and communicate with the worker
  through a bounded queue and condition variable. Cache the pinned
  manifest for live discovery. A shared model-store lease spans the
  daemon epoch, so offline store mutations cannot race with generation.
  Full byte verification precedes each load. The worker evaluates the
  lazy CPU weight reads before marking the pipeline resident. Later
  jobs in that epoch reuse the resident pipeline. Offline inspections
  continue to verify the committed store.
- Job requests, effective settings, admission plans and artifact
  references live in the private SQLite revision 1 index. Each job only
  publishes a terminal success after the content-addressed PNG is
  synced and its descriptor is committed. A fresh epoch reconciles all
  nonterminal records as interrupted and collects staging and unreferenced
  PNGs. Identical images share objects. Expired terminal records and then
  the oldest terminal artifact references are eligible for pruning under
  ADR 0007. The Minimal milestone exposes managed PNGs by artifact ID.
- The worker checks cancellation, elapsed deadlines and pressure at
  completion boundaries. Active GPU dispatches finish before
  cancellation or shutdown takes effect. Stop closes admission and
  drains admitted jobs. A client disconnect drops its watcher and has
  no effect on a job. Each watcher has a 16-event channel. Event
  sequence numbers identify observations and are not a replay log.
- Cargo embeds the Git revision, Git dirty state, toolchain, target,
  profile, lockfile SHA-256 and explicit compiler flags. Build identity
  hashes the invoked executable once where needed, on CLI version
  requests and at daemon startup. Jobs retain the daemon identity from
  admission even when read in a later epoch. The CLI and daemon have
  distinct executable digests.
- The RGB8 artifact uses the PNG signature, RGB8 IHDR, unfiltered scanlines
  in one zlib IDAT and IEND. Each channel is clamped to [0,1], multiplied by
  255 and rounded to the nearest byte. The daemon uses the macOS SQLite
  and zlib libraries supplied by the operating system.

The first profile was the pinned FLUX BF16 reference pipeline. It accepted
width and height of 256–2048, divisible by 16, and 1–50 steps (default 4).
[P4](0015-two-model-serving.md#p4-geometry-and-activation-allowance) updates the geometry.
Guidance is fixed at 1.0 and the scheduler ID is `flux2_euler`. Admission
may further restrict image size under its memory budget. Managed
generation does not accept a caller-supplied output directory.
