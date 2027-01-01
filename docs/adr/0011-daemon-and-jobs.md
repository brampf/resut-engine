# 0011 Daemon and jobs

Requirements RUN-001/002/003/007, API-001/002/006/007/008, DAT-001, OBS-009.

- `resut start` launches the `resutd` next to it. The daemon locks its endpoint and its data folder
  and accepts only processes of the same user. It replaces an old socket only while it holds the lock
  and nothing answers there. `RESUT_RUNTIME_ROOT` selects another endpoint.
- **One worker** draws one picture at a time, in order of admission. Commands talk to it through a
  queue with a fixed size.
- The model files are checked before each load. FLUX.2 klein and Z-Image stay loaded for the next
  job. FLUX 3 and Qwen load each part when they need it.
- Requests, settings, memory plans and results are stored in SQLite. A job counts as successful only
  after its PNG is written, synced and recorded. After a crash, unfinished jobs become `interrupted`
  and are never repeated on their own.
- Cancel, deadline and memory pressure are checked between GPU submissions. Work that is already on
  the GPU finishes first. `stop` closes admission and finishes accepted jobs.
- A client that disconnects only stops watching. Its job continues. Event numbers order the
  observations. They are not a log for replay.
- PNG files hold 8-bit RGB. Each channel is clamped to 0–1, multiplied by 255 and rounded to nearest.

[Lifecycle and leases](0008-lifecycle.md) · [Limits](0003-runtime-limits.md)
