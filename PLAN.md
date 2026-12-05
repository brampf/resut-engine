# PLAN — Resut Engine

Requirements: [docs/requirements/Resut_Engine_Requirements.md](docs/requirements/Resut_Engine_Requirements.md).
Roles and review flow: [AGENTS.md](AGENTS.md). Development (G4 onward) does not start
until these feasibility gates are reported and the user approves continuing.

Status values: `todo` · `in-progress` · `review` (candidate named, Claude reviews) ·
`needs-user` (decision pending) · `done` · `blocked` (reason).

## G0 — Clean-room process and licensing

- **Status:** done (approved by the user 2026-12-05; Claude review: approve, no blocking findings) · **Role:** Codex research session
- **Outcome:** an approved, written provenance workflow and license inventory that
  later sessions follow.
- **Deliver:** `docs/provenance/clean-room-process.md` (roles, permitted inputs per role,
  isolation rules, handoff format and hashing, exposure handling), `docs/provenance/sessions.md`
  (session register, start with this session), `docs/provenance/license-inventory.md`
  (MLX, mlx-rs, safetensors, rmcp and other candidate crates; FLUX.2 Klein 4B and
  Z-Image-Turbo with every component — text encoder, tokenizer, transformer, VAE — at the
  revision you inspect, license text and any usage restrictions; redistribution
  consequences for release binaries), and the local research-workspace location
  (outside all repositories) with what may and may not leave it.
- **Acceptance:** each model component has a recorded license and source revision;
  unresolved rights questions are listed as open; status set to `needs-user` for approval.
- **Stop:** do not download weights in G0; metadata and license files only.
- **Result:** [G0 findings](docs/validation/G0-clean-room-licensing.md), handoff hashes in
  [sessions.md](docs/provenance/sessions.md). Follow-ups carried forward: reconcile the
  license inventory with the dependencies G1 actually selects; add the G3 reference stack
  (Diffusers, Transformers, PyTorch) to the inventory; back up `research/` outside Git.

## G1 — MLX Rust backend on the reference Mac

- **Status:** review · **Role:** Codex implementation session · **Branch:** `spike/g1`
- **Outcome:** a go/no-go on Rust + MLX (mlx-rs or minimal FFI to MLX's C API) for the
  Engine runtime.
- **Do:** in `drafts/g1-mlx/` (never a production dependency) demonstrate on this Mac:
  native arm64 build; BF16 tensors and matmul; scaled-dot-product attention; RMS/LayerNorm;
  RoPE-style ops; deterministic random normal noise with a fixed key, serialized and
  reloaded; Safetensors loading of a small synthetic file into MLX arrays without copies
  where possible; explicit evaluation/synchronization and timing at sync boundaries
  (RUN-006); MLX memory counters (active / peak / cache) and resetting peak; releasing
  memory; error behavior on an oversize allocation request. Note every binding gap and
  FFI safety concern.
- **Deliver:** `docs/validation/G1-mlx-feasibility.md` with versions (macOS, Xcode, Rust,
  MLX, binding), commands, observed outputs and a recommendation; tests for the spike
  code that run with `cargo test` in the draft.
- **Acceptance:** every bullet above is either demonstrated with evidence or recorded as a
  gap with the smallest proposed remedy. No Python anywhere in the Engine path.
- **Candidate:** `008cb071db153317cc7510dc74f16d4eb1be1e1b` on
  `spike/g1` in the primary checkout.
- **Evidence:** [G1 findings](docs/validation/G1-mlx-feasibility.md). The native
  arm64 CPU tier, formatting, and Clippy with and without Metal passed. Both
  opt-in Metal tests passed on the unsandboxed M5 Pro. CPU-stream Safetensors
  loading needs one destination buffer. The measured GPU consumer used no
  additional payload-sized MLX allocation. Single-buffer oversize rejection
  returned a synchronous error and the same stream ran a subsequent matmul.
- **Limits:** synthetic tensors, one host and one Metal build mode.
  Allocator counters do not measure transfer traffic or prove general
  memory-pressure recovery.
- **Next:** Claude independently reviews the candidate against G1 acceptance.
- **Stop:** do not start the model pipeline or Cargo workspace for production.

## G3 — Reference artifacts and proposed thresholds

- **Status:** in-progress · **Role:** Codex research session ·
  **Branch:** `spike/g3`
- **Outcome:** sanitized, independently runnable reference fixtures for both models and a
  proposed tolerance file, following [the verification strategy](docs/validation/verification-strategy.md).
- **Do:** pin immutable revisions of both model repos; build an isolated Python oracle in
  `tools/oracle/` (venv under `build/`) that runs the pinned independent reference as a
  black box; for a small fixed prompt set record token IDs, serialized noise, timestep/
  sigma schedules, guidance semantics, dtypes, and fingerprints of text-encoder output,
  denoiser output at chosen steps, scheduler update and VAE decode; repeat runs and an
  FP32 witness to measure self-variation and the BF16 baseline. Write sanitized
  functional/mathematical specs per model in `docs/specs/` (no code, no source excerpts).
- **Deliver:** `docs/specs/flux2-klein-4b.md`, `docs/specs/z-image-turbo.md`,
  `tests/fixtures/reference/` (small), full tensors in `artifacts/reference/` with a
  manifest, `docs/validation/tolerances-proposed.toml`, `docs/validation/G3-reference.md`.
- **Acceptance:** fixtures regenerate deterministically from the documented command;
  exact stages are identical across repeat runs; specs pass Claude's sanitization review;
  tolerances set to `needs-user` for freezing.
- **Inputs allowed:** model cards, configs, papers, public docs, black-box runs of the
  reference; reading reference source is permitted for this research role only and is
  recorded in `docs/provenance/sessions.md`.

## Next after the gates

G4 (CLI/IPC/job/evidence contracts) and the first BF16 pipeline (G5) are planned after the
user reviews G0–G3 results.
