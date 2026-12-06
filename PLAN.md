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
  [sessions.md](docs/provenance/sessions.md). G3 added the reference stack to the
  [license inventory](docs/provenance/license-inventory.md). Remaining follow-ups:
  reconcile the inventory with the dependencies G1 actually selects and back up
  `research/` outside Git.

## G1 — MLX Rust backend on the reference Mac

- **Status:** done (Claude review 2026-12-05: approve, no blocking findings; merged to `main`) · **Role:** Codex implementation session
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
- **Review:** candidate `008cb07` (+ status commit `a621938`). Reviewer re-ran the CPU tier
  and both Metal tests on the M5 Pro: all passed; oversize child exited 0 with the
  synchronous `[metal::malloc]` error. Follow-ups carried forward (not blocking a spike):
  1. `xcrun -sdk macosx metal` still reports a missing toolchain after the component
     download; the Metal build relied on an uncommitted wrapper in `build/g1-tools`.
     Production builds need a committed, documented solution (G9 reproducibility).
  2. `reference_gpu_oversize` also passes if the child aborts with SIGABRT, so it does not
     guard the observed synchronous-error behavior. Make it strict when RUN-004/005
     depend on it.
  3. MLX cannot evaluate Safetensors loads on the GPU stream; weights load through a CPU
     stream into separate (non file-backed) memory. Memory planning (RUN-004) must count
     full resident weights, not mapped file pages.
  4. Reconcile `docs/provenance/license-inventory.md` with the selected tuple (mlx-rs 0.34.0,
     mlx-sys 0.7.0, mlx-c `a341b49`, MLX 0.32.2) — G0 follow-up.
  5. CHANGELOG should hold user-visible changes only; fold the spike entry out at the first
     real release entry.
- **Stop:** do not start the model pipeline or Cargo workspace for production.

## G3 — Reference artifacts and proposed thresholds

- **Status:** done (tolerances frozen by the user 2026-12-06) · **Role:** Codex research session ·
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
  manifest, `docs/validation/tolerances.toml`, `docs/validation/G3-reference.md`.
- **Acceptance:** fixtures regenerate deterministically from the documented command;
  exact stages are identical across repeat runs; specs pass Claude's sanitization review;
  tolerances set to `needs-user` for freezing.
- **Inputs allowed:** model cards, configs, papers, public docs, black-box runs of the
  reference; reading reference source is permitted for this research role only and is
  recorded in `docs/provenance/sessions.md`.
- **Result:** [G3 reference report](docs/validation/G3-reference.md) and
  [proposed tolerances](docs/validation/tolerances.toml), candidate
  `56c889d0f318b6d00049b40c662bfaa58e501f69`. Pure, GPU and model tiers ran
  on the reference Mac. The two BF16 runs per model and the separate BF16
  and FP32 regeneration matched the recorded reference data byte-for-byte.
  The G3 sanitization review approved the candidate, which was merged.
  The tolerance freeze is tracked under G3a.
- **Claude review (2026-12-06), candidate `56c889d` (+ `5ac8f74`):** sanitization **approved**
  for implementation use. Specs are functional/mathematical (no code, no source excerpts);
  `tools/oracle/` is original hook-based observation of the public Diffusers API; source
  reads stayed in `research/g3` and are registered. Reviewer re-verified all 44 entries of
  `artifacts/reference/manifest.json` and the byte-for-byte replay of fixtures and tolerances.
  Findings for the freeze decision and G5:
  1. Bars compare end-to-end trajectories, so mid-pipeline bars are loose (FLUX denoiser
     steps 2–3 ≈ 27% channel-relative). Proposal: add teacher-forced per-stage checks
     (feed the recorded reference inputs to one stage, compare its output) with tighter bars
     derived at G5, alongside these end-to-end bars.
  2. `z-image-turbo.denoiser_08` has zero weight in the final update (bar ≈ 0.96 channel-
     relative); make it informational, not gating.
  3. Coverage is 256×256 and 320×256 only; P0 requests default to 1024×1024. Add one
     1024×1024 case per model before G5 acceptance.
  4. The Z-Image checkpoint stores its transformer in FP32; the original-weight reference
     therefore runs it in FP32 (MOD-004). A BF16 transformer would be a precision change
     with its own validation (MOD-005/OPT-002).
  5. Specs define stage boundaries, schedules and layouts, not block-internal math
     (attention/modulation/norm/MLP and weight-name mapping). A research follow-up must
     deliver block-level specs before G5 implementation.


## G3a — Tolerance amendments before freeze

- **Status:** done (frozen by the user 2026-12-06) · **Role:** Codex research session (same G3 context) ·
  **Branch:** `spike/g3a` (worktree `../worktrees/resut-engine-g3`)
- **Decision (user, 2026-12-06):** freeze with amendments 1–3 from the G3 review.
- **Do:**
  1. Mark `z-image-turbo.denoiser_08` informational (non-gating) in the tolerance file,
     with the reason; keep its numbers.
  2. Add one 1024×1024 case per model to the fixtures (BF16, BF16 repeat, FP32 witness),
     regenerate summaries and bars with the same method, and check FLUX's shift near the
     4300-token boundary at that size.
  3. Define the teacher-forced per-stage check format: which recorded reference input
     feeds each stage (text encoder, one denoiser step, scheduler update, VAE decode) and
     which output it is compared with. Record the inputs needed in the fixtures/artifacts.
     Bars for these checks are set at G5 from the Engine's own measured BF16 deviation;
     state them as `pending-g5` in the file, not invented numbers.
- **Deliver:** updated fixtures, `docs/validation/tolerances.toml` (schema version
  bump if needed), `docs/validation/G3-reference.md`, sessions entry with handoff hashes.
- **Acceptance:** deterministic replay still byte-identical; status `needs-user` for the
  freeze; sanitization rules unchanged.
- **Candidate:** `d606bde860b9ae2db9fc76e59a9ee61ee2e57594`.
  The review revision selects the Z-Image BF16-cast reference and derives
  each proposed trajectory bar from its own model, case and stage.
  Pure regeneration over the two independent MPS sweeps matched the two
  indexes, four noise fixtures and the TOML byte-for-byte. The archived
  sweeps match all 18 tensor and PNG pairs. All 57 gating stage tables,
  three informational stage tables and 18 `pending-g5` entries were checked.
  The tolerance freeze awaits the decision owner.

- **Claude review (2026-12-06), candidate `ce9c36e`:** amendments 1–3 done; re-review of the
  fix pass confirmed per-case bars (e.g. FLUX final image: pear 0.054, boat 0.029, pitcher
  0.133; previously pooled 0.133 for all) and the documented Z-Image precision decision
  (BF16-cast transformer as the MOD-004 reference, all-FP32 run as witness; rationale in
  `G3-reference.md`). Replay byte-identical. Approve; freeze is the user's decision.

## R1 — Block-level model specs for implementation

- **Status:** done (Claude sanitization review approved 2026-12-06) · **Role:** Codex research session
- **Outcome:** sanitized functional/mathematical specs sufficient for an implementer who
  never sees reference source: per block attention (head layout, QK norm, RoPE
  application), modulation/conditioning, normalizations, MLP/activation, residual
  structure, text-encoder layers actually used, VAE decoder blocks, and the mapping from
  checkpoint tensor names/shapes (from Safetensors headers) to those roles, for both models.
- **Deliver:** extend `docs/specs/flux2-klein-4b.md` and `docs/specs/z-image-turbo.md` (or
  per-component spec files), plus teacher-forced fixture inputs where a block needs them.
- **Acceptance:** Claude sanitization review (math and contracts only; no code,
  pseudocode transliteration or copied comments); every checkpoint tensor in both bundles is
  mapped to a role or explicitly marked unused.
- **Candidate:** `801c161467baa823f9ed887b19a83f79a982b6f8`.
  The revised R1 spec removes the target-source pointer and describes the
  G3a BF16-cast reference. The pure audit covered 2,130 checkpoint tensor
  entries. The MPS model tier checked 17 fixed-input blocks across the
  recorded runs, including the revised Z-Image probe at the first pear
  denoiser call. Independent regeneration matched the six block files and
  the revised index byte-for-byte. Claude's renewed sanitization review
  is pending. [R1 findings](docs/validation/R1-block-reference.md).

- **Claude review (2026-12-06), candidate `ce50c9a`:** sanitization **approved** for
  implementation use. Specs are prose and equations; tensor-role tables come from Safetensors
  headers (2,130 entries, every one assigned a role or marked unused); links go only to model
  cards, configs, the paper and public API docs. The target-source pointer was removed and
  the Z-Image spec aligned with the BF16 reference. 17 isolated block replays matched.

## Next after the gates

G4 (CLI/IPC/job/evidence contracts) and the first BF16 pipeline (G5) follow
the G3a tolerance decision and applicable R1 handoff approval.
