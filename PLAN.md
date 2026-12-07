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
  [license inventory](docs/provenance/license-inventory.md). G4 reconciles the
  G1 selection and the production workspace graph. The research workspace backup
  remains outside Git.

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

## Development milestones

Feasibility gates G0–G3 are done (tolerances frozen 2026-12-06). Development runs as
four milestones in order, each by a Codex **implementation** session on its own branch,
each closed by a Claude review before merge. Implementation sessions may read
`docs/specs/`, `tests/fixtures/`, `tools/oracle/` and `docs/validation/`, never
`../research/`. Technical choices inside a milestone are the implementer's, recorded as
short ADRs in `docs/adr/`; only changes to confirmed requirements, frozen tolerances or
scope go to the user. GPU work runs unsandboxed (see AGENTS.md / user decision).

## G4 — Public contracts and workspace foundation

- **Status:** done (Claude review 2026-12-06: approve, no blocking findings; merged to `main`) · **Role:** Codex implementation session · **Branch:** `m/g4-contracts`
- **Outcome:** the Engine's public, versioned contracts exist as schemas, Rust types and
  conformance fixtures that an independent client can use without Engine code.
- **Do:**
  - Create the production Cargo workspace (`crates/contracts` first; other crates only
    when a milestone needs them), `rust-toolchain.toml`, `CARGO_TARGET_DIR=build/target`,
    and a committed, documented solution for the Metal shader build (G1 follow-up 1).
  - Define and publish under `schemas/` (JSON Schema): generation request, result envelope,
    JSONL events, structured errors, capabilities/version handshake, job and model state
    machines, model manifest, and the external evidence bundle schema (MCP-005).
  - Decide and document IPC framing over the per-user Unix domain socket, exit codes,
    path/permission rules, request/event size limits, queue bounds and timeouts
    (API-001..008, RUN-002/003, DAT-005, NFR-005; OD-06, OD-09).
  - Write the compatibility policy (REL-002/003) and conformance fixtures under
    `schemas/fixtures/` covering success, every error class, cancellation, interruption,
    unsupported fields and incompatible versions.
  - Reconcile `docs/provenance/license-inventory.md` with the dependencies actually used
    (G0 follow-up).
- **Acceptance:** every fixture validates (or is rejected) exactly as labelled by both the
  JSON Schemas and the Rust types; state-machine tests cover every allowed and forbidden
  transition; `cargo fmt --check`, `cargo clippy -D warnings`, `cargo test --workspace`
  pass; ADRs cover each decision above. No daemon or model code yet.
- **Candidate:** `e24d1483c45351ec98a99c278b22f7dd24c33890`.
  [Public schema guide](schemas/README.md), [ADRs](docs/adr/) and
  [implementation provenance](docs/provenance/sessions.md).
- **Checks:** pure tier on arm64 macOS 27.2.1 with Rust 1.99.1.
  `cargo fmt --check`, `cargo clippy --workspace -- -D warnings`,
  `cargo test --workspace` and all-target/all-feature Clippy passed.
  Ten tests checked 18 published schemas, 92 labelled cases and every
  one of the 110 job, model and daemon state pairs. The portable example's
  artifact length and SHA-256 matched. The license inventory covers
  all 80 locked registry packages and the selected G1 MLX tuple.
- **Metal build probe:** Xcode 27.2 with Metal 32023.922. The scoped wrapper
  compiled an original synthetic shader to a macOS MetalLib. Full native
  MLX rebuild, runtime Metal dispatch and model checks did not run.
- **Limits:** G4 implements the contracts and framing codec. Live
  CLI/daemon/MCP, filesystem authorization, scheduling, persistence and
  release checks await their runtime milestones. The schema describes
  JSON objects; generic Serde can also accept positional struct input.
  Strict JSON object shape and duplicate-member enforcement belong at
  the transport boundary.
- **Review:** candidate `e24d148` (+ status commit `628efde`). Reviewer re-ran
  `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings` and
  `cargo test --workspace`: all passed. Checked that fixtures are judged by an
  independent validator (`jsonschema`) on the published files and by Serde decoding,
  that published schemas are regenerated-and-compared, and that the three state
  matrices cover every pair via schema, decode and constructor. A boundary probe
  (prompt length in Unicode scalars incl. 4-byte and combining characters, seed
  format, negative/float dimensions, model/revision/profile shape, duplicate keys)
  showed schema and Rust agreeing on every case. Exit codes match API-003's
  proposal. ADRs 0001–0008 cover IPC framing/CLI output, paths/permissions, limits
  and timeouts, compatibility, Metal build, schema conformance, evidence/persistence
  and lifecycle. No daemon/model code; no Studio/Benchmark dependency. Follow-ups
  for later milestones (not blocking):
  1. G5c transport must reject non-object JSON (Serde accepts positional arrays for
     structs) and duplicate members before typed decoding, with tests.
  2. Width/height upper bounds and per-model parameter limits are enforced from
     capabilities, not the request schema; G5c admission tests must cover them.
  3. Metal wrapper is proven only by a synthetic shader compile; the first
     production MLX crate (G5b) must build through it and record that.

## G5a — Model store and conversion for FLUX.2 Klein 4B

- **Status:** done (Claude review 2026-12-06: approve after one fix; merged to `main`) · **Role:** Codex implementation session · **Branch:** `m/g5a-model-store`
- **Outcome:** `resut model list|inspect|import|convert|remove` works for the pinned FLUX
  bundle from the local Hugging Face cache, offline, into a central Resut model store.
- **Do:** manifest per MOD-002 (revision, SHA-256, roles, shapes/dtypes, license);
  Rust-native Safetensors ingestion and documented MLX representation (MOD-003, no Python);
  immutable originals, atomic completion, locking, checksum verification (MOD-006);
  disk use and explicit acquisition only (MOD-007); store under the
  `de.brampf.resut.engine` namespace with an injectable root for tests.
- **Acceptance:** import + convert of the real bundle on the reference Mac; corrupted,
  missing or mismatched shards rejected with precise errors (AT-06); interrupted
  conversion never listed as valid; concurrent operations do not corrupt the store;
  machine output matches the G4 schemas.
- **Candidate:** `c31e7df676886ec54dd2fad4d839d7c022890e57`.
  [Store ADR](docs/adr/0009-offline-flux-model-store.md) and
  [acceptance evidence](docs/validation/G5a-model-store.md).
- **Review follow-up:** review of `7574f5a` found that Serde accepted positional
  arrays for nested structs. The revised candidate rejects them on the strict
  JSON path and preserves duplicate-member rejection. The regressions cover
  ClientHello, IPC commands with tagged enums, and persisted model manifests.
- **Checks:** pure tier on the reference M5 Pro Mac with Rust 1.99.1.
  `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`
  and `cargo test --workspace` passed (22 tests). The original offline model
  check on `7574f5a` imported all 18 pinned files and converted 609 BF16
  tensors into four Safetensors shards. SIGKILL left only uncommitted
  output. Concurrent retries returned identical manifests and independent
  SHA-256 checks matched all four converted files. The revised candidate
  re-read and verified the retained store and produced a byte-identical
  inspect receipt. The real CLI receipts passed the G4 schemas.
- **Disk and limits:** `build/g5a-model-store` holds 30,058,708,839 logical
  asset bytes and occupies 28.1 GiB. Keep it for G5b. The default macOS layout
  was tested using an isolated home. Live MLX loading and Metal execution
  remain G5b checks. Independent re-review is pending.
- **Review:** first candidate `7574f5a`: changes required. Strict decoding in
  `crates/contracts/src/json.rs` accepted a nested struct given as a JSON array
  (`{"discovery_revision":1,"ipc":[1,1]}` decoded as `ClientHello` although the
  schema rejects it). Revised candidate `c31e7df` (+ status `e3afa96`): approved.
  Reviewer re-ran `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`
  and `cargo test --workspace` (all passed), re-probed nested positional and
  duplicate-member input (rejected), ran `resut model list` and `inspect` with a
  fresh release build against the retained real store (state `available`,
  30,058,708,839 bytes; list rehashed the store in 9.7 s) and re-validated the
  captured real CLI receipts (`real_bundle_outputs`). Reviewed atomic no-replace
  publication, the store lock, `forbid(unsafe_code)`, pinned cache-link
  confinement and AT-06/concurrency tests. Follow-ups (not blocking):
  1. List and inspect rehash all ~30 GB on every call (~10 s under the store lock);
     G5c's daemon should verify on import/convert/load and cache the result rather
     than rehash per list request.
  2. The retained store `build/g5a-model-store` (28.1 GiB) is the G5b input; remove
     it only after G5b closes.
  3. G4 follow-ups 2 (dimension limits at admission) and 3 (MLX build through the
     Metal wrapper) remain open for G5b/G5c.

## G5b — FLUX.2 Klein 4B BF16 pipeline matches the reference

- **Status:** done (Claude review 2026-12-06: approve; tolerance amendment and teacher-forced freeze approved by the user 2026-12-06; merged to `main`) · **Role:** Codex implementation session · **Branch:** `m/g5b-flux-pipeline`
- **Outcome:** a typed Rust/MLX pipeline (Qwen3 conditioning, denoiser, scheduler, VAE)
  that reproduces the G3 reference within the frozen tolerances.
- **Do:** implement from `docs/specs/` (R1) only; exact stages bit-exact (tokens, masks,
  noise, schedule); teacher-forced per-stage tests using the recorded inputs; end-to-end
  comparison for pear, boat and pitcher against `docs/validation/tolerances.toml`;
  record measured teacher-forced deviations and propose their bars for the user freeze;
  domain-purity test (verification strategy §9); effective precision per component
  reported (MOD-004).
- **Acceptance:** all exact stages identical; every end-to-end and teacher-forced bar passes for all
  three cases; results in
  `docs/validation/RESULTS.md` including borderline passes; no optimization.
- **Candidate:** `8b84d4b7b44a0210014c3c38d0024d5ce4846a73`.
  [G5b results](docs/validation/RESULTS.md) and
  [pipeline ADR](docs/adr/0010-flux-bf16-pipeline.md).
- **Checks:** formatting, all-target Clippy and the pure workspace suite
  passed (26 tests, including domain purity). Synthetic GPU and model smoke
  passed on the reference M5 Pro with 64 GiB and macOS 27.2.1. The production
  build used the ADR 0005 wrapper. Exact checks and paired visual review
  passed for pear, boat and pitcher. The approved G3a manifest and every
  reference file used were verified.
- **Decision (user, 2026-12-06):** the bounded investigation found no
  documented precision departure and observed drift accumulating from text
  conditioning through denoising. The user approved amending only pear
  raw VAE cosine distance from 0.004704911586340815 to 0.0061 and freezing
  the FLUX teacher-forced proposals, including zero scheduler deviation.
  Schema 4 SHA-256 is
  `a3845c574b124396498e89dc1b060bf6a72556f45299ac13645939a8f35024b2`.
- **Frozen result:** all 135 trajectory checks and 120 teacher-forced
  checks passed. Pear raw VAE cosine distance reproduced at 0.0049132967742
  (19.45% headroom). The two borderline passes were pear final RGB cosine
  distance (0.74% headroom) and boat text encoder cosine distance
  (3.40% headroom).
- **Independent review follow-up:** the reviewer reproduced the frozen miss.
  The candidate resolves the separate clean-checkout build finding with
  checksum-pinned local CMake and native inputs and offline test commands.
  Formatting, all-target Clippy and the pure workspace suite, including
  domain purity, passed with a fresh `build/clean-target`. The opt-in
  synthetic GPU check passed on the reference Mac. The reference
  comparison built with the workspace tests at that stage. The original
  schema 3 comparison candidate was `3bffe561a7ffbac1171fd41401117784357e86f1`.
- **Bounded precision investigation:** the spec audit found no documented
  departure. The three fixed-input VAE unpack checks were bit-exact and the
  pear trace showed drift before decode. The isolated decoder on the
  recorded BF16 input measured 0.003783964914 cosine distance to the FP32
  witness.
- **Review limit:** reference noise replay uses serialized samples.
  Seed-to-noise parity is outside the demonstrated coverage.
- **Review (Claude, 2026-12-06):** final candidate `8b84d4b` (+ results `cecfda4`).
  Review history: (1) the first comparison run missed the frozen pear raw VAE cosine
  bar by 4.43%; the reviewer reproduced it exactly on the M5 Pro. (2) Blocking: the
  native MLX build depended on an uncommitted CMake download and pre-fetched sources
  in `build/`, so a clean checkout could not build; fixed in `314e311` (pinned,
  hash-checked `tools/native/setup`, offline build afterwards) and verified by the
  reviewer from a fresh target directory. This closes G4 follow-up 3. (3) The user
  chose a bounded investigation; it found no spec departure (`bf0a135`). (4) The user
  approved, directly to the reviewer, widening only that bar to 0.0061 and freezing the
  FLUX teacher-forced bars (`tolerances.toml` schema 4, SHA-256
  `a3845c574b124396498e89dc1b060bf6a72556f45299ac13645939a8f35024b2`). The reviewer
  confirmed by diff that no other frozen value changed and that the acceptance test now
  gates on the teacher-forced bars, then re-ran with the documented setup: `cargo fmt
  --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test
  --workspace`, the GPU test and `g3a_reference_acceptance` — all 255 checks passed
  (135 trajectory, 120 teacher-forced). Visual check: engine and BF16 reference pear
  images are indistinguishable. Follow-ups (not blocking):
  1. Two borderline passes remain (pear final RGB cosine, 0.74% headroom; boat text
     encoder cosine, 3.40%). Any later change to kernels, MLX version or op order must
     re-run the G3a acceptance; expect these to fail first.
  2. Z-Image teacher-forced bars stay `pending-g5` until G6.
  3. Retained local inputs: `build/g5a-model-store` (28.1 GiB) and `artifacts/g3a`
     (APFS clone of the G3 worktree handoff) are needed by G5c/G6 acceptance runs.
  4. Seed-to-noise parity is not demonstrated (reference noise is replayed from
     serialized samples); G5c generation from a seed must address it.

## G5c — Daemon and CLI: first image through the public interface

- **Status:** done (2026-12-06) · **Role:** Codex implementation session · **Branch:** `m/g5c-daemon-cli`
- **Outcome:** `resut start`, `resut generate --request … [--detach] [--events jsonl]`,
  `resut job list|status|wait|cancel`, `resut stop` produce a FLUX PNG end to end, with the
  model resident across requests.
- **Do:** `resutd` owns MLX resources, residency, FIFO queue with bounded admission and one
  active job (RUN-001/002); cancellation, shutdown, restart marks orphans `interrupted`
  (RUN-003); admission memory estimate counting full resident weights and refusal before
  large allocations (RUN-004/005, G1 follow-ups 2–3, strict oversize test); effective
  settings and build identity in results (RUN-007, OBS-009 minimal); persisted job records
  (DAT-001); stale-socket and duplicate-daemon handling (API-007).
- **Acceptance:** AT-01 (FLUX part), AT-03, AT-04, AT-05 on the reference Mac; machine
  stdout only schema-valid JSON/JSONL; an external measurement (outside this repo, through
  the CLI only) records cold and warm end-to-end time and memory for the pear workload;
  this closes G5.

- **Candidate:** `39057e7a205ec36f7b5ebfde5394de72cffc57bb` for renewed
  Claude review. The previous candidate `0f4d770` needed per-job MLX peaks
  and a clear diagnostic for symlinked root components. Both fixes are in
  the revised candidate. [Review verification](docs/validation/RESULTS.md#g5c-review-fixes).
- **Checks:** Apple M5 Pro, 64 GiB, arm64 macOS 27.2.1, Rust 1.99.1.
  Formatting, all-target Clippy and the pure workspace suite passed
  (29 tests). The opt-in public model tier passed AT-01 (FLUX), AT-03,
  AT-04 and AT-05 with the real CLI and daemon. Measured MLX job peaks
  were below their estimates at 256, 1024 and 1536 square.
  The BF16 check, strict oversized-allocation probe and G3a reference
  checks passed on `0f4d770`. Pipeline math and frozen schema 4 are
  unchanged. Pear final RGB and boat text-encoder cosine margins from
  that run were 0.74% and 3.40% respectively.
- **Limits:** one pinned BF16 model and managed PNG output. Public seed
  repeatability is bit-exact for the pear case. The sanitized reference
  handoff defines realized noise via fixtures, so G3a verifies parity
  using those samples. Normal offline model inspection still verifies
  hashes. The conservative 2048 × 2048 estimate is 106,697,198,022 bytes
  and admission refuses it on 64 GiB. Physical pressure and disk-full
  stress were outside this run.
- **Review:** approved by Claude on `39057e7` (+ record `fc662be`). First candidate
  `0f4d770` returned for RUN-005 (no measured per-job peak; only post-job counters)
  and an opaque `Not a directory` error for symlinked roots; both fixed and checked.
  External measurement (outside the repo, CLI only, release build of `c1a301c`;
  harness and raw outputs in `../logs/G5c-measure/`): pear
  256×256, 4 steps: start 0.05 s, cold generate 12.9 s (includes load verification
  and weight load), warm 1.43 s ×2, three bit-identical PNGs, one model load;
  daemon phys_footprint 14 GB, peak RSS 11.4 GiB. Reviewer black-box probes: 2048²
  refused before admission (exit 7, no job created), 1024²/1536² succeeded,
  detached cancel → `cancelled`, `kill -9` during a job → restart recovers the
  stale socket and marks the job `interrupted`, non-object/duplicate/invalid/oversized
  frames rejected, duplicate `start` idempotent. Full suite (+ GPU tier) re-run on
  the merge commit. Follow-ups: (1) the planner is conservative (1536² estimate 48 GB
  vs measured 35 GB; 2048² always refused on 64 GiB although capabilities advertise
  2048) — calibrate when larger sizes matter; (2) 1024² margin is only 3% (23.37 vs
  24.15 GB), so re-measure peaks on any kernel/MLX change; (3) the G5b borderline
  passes and the re-run rule still hold; (4) physical memory-pressure and disk-full
  stress remain untested; (5) Z-Image teacher-forced bars stay `pending-g5` until G6.
  G5 is closed.

## G6 — Z-Image-Turbo through the same framework

Second initial model, pinned `Tongyi-MAI/Z-Image-Turbo@f332072aa78be7aecdf3ee76d5c247082da564a6`
([spec](docs/specs/z-image-turbo.md)). G6 extends the shared crates
(`resut-contracts`, `resut-model-store`, `resut-daemon`, `resut`) and adds one model
crate beside `resut-flux`; it does not build a second store, daemon or CLI. The
domain-purity test (verification strategy §9) stays in force and must also cover the
new model crate's boundary: model names, model math and image representation live
only in model crates. Same rules as G5: Codex implements, Claude reviews each
milestone, GPU sessions run unsandboxed only with the user's confirmation, no reading
of the research workspace, frozen tolerances are never relaxed. Order: G6a → G6b → G6c.

**Plan approved by the user 2026-12-06** (candidate `425405d`: "Approve, start G6a").

**G6 closure condition (user, 2026-12-06):** G6 closes only when G6c is done **and** the
G6b FP32 boat/pitcher witness gap (R2) is either resolved or explicitly accepted by the
user. G6c and R2 run in parallel (user: "Both").

**G6 closed 2026-12-07.** The user accepted the measured R2 FP32 residual (relayed:
"tell the coordinate session to accept and close G6"): with TF32 disabled the Engine's
first-evaluation FP32 output lies inside the measured spread of valid FP32 reference
computations for pear, boat and pitcher. G6a, G6b, G6c and R2 are done and merged.


## G6a — Model store and conversion for Z-Image-Turbo

- **Status:** done (Claude review 2026-12-06: approved; merged to `main`) · **Role:** Codex implementation session · **Branch:** `m/g6a-zimage-store`
- **Outcome:** `resut model list|inspect|import|convert|remove` handles the pinned
  Z-Image-Turbo snapshot from the local Hugging Face cache, offline, next to the FLUX
  bundle in the same central store.
- **Do:** turn the single hard-coded FLUX catalog into a catalog of pinned bundles
  (per-model manifest per MOD-002: revision, SHA-256, roles, shapes/dtypes, license);
  Rust-native ingestion of the Z-Image files; conversion to the documented MLX
  representation with the G3a precision decision (transformer stored FP32 in the
  checkpoint, converted to BF16 for the reference profile; record source dtype and
  cast per tensor, MOD-004); immutable originals, atomic publication, locking and
  checksum verification reused from G5a (MOD-006/007); FLUX store layout and
  conversion revision unchanged, so `build/g5a-model-store` stays valid.
- **Acceptance:** real import + convert of the pinned snapshot on the reference Mac
  into an isolated store root (disk: ~23 GiB cache now; record originals + conversion
  size, 130 GiB free at planning time); AT-06 negative cases (corrupt, missing,
  mismatched shard) for the Z-Image bundle; interrupted conversion never listed;
  both models listed with correct states; existing FLUX store tests and G5c
  acceptance still pass; machine output matches the G4 schemas.
- **Stop:** if the snapshot in the cache does not match the pinned revision or a file
  hash, report and stop (no download, no substitution). If the model license or a
  file role is unclear, stop for the user.
- **Candidate:** `3ad79970848331aa6850e045a822d8b3d8cd05ba`.
  [G6a verification](docs/validation/G6a-model-store.md) records the offline
  model tier, AT-06 faults and SIGKILL recovery, machine schema checks, and
  G5a compatibility. Formatting, all-target Clippy and the focused store
  suite passed. The full workspace run reached two existing FLUX exact
  tests that could not initialize MLX in the sandbox. The reviewer must
  run `cargo test --workspace` and the G5c public daemon GPU acceptance on
  the reference Mac with Metal access before closing the gate.
- **Review:** approved by Claude on `3ad7997` (+ record `d0ed3bc`), no blocking
  findings. The sandbox blocker is resolved: the reviewer ran, on the reference Mac
  with Metal, `cargo fmt --check`, all-target Clippy, `cargo test --workspace` (all
  pass, incl. the two FLUX exact tests), the GPU BF16 check, `verified_store_smoke`,
  `public_flux_daemon_acceptance` (release) and the `z_image_bundle_outputs` schema
  replay; `resut model list` on `build/g6a-model-store` lists FLUX and Z-Image
  `available` after a full rehash (29 s). Source checks: one bundle catalog in
  `resut-model-store` (no second store), tensor roles read from `docs/specs/`,
  FP32→BF16 round-to-nearest-even with NaN quieting, casts recorded per tensor,
  FLUX revision 1 layout untouched. Follow-ups: (1) keep `build/g6a-model-store`
  (Z-Image 49.5 GiB, plus an APFS clone of the FLUX entry) for G6b/G6c, and
  `build/g5a-model-store` until G6c decides which store acceptance uses; (2) disk is
  down to ~81 GiB free; (3) offline list/inspect still rehash every entry (now 29 s
  for both models); the daemon caches, so this matters only for the CLI's offline path.

## G6b — Z-Image-Turbo BF16 pipeline matches the reference

- **Status:** done (Claude review 2026-12-06: approved; tolerance amendment and teacher-forced freeze approved by the user 2026-12-06; merged to `main`) · **Role:** Codex implementation session · **Branch:** `m/g6b-zimage-pipeline`
- **Outcome:** a Z-Image model crate runs the pinned BF16 pipeline from the verified
  G6a conversion and passes the frozen G3 Z-Image tolerances for pear, boat and pitcher.
- **Do:** implement from `docs/specs/z-image-turbo.md` (R1 block-level specs),
  `tests/fixtures/` and `docs/validation/` only; reuse the shared MLX helpers that
  G5b introduced where they are model-neutral (move them to a shared place rather than
  copy them); compare against the **BF16-cast reference** selected in G3a
  (`[reference_profiles.z-image-turbo]`: text encoder, transformer and VAE BF16; the
  all-FP32 run stays a witness only); exact stages bit-exact (tokens, masks, noise
  replay, schedule); per-stage end-to-end trajectory checks against the frozen bars;
  `denoiser_08` evaluated and reported but **non-gating** (`gating = false`, zero sigma
  delta in the final update); teacher-forced per-stage checks for the
  `[teacher_forced.z-image-turbo.*]` entries now `pending-g5`, recording measured
  deviations and **proposed** bars with the same method as FLUX
  (1.25 × the largest measured value, per stage); effective precision per component
  (MOD-004); results and borderline passes in `docs/validation/RESULTS.md`; extend
  `g3a_reference_acceptance` (or a sibling test) so both models gate in one opt-in run.
- **Acceptance:** all gating Z-Image trajectory checks pass on the reference Mac with
  `RESUT_GPU_TESTS=1`; FLUX G3a acceptance still passes unchanged; domain-purity test
  passes; teacher-forced bar proposal recorded with evidence; status `needs-user` for
  the teacher-forced freeze, then `review` once the user has frozen the bars and the
  acceptance gates on them.
- **Stop:** a frozen bar fails → record evidence, set `needs-user`, do not tune around
  it (G5b precedent: investigation first, any tolerance change is the user's decision).
  Teacher-forced bars are frozen only by the user. No optimization, no quantization
  (MOD-005), no daemon work.
- **Candidate:** `5c94c6bcf610e07e052eba8a7b72488fa7dc5501`. On 2026-12-06 the user approved
  “Widen both, freeze all,” amending only the two boat maximum
  absolute trajectory bounds and freezing the round-3 teacher-forced
  proposals in schema 5.
- **Checks:** formatting, workspace Clippy (standard and all targets)
  and the pure workspace suite passed (35 passed, nine opt-ins ignored).
  The combined model run on the reference M5 Pro, 64 GiB, passed all
  255 FLUX checks and all Z-Image exact checks, 150 frozen trajectory
  gates and 150 teacher-forced gates. Z-Image step 8 is diagnostic on
  the trajectory and gated on fixed inputs.
- **Evidence:** [Schema 5 decision and acceptance](docs/validation/RESULTS.md#g6b-schema-5-decision-and-acceptance)
  gives the digest, amended bounds and passing margins. The
  [bisect](docs/validation/RESULTS.md#g6b-bisect-and-final-verification)
  records the pear regression, R1 configuration and FP32 evidence.
- **Research follow-up:** record the verified BF16 decoder-shift
  rounding in the research-owned spec. Capture the G3a timestep,
  modulation and phase boundaries with operation dtypes to establish
  when the R1-observed rounding applies. Investigate the residual
  FP32 boat and pitcher gaps against the measured attention control.
- **Review (Claude, 2026-12-06):** approved on evidence commit `d093eaa`
  (candidate `5c94c6b`). The schema 5 diff changes only the two approved boat
  bounds (0.3418, 0.01554) and freezes the round-3 teacher-forced proposals as
  recorded; product source is unchanged from the reviewed `3b75b0c`, and
  `docs/specs/` is untouched. `tolerances.toml` SHA-256
  `34d995368c5d3f504f8d4743e8dbb64453eb4f72c285ab8468037cba0d2a234a`. Reviewer
  re-run on the reference Mac: fmt, all-target Clippy, `cargo test --workspace`,
  and `RESUT_GPU_TESTS=1` G3a acceptance for FLUX and Z-Image all pass (one
  borderline pass: pitcher text_encoder p99 channel L2 at 96.5% of its bar;
  Z-Image peak 29,564,596,236 bytes). Note: `denoiser_08` teacher-forced is now
  gating (stricter than the original non-gating plan, within the approved
  freeze). Retained evidence: `build/g6b-bisect/` and the round-4 model log back
  RESULTS.md; `build/g6a-model-store` stays for G6c.


## G6c — Serve Z-Image through the daemon and CLI, model switching and admission

- **Status:** done (Claude review 2026-12-06: approved; merged to `main`) · **Role:** Codex implementation session · **Branch:** `m/g6c-zimage-serving`
- **Candidate:** `4c4840388811f654f353570347775fae0fb02196`. 
- **Checks:** Pure tier passed formatting, all-target Clippy and the full workspace
  suite (37 tests passed). The serialized opt-in tiers passed the synthetic Metal
  test, both frozen schema 5 reference suites, the FLUX smoke and Z-Image
  diagnostics, and four public CLI model tests, including alternating-model
  lifecycle and both 2048 peak measurements.
- **Limits:** 2048 stays in capabilities with budget-based refusal at the default
  48 GiB. Successful 2048 runs used explicit 56 GiB (FLUX) and 61 GiB (Z-Image)
  budgets on the reference Mac. External cold/warm/switch timing and
  process-memory measurement remains with the reviewer. Serving ended at
  normal pressure with lower swap usage. The preliminary combined numerical
  replay saw a host-wide swap increase. Physical pressure and disk-full
  stress remain outside the milestone.
- **Evidence:** [G6c verification](docs/validation/RESULTS.md#g6c-two-model-daemon-serving)
  and [residency decision](docs/adr/0015-two-model-serving.md).
- **Outcome:** `resut generate` produces Z-Image and FLUX PNGs through the same daemon,
  with explicit model switching and memory admission that accounts for both models.
- **Do:** register the Z-Image profile in capabilities (sizes, steps, scheduler,
  guidance from the spec); explicit model switching and safe unloading (RUN-003):
  the daemon decides per job whether the other model stays resident or is unloaded
  first, and records that decision; admission estimates peak for the requested model
  and size plus whatever stays resident (both models' full resident weights counted
  when both are kept), refusing before allocation (RUN-004/005); per-job measured
  peak, current and estimated counters for both models (G5c fix carried forward);
  carried G5 item: calibrate the conservative activation estimate from measured peaks
  so that a 2048×2048 request is admitted when its measured peak fits the budget,
  keeping a margin and the refusal-before-allocation guarantee (G5c: 1536² estimate
  48 GB vs 35 GB measured; 2048² estimated 107 GB and always refused while
  capabilities advertise 2048) — if 2048 still cannot fit on 64 GiB, either lower the
  advertised maximum or keep the refusal, and record which; a 2048² measurement per
  model if admitted; seed repeatability for Z-Image (same seed → identical PNG).
- **Acceptance:** AT-01 completed for both models (valid PNG through the CLI, no
  Python or cloud process); AT-02 both models (G6b + FLUX G3a); AT-03/AT-04/AT-05
  re-run with jobs alternating FLUX and Z-Image from separate CLI processes (queue
  order, one active job, switching, cancel during a switch, restart → `interrupted`);
  a refusal when the switch or the combined residency would exceed the budget,
  followed by a successful job; external measurement through the CLI only (by the
  reviewer, outside the repo): cold, warm and switch times and memory for the pear
  workload on both models; carried G2 item: after the Z-Image runs, memory pressure
  and swap return to their pre-run level (record before/after; G2 saw Z-Image exceed
  the benchmark's swap-recovery screen) — if they do not, record it as a finding for
  the Benchmark's Z-Image timing baseline. G6 closes with G6c plus R2 (see the G6
  closure condition).
- **Stop:** physical memory-pressure and disk-full stress stay out of scope unless the
  user asks; any change to frozen tolerances, confirmed requirements or the advertised
  public limits beyond the 2048 decision above goes to the user.
- **Claude review (2026-12-06), candidate `a08c410` (code `4c48403`):** approved, no
  blocking findings. Admission refuses before allocation at submit and re-plans at
  FIFO dispatch; a switch unloads the other model and clears the cache before load;
  the high-water mark spans starting residency, load and inference; the decision is
  persisted in an additive column (ADR 0015). Reviewer suite on the reference Mac:
  fmt, all-target Clippy, `cargo test --workspace`, and with `RESUT_GPU_TESTS=1` both
  G3a model suites and all four public CLI tests (two-model lifecycle, FLUX lifecycle,
  both explicit-budget 2048 runs) pass.
  **External CLI-only measurement** (pear 256², release build `a08c410` dirty=false,
  `logs/G6c-measure/`, outside the repo). Default budget: cold FLUX 12.7 s, warm FLUX
  1.4 s, cold Z-Image with FLUX retained 25.1 s, warm Z-Image 3.2 s, switch back to
  FLUX with both resident 1.6 s; fresh daemon cold Z-Image 22.8 s, warm 2.6 s, cold
  FLUX with Z-Image retained 14.5 s. Forced unload at a 30 GiB budget: FLUX → Z-Image
  23.3 s, Z-Image → FLUX 13.3 s, each switch recording the unloaded bytes and never
  holding both. Peak `resutd` RSS 20–25 GB; phys_footprint 14 GB (FLUX), 20 GB
  (Z-Image), 33 GB (both). Every measured MLX peak stayed below its estimate.
  Memory pressure stayed normal; swap 4,720 → 4,704 MiB across all runs, so the G2
  Z-Image swap-recovery concern did not reproduce on CLI serving (the host-wide
  increase during the combined AT-02 replay stays recorded as a Benchmark finding).
  G6 closed 2026-12-07 after the user accepted the R2 residual.

## R2 — Z-Image FP32 witness gap and decoder-shift spec (G6b research follow-up)

- **Status:** done (round 2: Claude sanitization review 2026-12-06 approved; merged to `main`); the measured residual was accepted by the user 2026-12-07 · **Role:** Codex research session (separate from every implementation session) · **Branch:** `r/r2-zimage-fp32-gap`
- **Outcome:** an explanation of the residual FP32 difference between the Engine and the
  G3a FP32 witness for boat and pitcher (G6b: 9.89× / 4.06× the attention kernel-order
  control in cosine), or evidence that it is within reference nondeterminism; plus the
  spec facts the G6b bisect established.
- **Do:** (1) record the verified BF16 decoder-shift rounding in `docs/specs/z-image-turbo.md`;
  (2) capture G3a timestep, modulation and phase boundaries with operation dtypes, to
  establish when the R1-observed rounding applies; (3) block-level FP32 captures for boat
  and pitcher (and pear as control) at the first denoiser call, localizing where the
  witness diverges, delivered as sanitized fixtures/spec facts the implementer can
  compare against; (4) a conclusion: a documented structural difference for the
  implementation to fix, or a measured bound that supports accepting the gap.
- **Acceptance:** Claude sanitization review (math, contracts and data only; no code,
  pseudocode transliteration or copied comments); provenance entry in
  `docs/provenance/sessions.md`; no product code changes; does not touch G6c work.
- **Stop:** tolerance changes are the user's decision; a finding that requires product
  changes goes back to the coordinator as a follow-up, not into this session.
- **Candidate:** `c12149597d37e6f5ae3a0ee9e38faa46596a47a8`.
- **Result:** the default MLX Metal FP32 path permits TF32 matrix kernels. The
  first substantial divergence appears in the input projections. Disabling
  TF32 cuts first-output RMSE about 700× for boat and 289× for pitcher.
  The G3a reference replays are byte-identical to their witnesses.
  [Findings and fixture index](docs/validation/R2-zimage-fp32-gap.md).
- **Checks:** reference Mac model tier for G3a fixed-input BF16 and FP32 replays,
  MLX block captures with TF32 enabled and disabled, and the independent G6b
  attention comparison with TF32 disabled. Pure checks verified all 171 block
  rows, schedule summaries, decoder normalization and provenance digests.
  Measurements cover the first FP32 denoiser evaluation and the BF16 affine
  boundaries across all nine times. Runtime policy and tolerance decisions
  remain with the coordinator and user.
- **Claude review (2026-12-06), candidate `8d2add3` (handoff `c121495`):** sanitization
  **approved**. The spec changes are prose and equations (decoder normalization with
  explicit rounding, timestep/modulation operation dtypes, rotary phase construction);
  the findings file and fixtures (120 KiB) are measurements, digests and samples; links
  go only to the model card, configs and public Diffusers docs; no code, pseudocode,
  copied comments or source pointers; no crate, tensor-role or tolerance changes
  (the crates' `include_str!` inputs are untouched). Raw evidence (8.17 GiB) stays in
  `research/r2` with a SHA-256 inventory. Conclusion for the G6 closure condition: the
  FP32 witness gap is explained by MLX's default TF32 matrix kernels on FP32 tensors;
  with `MLX_ENABLE_TF32=0` the first-output residual is at most 1.92e-5 RMSE, about
  1.3× (boat) and 2.3× (pitcher) the fused-versus-explicit attention control. Accepting
  that residual is the user's decision. Implementation follow-up if accepted: run the
  Engine's FP32 witness diagnostic with TF32 disabled and record the setting.
- **Round 2 candidate:** `c0658dcd55c5496dccc18622bb9113f2e92bcf10`.
  The user requested further investigation after the approved round-1 merge
  (`c0d469d`). With TF32 disabled, first-output RMSE and maximum absolute error
  fall within the measured native-MPS-centered reference radii for pear, boat
  and pitcher. The pinned early MLP output projection matches PyTorch CPU
  byte-for-byte, and fixed-input late blocks show amplification through the
  free trajectory. Pitcher RMSE is `1.912e-5` against a reference radius of
  `2.197e-5`. The bound covers evaluation zero on the pinned stack and the three
  original G3a inputs. The user's G6 decision remains pending.
  [Round 2 findings](docs/validation/R2-zimage-fp32-gap.md#round-2--tf32-disabled-fp32-residual).
- **Round 2 checks:** reference Mac model tier for native CPU and MPS, alternative
  FP32 reduction orders, TF32-disabled MLX and fixed-input block replays. Pure
  checks verified the 1,482 comparison rows, output bounds, repeatability and
  handoff hashes.
- **Claude review, round 2 (2026-12-06), candidate `f4e2529` (handoff `c0658dc`):**
  sanitization **approved**: findings, block series and summary fixtures are
  measurements, digests and protocol prose; no code, pseudocode, copied comments or
  source pointers; no crate, tensor-role or tolerance changes; 2.58 GiB raw evidence
  stays in `research/r2/round2` with an inventory. Conclusion: with TF32 disabled,
  the Engine's first-evaluation output lies inside the measured spread of valid FP32
  reference computations (CPU vs MPS, attention and affine reduction-order arms) for
  pear, boat and pitcher on RMSE and max-abs (pitcher 1.912e-5 vs radius 2.197e-5,
  3.154e-4 vs 3.372e-4); no structural or mathematical correction was found; error is
  carried forward and amplified through the joint blocks, concentrated in specific
  activations. Limits: evaluation zero, three G3a inputs, one host. Optional follow-up
  (not required for G6): the Engine's rotary angle rounding differs slightly from the
  spec'd FP64→FP32 angle construction (cosine-lane RMSE ≤1.5e-7); round 1 showed it is
  not the cause of the gap.

## After G6

Open items carried from G6 (to schedule when the next milestones are planned):

1. Run the Engine's FP32 witness diagnostic with TF32 disabled (`MLX_ENABLE_TF32=0`)
   and record the setting with the results (R2).
2. 2048 capability versus budget: capabilities advertise 2048, but the default
   48 GiB budget always refuses it; successful 2048 runs needed explicit 56 GiB
   (FLUX) and 61 GiB (Z-Image) budgets on the 64 GiB reference Mac. Decide before
   Studio planning whether capabilities report the largest size admissible under
   the current budget, or clients handle the refusal.
3. Optional: align the Engine's rotary angle rounding with the spec'd FP64→FP32
   angle construction (R2: cosine-lane RMSE ≤1.5e-7; not the cause of the gap).

Next milestones (optimizations, quantization per MOD-005, MCP) are planned after the
G6 review.
