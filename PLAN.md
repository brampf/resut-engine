# PLAN — Resut Engine

Requirements: [docs/requirements/Resut_Engine_Requirements.md](docs/requirements/Resut_Engine_Requirements.md).
Roles and review flow: [AGENTS.md](AGENTS.md). Workspace and session setup:
`../WORKSPACE.md` (local, outside Git).

Status values: `todo` · `in-progress` · `review` (candidate named, Claude reviews) ·
`needs-user` (decision pending) · `done` · `blocked` (reason).

## Current state

Feasibility gates G0–G3, research handoffs R1–R2 and development milestones G4–G6
are done and merged to `main` (last closing commit `c5b8643`, 2026-12-07). The
Engine serves the pinned FLUX.2 Klein 4B and Z-Image-Turbo BF16 pipelines through
one local daemon and CLI, within the frozen tolerances (`tolerances.toml` schema 5).
No milestone is open. Next milestones (optimizations, quantization per MOD-005,
MCP) are not yet planned.

**Next action:** the coordinating Claude session plans the next milestones with the
user, starting from the open items below.

## How milestones run

Each milestone runs in a Codex session on its own branch (`m/<ID>-…`, research
`r/<ID>-…`, spikes `spike/<gate>`) and closes with a Claude review before merge.
Implementation sessions may read `docs/specs/`, `tests/fixtures/`, `tools/oracle/`
and `docs/validation/`, never `../research/`. Technical choices inside a milestone
are the implementer's, recorded as ADRs in `docs/adr/`. Only changes to confirmed
requirements, frozen tolerances or scope go to the user. GPU work runs unsandboxed
only after the user confirms it.

## Completed milestones

Each record (scope, acceptance, candidate, checks, decisions and review wording)
moved verbatim from this file into the linked document on 2026-12-07.

| ID | What | Closed | Record |
|---|---|---|---|
| G0 | Clean-room process and licensing | user approval 2026-12-05 | [G0](docs/validation/G0-clean-room-licensing.md#milestone-record) |
| G1 | MLX Rust backend feasibility | review 2026-12-05 | [G1](docs/validation/G1-mlx-feasibility.md#milestone-record) |
| G3, G3a | Reference artifacts; tolerances frozen with amendments 1–3 | user freeze 2026-12-06 | [G3/G3a](docs/validation/G3-reference.md#milestone-records) |
| R1 | Block-level model specs | sanitization review 2026-12-06 | [R1](docs/validation/R1-block-reference.md#milestone-record) |
| G4 | Public contracts and workspace foundation | review 2026-12-06 | [G4](docs/validation/RESULTS.md#g4--public-contracts-and-workspace-foundation) |
| G5a | FLUX model store and conversion | review 2026-12-06 | [G5a](docs/validation/G5a-model-store.md#milestone-record) |
| G5b | FLUX BF16 pipeline; schema 4 amendment and teacher-forced freeze | user + review 2026-12-06 | [G5b](docs/validation/RESULTS.md#g5b--flux2-klein-4b-bf16-pipeline-matches-the-reference) |
| G5c | Daemon and CLI, first image; closes G5 | review 2026-12-06 | [G5c](docs/validation/RESULTS.md#g5c--daemon-and-cli-first-image-through-the-public-interface) |
| G6 | Z-Image plan, closure condition and closure | user 2026-12-06 / 2026-12-07 | [G6](docs/validation/RESULTS.md#g6--z-image-turbo-through-the-same-framework) |
| G6a | Z-Image model store and conversion | review 2026-12-06 | [G6a](docs/validation/G6a-model-store.md#milestone-record) |
| G6b | Z-Image BF16 pipeline; schema 5 amendment and teacher-forced freeze | user + review 2026-12-06 | [G6b](docs/validation/RESULTS.md#g6b--z-image-turbo-bf16-pipeline-matches-the-reference) |
| G6c | Two-model serving, switching and admission | review 2026-12-06 | [G6c](docs/validation/RESULTS.md#g6c--serve-z-image-through-the-daemon-and-cli-model-switching-and-admission) |
| R2 | Z-Image FP32 witness gap; residual accepted by the user | user 2026-12-07 | [R2](docs/validation/R2-zimage-fp32-gap.md#milestone-record) |

Decisions that frame later work: the Z-Image reference profile is the BF16-cast
transformer with the all-FP32 run as witness (G3a); `tolerances.toml` schema 4
(G5b, SHA-256 `a3845c57…`) and schema 5 (G6b, SHA-256 `34d99536…`) are the only
user-approved amendments; G6 closed on the user's acceptance of the TF32-disabled
FP32 residual (R2).

## Open items

Carried from G6 (schedule when the next milestones are planned):

1. Run the Engine's FP32 witness diagnostic with TF32 disabled (`MLX_ENABLE_TF32=0`)
   and record the setting with the results (R2).
2. 2048 capability versus budget: capabilities advertise 2048, but the default
   48 GiB budget always refuses it; successful 2048 runs needed explicit 56 GiB
   (FLUX) and 61 GiB (Z-Image) budgets on the 64 GiB reference Mac. Decide before
   Studio planning whether capabilities report the largest size admissible under
   the current budget, or clients handle the refusal.
3. Optional: align the Engine's rotary angle rounding with the spec'd FP64→FP32
   angle construction (R2: cosine-lane RMSE ≤1.5e-7; not the cause of the gap).

Still-open review follow-ups and limits (details in the linked records):

4. Re-run rule: any change to kernels, MLX version or op order re-runs the G3a
   acceptance for both models and re-measures admission peaks. Borderline passes
   expected to fail first: FLUX pear final RGB cosine (0.74% headroom), boat text
   encoder cosine (3.40%), Z-Image pitcher text-encoder p99 channel L2 (96.5% of
   its bar); FLUX 1024² admission margin is about 3% (G5b, G5c, G6b).
5. The admission planner stays conservative (G5c: 1536² estimate 48 GB vs 35 GB
   measured); calibrate when larger sizes matter (G5c, G6c).
6. Offline `resut model list`/`inspect` rehash every entry (29 s for both models);
   the daemon caches, so this affects only the CLI's offline path (G5a, G6a).
7. Seed-to-noise parity with the reference is not demonstrated; G3a replays
   serialized noise. Public seed repeatability is bit-exact (G5b, G5c).
8. Physical memory-pressure and disk-full stress are untested (G5c, G6c). The
   host-wide swap increase during the combined AT-02 replay is recorded as a
   Benchmark finding (G6c).
9. Store import duplicates the Hugging Face cache (user-approved 2026-12-07; schedule
   with the next Engine milestones). The importer copies original payloads into the
   store (ADR 0009: copied to independent files, sealed with mode 0400), about 42 GB
   for the two pinned models. Use an APFS clone (`clonefile`) when source and store
   share a volume, falling back to a byte copy otherwise. Keep sealing, SHA-256
   verification and MOD-006 immutability; a clone is copy-on-write, so later changes
   to or deletion of the cache file never alter the store copy. When implemented,
   record it in ADR 0009/0013 and add a test proving that a changed or removed source
   leaves the store intact.

## Retained local inputs (ignored, not in Git)

- `build/g6a-model-store` (FLUX + Z-Image, 77 GiB) and `build/g5a-model-store`
  (FLUX, 28 GiB): read by the opt-in model and daemon tests
  (`crates/flux/tests/model.rs`, `crates/resut/tests/daemon.rs`). The Benchmark plan
  (decision U5) proposes reading `build/g6a-model-store` as well.
- `artifacts/g3a`: the approved G3a handoff read by `g3a_reference_acceptance`.
- `build/native/` from `tools/native/setup`, and `build/target` as the active
  Cargo cache.
- Small review witnesses under `build/` (G5a/G6a evidence, G5b and G6b logs,
  `build/g6b-bisect/`) and `../logs/G5c-measure/`, `../logs/G6c-measure/` back the
  linked records.
