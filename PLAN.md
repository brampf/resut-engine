# PLAN — Resut Engine

Requirements: [docs/requirements/Resut_Engine_Requirements.md](docs/requirements/Resut_Engine_Requirements.md).
Roles and review flow: [AGENTS.md](AGENTS.md). Workspace and session setup:
`../WORKSPACE.md` (local, outside Git).

Status values: `todo` · `in-progress` · `review` (candidate named, Claude reviews) ·
`needs-user` (decision pending) · `done` · `blocked` (reason).

## Current state

**SW7 Swift Engine 0.7.0 · in progress, 2026-12-31.** All five models run in Swift.
Candidate `3e7822b`; numerical evidence on `0b092c7`, images identical.
[Final comparison with 0.5.1](docs/validation/SW-swift-engine.md#sw7--final-comparison-with-rust-051-2026-12-31).
Next: build variants and Studio acceptance, then the owner's decision on the
evidence tag before the [source switch](docs/validation/SW7-switch.md).

**SW5 Qwen-Image-2.1 · qualified, 2026-12-31.**
[Turbo and base handoff](docs/validation/SW-swift-engine.md#sw5--qwen-image-21).

**SW4 Z-Image-Turbo · approved with fixes, 2026-12-30.**
[Implementation and checks](docs/validation/SW-swift-engine.md#sw4--z-image-turbo).
Review 8 fixes are implemented. Rerun the 30 teacher pairs and trajectories on qk.

**Swift trajectory decision, 2026-12-30.** After seeing the results, the owner
approved comparison with Rust against FP32 at each stage for Z-Image, both
Qwen-Image models and FLUX 3. Require no worse mean absolute error, RMSE or
cosine distance. Rounded references can penalize a more accurate result.
Z-Image text missed with about 1/20 of Rust’s cosine distance. Klein keeps
its frozen gates. See [ADR 0038](docs/adr/0038-native-swift-engine.md).

**SW3 Klein service · approved, 2026-12-30.** Independent review 7 approved
the service after the coordinator’s host checks.
[ADR 0038](docs/adr/0038-native-swift-engine.md).

**Engine 0.5.1 — done, 2026-12-30.** Merged through `release/0.5.1`
into `main` and tagged `v0.5.1`, as the user approved. It was prepared
as 0.6.0. The user chose 0.5.1 on 2026-12-30 because every change since
0.5.0 is compatible under REL-002.
The [release notes](docs/validation/0.5.1-release-notes.md) cover the
Z-Image speedup, APFS cache-load recovery and Turbo qualification.

Headless formatting and both locked all-target Clippy feature sets
passed. Locked workspace tests with an empty Hub passed with defaults
(178 passed) and without defaults (176 passed). Both had zero failures
and 39 opt-ins ignored. Both schema exports matched all 22 checked-in
documents byte for byte. CLI, IPC, discovery and the checked-in schemas
match `v0.5.0`. These checks ran before the version number changed from
0.6.0 to 0.5.1. The known `store_in_use` test flake did not recur.
The sandbox denied the priority adjustment requested through `nice`.
The checks ran at their inherited priority.

Claude reviewed the candidate without findings. The
[final release checks](docs/validation/0.5.1-release-notes.md#final-release-checks)
passed on a clean clone of `6e17158` and on the reference GPU.

**T2 Qwen-Image-2.1-Turbo numerical qualification — done, 2026-12-30.**
The user approved the Turbo-only rule on 2026-12-30 after reviewing
the results. The FP32 trajectory and isolated BF16 gates use the
pinned T2 evidence and capped native step-1 exception. All five
earlier FP32 controls were within the new ceiling. The BF16 free
trajectory exceeded 128 of 475 historical proposed limits and
remains report-only. The arithmetic source of the native BF16
offset remains open.
[T2 decision, results and replay commands](docs/validation/T2-qwen-turbo-qualification.md)

Both gates passed for all five cases in review on `728cc89`, with the
four capped exceptions. Repeats were bit-identical.

**P8 Z-Image-Turbo terminal step — done, 2026-12-30.**
CPU checks, GPU parity and review passed. All compared PNGs match 0.5.0
byte for byte.
[P8 validation](docs/validation/P8-z-image-terminal-step.md)

**Engine 0.5.0 — done, 2026-12-29.** Merged through `release/0.5.0`
into `main` and tagged `v0.5.0`, as the user approved. Checked candidate
`d1bf846`, followed only by this record. Claude reviewed the code since `v0.4.0`
for this release and found no blockers. The
[release notes](docs/validation/0.5.0-release-notes.md) cover full-model
serving, Qwen Turbo, FLUX 3 acceleration and staged weight loading.

Headless formatting and both locked all-target Clippy feature sets
passed. Locked workspace tests with an empty Hub passed with defaults
(156 passed) and without defaults (154 passed). Both had zero failures
and 35 opt-ins ignored. Both schema exports matched all 22 checked-in
documents byte for byte. The checked-in schemas match `v0.4.0`.
Turbo's independent numerical qualification was open at 0.5.0 and
completed in T2. Other hardware remains unverified.

The [final release checks](docs/validation/0.5.0-release-notes.md#final-release-checks)
passed on a clean clone and on the reference GPU.

**P7 repeat jobs as fast as the first — done, 2026-12-29.**
Claude accepted candidate `8a22322` on `m/p7-repeat-jobs` with no
blocking findings. Implementation commit `a9df5b5` is based on
`32c8d8b`. Qwen Turbo, Qwen base and FLUX 3 read each stage directly
into MLX memory under the existing admission budgets and allocator
cache limit. [ADR 0037](docs/adr/0037-staged-direct-weight-reads.md)

Sandboxed formatting, Clippy and locked empty-Hub CPU tests passed
across six configurations (154–160 passed, 35 opt-ins skipped in each).
Both schema exports matched all 22 documents in the checkout and at
`v0.4.0`. Claude repeated formatting and the default workspace suite
(156 passed). The Turbo invariants smoke and five-model switch passed.

Four consecutive 1024² Turbo jobs took 35.7–37.1 s. The mapped loader
took about 40 s on its first T1 run and a median of 52.6 s on later
jobs. The slight upward drift in later denoising steps seen in phase 1
did not recur across the four final jobs. All reviewed PNGs matched
the mapped loader byte for byte, including the 174.1 s Turbo run at
2048². [Final P7 validation](docs/validation/P7-repeat-jobs.md#final-gpu-review)

**T1 Qwen-Image-2.1-Turbo — done, 2026-12-29.**
Claude accepted candidate `0d7154a` on `m/t1-qwen-turbo` with no blocking
findings. Implementation commit `52a6c12` is based on `28246e1`.
The decision owner selected the eight-step Turbo pin as the recommended
Qwen model after using the 40-step base. Both serve from separately
verified snapshots. Turbo uses the published fixed sigma grid and widens
its BF16 decoder to FP32. The base evidence and revision 1 schemas are
unchanged. [ADR 0036](docs/adr/0036-qwen-image-turbo.md)

The headless tier passed formatting, six all-target Clippy configurations
with warnings denied, and locked workspace tests with an empty Hub
(151 default, 149 no-default, 35 opt-ins compiled and ignored in both).
Both schema exports matched 0.4.0. The independent metadata-only tokenizer
test passed with both pinned processor files.

Claude repeated formatting and the default workspace suite (151 passed).
The Turbo GPU smoke and five-model switch passed, including identical
repeat PNGs, cancellation and recovery. Cold Turbo runs took 39.9 s and
40.3 s at 1024² and 183.1 s at native 2048². T2 later completed independent
reference captures and numerical qualification. P7 identified mapped page
refaults as the main startup cost in the same-daemon slowdown.
[T1 validation](docs/validation/T1-qwen-turbo.md#measured-gpu-results)

**E7 full models only — done, 2026-12-29.**
Candidate `affd6b6` on `m/e7-full-models-only` from `62a2219`.
Claude found that Studio's live inventory lost retired rows. The
correction reports them in capabilities alongside list and inspect.
Generation profiles, precision and admission describe BF16.
The decision owner retired Engine-produced U8 and U4. Generation and
acquisition use full pinned weights with the established runtime
arithmetic. Retired private versions remain visible and individually
removable. BF16 can come from the store or Hub beside either retired slot
layout. [ADR 0035](docs/adr/0035-full-models-only.md) records the
lower-memory tradeoff and the revision 1 compatibility decision.

The headless tier passed formatting and all-target Clippy with warnings
denied for default, no-default, explicit telemetry, profiling, diagnostics
and all features. The locked empty-Hub workspace suite passed 147 tests
with defaults and 145 without defaults, with 33 opt-ins compiled and
ignored in each. Synthetic regressions cover live and offline inventory,
legacy slots, BF16 discovery and reuse, targeted removal and retired
precision refusal. Both schema exports matched the checked-in schemas
and `v0.4.0` byte for byte. The frozen tolerances and reference fixtures
are unchanged.

Claude reviewed `affd6b6`, repeated formatting, Clippy and the default
workspace suite (147 passed), and ran the
[GPU checks in order](docs/validation/engine-development.md#e7-gpu-review).
All 30 passed on the reference Mac, including the native 2048² jobs of
FLUX.2, Z-Image and Qwen. One 512² PNG per model matched `62a2219` byte
for byte. On a disposable copy of a real 8-bit store, list reported both
retired versions beside ready BF16 models, conversion to U8 was refused,
and removing the FLUX.2 version left everything else in place.

**P6 accelerated FLUX 3 products — done, 2026-12-29.**
Claude reviewed `945a76f` and all GPU checks passed. The decision owner
then limited acceleration to images through 2,088,960 pixels (1920×1088)
at any aspect ratio. Larger images use exact products because one of
three comparisons at 2560×1440 lost a fine detail with acceleration.
Claude reviewed the limit in `fe55bd7`. Images on both sides of it match
the comparison images byte for byte. [ADR 0034](docs/adr/0034-flux3-accelerated-products.md)
records the policy. [P6 validation](docs/validation/P6-flux3-accelerated.md)
lists the checks and comparisons.

**E6 model tests use the Hugging Face cache — done, 2026-12-29.**
Candidate `ed16fb8` on `m/e6-cache-tests` over `4ad330f`. The BF16 model
and daemon tests and the native measurement scripts read the pinned
FLUX.2, Z-Image and FLUX 3 snapshots through the daemon's own loading
path. Product code, fixtures, expected hashes and tolerances are
unchanged. Packed U8 and U4 tests keep their stores.

Claude reviewed the change. Formatting, Clippy and the workspace suite
passed without Metal. On the reference Mac all 18 changed GPU tests
passed, including both native 2048² jobs and the FLUX 3 replay, and
`public_observability_variants` also passed in the minimal, profiling
and diagnostics builds. `measure-daemon klein` completed from the cache.
`measure-mcp.rb` had a syntax check only.

**P5 fused denoiser arithmetic — done, 2026-12-29.** Candidate
`0df1605` on `m/p5-fused-denoisers` over `v0.4.0`. Shared BF16 fusion
reduced QHD job time for Klein, Z-Image and Qwen by 4.5%, 6.9% and
6.6%. The bounded overlap experiment did not reliably clear 2% and
was left out. [Measurements and limits](docs/validation/P5-fused-denoisers.md).

Formatting, six Clippy configurations, both workspace CPU suites and
schema comparisons passed. Exact CPU and Metal operation tests, all
four public BF16 comparisons, packed checks, the three non-native
frozen suites and cancellation with recovery passed. All compared
PNGs matched the release. The existing pitcher exception applies.
Native 2048² was skipped. Qwen QHD has one pair.

Claude reviewed the code and evidence, repeated Clippy and the default
workspace tests, and accepted the change for a merge into `main`.
The GPU performance state observed in the Qwen QHD run remains unexplained.
P7 addressed the separate startup and repeat-job loading cost.

**Engine 0.4.0 — done, 2026-12-29.** Merged through `release/0.4.0`
(`ca00b0d`) into `main` and tagged `v0.4.0`. The first merge had the
same tree as the reviewed branch. Formatting, both Clippy feature sets and the full workspace tests passed there (148
default, 146 minimal). The product code is unchanged since the tested
build `62eb088`. The [source candidate](docs/validation/0.4.0-release-notes.md)
is `6d1c2ea` plus the completed visual record on `m/q2-qwen-image`.
Formatting, six Clippy configurations, focused CPU tests, both workspace
feature sets and both schema comparisons passed. The enforcing
replay passed its [crate checks and two GPU cases](docs/validation/Q3-qwen-image-inference.md#frozen-replay-checks--2026-12-29).

Claude verified GPU causality and four deterministic cases on `05ce1db`.
The [FP32 controls](docs/validation/Q3-qwen-image-inference.md#diagnostic-results)
on `47cc74f` support BF16 rounding through text conditioning as the main
contributor to the pitcher exceedance. The [native comparison](docs/validation/Q3-qwen-image-inference.md#native-2048-and-overall-result)
had zero exceedances in one free run. On 2026-12-29 the user froze the
[Qwen trajectory tolerances](docs/validation/tolerances-qwen.toml) exactly
as proposed. Overall, 1 of 325 comparisons exceeded its ceiling. The user
accepted the pitcher step-zero cosine distance as a documented exception
up to the recorded value. The ceiling is unchanged. Teacher-forced
distances still have no verdict.

Claude's [Q4 checks](docs/validation/Q4-qwen-image-qualification.md) on
`b25f8f7` passed the 0.3.0 PNG regression, four-model switching, repeat
generation, cancellation and recovery. All eight sizes and the 8,191-token
2048² capacity run completed within 30 minutes per job. The latter took
1,002 seconds, with a 22.03 GB MLX peak against a 49.74 GB plan. The
Engine refused 8,192 before generation. `16b4517` corrected download help
and `13ffc8c` corrected the driver's expected refusal text.

Both QHD images failed prompt instructions at seed `2a` (two violins
and a cyclist riding the wrong way). Direction and posture varied with
seed at smaller sizes as well. The sample cannot establish relative
reliability by size.

The clean 0.4.0 build from `62eb088` repeated the PNG regression, switching,
cancellation and recovery checks. Studio 0.4.0 passed its live check
against that build with all four models, and its UI journeys.

On 2026-12-29 the user authorized the `v0.3.0` and `v0.4.0` tags. They
precede publication because hosted checks run only while the repository
is public. The tags rest on local checks.

**Engine 0.3.0 — done.** Tagged `v0.3.0` on 2026-12-29.
N2 through N5 and E5 are accepted. The [release notes](docs/validation/0.3.0-release-notes.md)
cover the three models, gated FLUX 3 installation and measured limits.
The earlier 0.1.0 candidate was never published separately.

Studio 0.3.0 integration passed against this build with all three models.

**Release decision** On 2026-12-29 the user authorized the tag. It precedes
publication because hosted checks run only while the repository is public.
The tag rests on local checks. The user still decides on publication.

## Completed milestones

**Q2 Qwen-Image-2.1 store and CPU inputs — done.** Claude accepted
`5be94d9` and `67abaeb` and ran the [full snapshot check](docs/validation/Q2-qwen-image-store.md#claudes-full-snapshot-check).
All 27 files verified, totaling 33,131,616,761 bytes across the snapshot.
Seven shards supplied 822 active tensors totaling 30,379,334,224 bytes.
[ADR 0032](docs/adr/0032-qwen-image-inputs.md).

**Q1 Qwen-Image-2.1 research — done.** The [CPU handoff](docs/validation/Q1-qwen-image-reference.md)
at `6c9d62c` supplies the pinned contract, tensor roles, file inventory,
rights findings and deterministic inputs. The corrected reference and
image review are complete. The trajectory freeze is recorded above.

**E5 Use the Hugging Face cache directly — done.** Candidate `bb9fe9f` on
`m/e5-cache-models`, merged into `release/0.3.0` with the owner's approval
on 2026-12-20. Complete pinned snapshots serve BF16 without import or
conversion. Claude's review, the CPU suite, 2,465 identical active tensors
and byte-identical PNGs for all three models passed. The 0.4–0.9 GB higher
footprint of FLUX.2 Klein and Z-Image is accepted and unexplained.
[ADR 0031](docs/adr/0031-hugging-face-cache.md),
[validation](docs/validation/E5-cache.md).

**N5 FLUX 3 image sizes — done.** Candidate `1e5c078` on
`m/n5-flux3-sizes`. All three models use the same 256–2560 side range
in multiples of 16 with a 4,194,304-pixel cap. The
[N5 sweep](docs/validation/N5-flux3-sizes.md) includes both QHD
orientations and 2048² with 8,192 rendered tokens under the default
48 GiB budget. [ADR 0030](docs/adr/0030-flux3-sizes.md) explains
the area charge and decoder margin.

Formatting, four Clippy variants, both workspace tiers, admission,
schema comparisons, public switching and cancellation, four PNG
identity controls and all 260 frozen comparisons passed. Claude's
[review](docs/validation/N5-flux3-sizes.md#independent-review) passed. One seed per scene
does not qualify every composition or aspect ratio. The maximum
request took 23 min 41 s on the reference machine.

**N4 FLUX 3 Image Klein inference and long prompts — done.** Claude
accepted the FP32 profile at `6a46198` and the prompt limit at
`5e83461`. [N4 evidence](docs/validation/N4-flux3-inference.md#long-prompts)
includes all 260 frozen comparisons, 8,192 rendered tokens at 1024²,
three-model switching, cancellation and PNG identity. Teacher-forced
limits remain proposals.

**N3 FLUX 3 Image Klein store and CPU inputs — done.** Candidate `2309c3a` on
`m/n3-flux3-store`. [Review and real conversion](docs/validation/N3-flux3-store.md#independent-review)
passed. N4 registered the model.

**N2 model registry — done.** Candidate `a818632` on `m/n2-model-registry`.
[Review and GPU regression](docs/validation/N2-model-registry.md#independent-review)
passed, with byte-identical images for both original models.

**N1 FLUX 3 Image Klein reference — done.** The user approved the frozen
ceilings and the build on 2026-12-19. [Reference record](docs/validation/N1-flux3-reference.md).

**P4 QHD — done.** The user approved the local merge into
`release/0.1.0` on 2026-12-19. Candidate `a89106a` includes decoder `bdbcfc1`.
Both BF16 models ran 2560×1440 and 1440×2560 at the reference Mac's
default budget. Klein met the timing and footprint criteria. Z-Image
missed the initial warm timing limit and met it on retry.
CPU tests, schemas, four builds, both frozen BF16 suites and public
two-model acceptance passed. Claude's review of the code, images and
[measurements](docs/validation/P4-qhd.md) found no blocking code defect.
The user chose QHD for both models with Z-Image's
[edge deterioration](docs/validation/P4-qhd.md#independent-review)
documented. R4 found the same defects in the
[original implementation](docs/validation/P4-qhd.md#reference-comparison-at-qhd).

**P3 shared decoder peak — done, goal unmet.** The physical footprint goal was
not reached. No schedule saved 1 GiB over `f35aa62` on both models. Its
commits through `67c549d` merged with P4, which builds on them for QHD. [Experiment](docs/validation/P3-decoder-peak.md#physical-footprint-experiment).

Feasibility gates G0–G3, research handoffs R1–R2 and development milestones G4–G6
are done and merged to `main` (last closing commit `c5b8643`, 2026-12-07). The
Engine began serving the pinned FLUX.2 Klein 4B and Z-Image-Turbo BF16 pipelines
through one local daemon and CLI within the frozen BF16 tolerances. G8 added
8-bit (G8b, schema 7) and 4-bit (G8c, schema 8) modes for both models. E7
retired those modes and kept inventory and removal for existing versions.
Milestones G7a–G8c and R3 below were approved by the user on 2026-12-08
(plan "Approve", D1 "Add admissible max", D2 memory before MCP,
D3 "≤ MFLUX, no slowdown"). G7a, R3, G8a, G7b, G7c, G8b and G8c are done and
merged; G7 and G8 are closed. The user closed G8 on 2026-12-14 ("Close G8 now")
without Benchmark 4-bit workloads; 4-bit trade-offs rest on the G8c sequential
cohorts.

G9b is done, with deliberate physical pressure refusal recorded as
unqualified. [G9b completion results](docs/validation/G9b-completion.md). G9c is
done: the [clean-account install](docs/validation/G9c-install-journey.md#clean-account-result)
passed, including image generation. On 2026-12-18 the user decided that the Engine is
released as source only. G10 part A is done: a clean account built the Engine from the
README and reproduced the reference image. Part B, publication, waits for the user.
The P0 Studio milestones are done.
Hosted CI runs only once the repository is public (user decision, 2026-12-18); until
then the checks run on the reference Mac. E2 and Studio S1–S3 are done; the source-only
decision retires E2 and Studio S3, and Studio S4 became a small milestone for
source-built Engines. Studio is source-only too, which retires S5.
Packed-mode timing and workload follow-ups in G8 are closed by E7's
retirement decision. P7 covers staged load time for Qwen and FLUX 3.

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

## Milestones G7–G8 (approved by the user 2026-12-08)

Requirement phases 6–7 (§15): observability, MCP and the published evidence schema
(G7), then validated quantization and evidence-driven optimization (G8). Release
(G9/G10) and Studio stay out of scope. Same rules as G4–G6: Codex implements on
`m/<ID>-…`, research stays clean-room on `r/<ID>-…`, Claude reviews every milestone,
GPU sessions run unsandboxed only after the user confirms, frozen tolerances change
only by the user's decision.

**Benchmark rule for every milestone that can change speed or memory (G8a–G8c, and
G7b for overhead):** before measuring, write the thresholds (noise floor from the
Benchmark's identical-build runs, about 2% warm time, and the milestone's target) into
the milestone record; then run the Benchmark ABBA build-versus-build suite with the
previous `main` build as baseline and the candidate as treatment, and attach the
`compare` verdicts. Any change to kernels, MLX version or op order also re-runs the
G3a acceptance for both models (open item 4).

### Decisions (user, 2026-12-08)

- **D1 — 2048 capability versus budget — decided: add admissible max.**
  *Recommendation:* keep each model's static maximum in capabilities (what the model
  supports) and add an additive field with the largest square size admissible under
  the daemon's current budget and residency, computed by the admission planner.
  Clients then see both and no request is advertised that is always refused.
  Alternatives: lower the advertised maximum to the default-budget limit, or leave
  capabilities unchanged and let clients handle `resource_refused`. Implemented in G7a.
- **D2 — Order: memory optimization before MCP — decided: G7a → G8a → G7b → G7c (approved with the plan).** §15 puts MCP (G7) before
  optimization (G8), and the optimization loop names MCP as the evidence channel.
  The Benchmark already measures the public CLI externally, and memory is the clear
  first target (Engine about 15 GiB vs MFLUX 11.1 GiB at Klein 512² 4 steps, while
  fastest at 3.40 s vs 4.30 s). *Recommendation:* run G8a right after G7a, then G7b/G7c.
  Alternative: strict §15 order (G7a → G7b → G7c → G8a).
- **D3 — Memory target for G8a (OD-08) — decided: ≤ MFLUX, no slowdown.**
  *Recommendation:* Klein 512² 4-step daemon peak footprint at or below MFLUX's
  11.1 GiB, with warm median time not worse than the noise floor (2%) against the
  current 3.40 s, and every frozen G3a bar still passing. The same no-regression
  rule applies to Z-Image, whose own memory baseline is measured first in G8a.

- **G7a revision 1 schemas.** The user approved the prepublication additions
  `admissible_max_square`, `measurement_lease` and the `measurement_lock`
  IPC command on 2026-12-08. Revision 1 stays in use and clients refresh
  their schema copies.

### G7a — Store, evidence and lease interfaces (Benchmark follow-ups)

- **Status:** done (merged 2026-12-08) · **Role:** Codex implementation session · **Branch:** `m/g7a-interfaces`
- **Claude review:** approved `219e41f` after one correction round (revision 2 job ID
  scoped to Engine producers). User decision 2026-12-08: the new optional fields in
  revision 1 closed shapes need no migration (nothing published); clients refresh
  their schema copies. Full suite on the merge candidate: pure fmt/Clippy/tests and
  all README GPU tiers (synthetic Metal, both model suites with G3a acceptance,
  Z-Image lib, TF32-off FP32 witness, release daemon tests) passed.
- **Benchmark acceptance (closed 2026-12-08):** Benchmark M10 (Benchmark main
  `c4c05fc`) vendored the v1 schemas and the v2 evidence schema byte-identical to
  `7c7e9c5`. Its validator returned the labelled result on all 105 Engine fixture
  cases (94 v1, 11 v2). It exported and verified a revision 2 external-producer
  bundle for an MFLUX trial (no `job_id`) and a revision 2 Engine bundle with
  `producer.job_id`. A one-byte change was rejected as `integrity_failed`. No
  Engine defect was found. The measurement lease is adopted by the Benchmark's
  Engine adapter; its first real use is the G8a build-versus-build run.
- **Candidate:** `58f393ed81b0f8b70b2a19ae9892f730ea9a4b14`.
- **Claude review of `3a896f0`:** the follow-up puts the required job ID
  in the revision 2 Engine producer case. External producers identify
  the trial with the run and trial IDs and omit the job ID.
- **Checks:** reran pure fmt, all-target Clippy and the workspace suite
  on the follow-up. All 44 tests passed, including revision 2 schema
  and Rust conformance. The previous candidate `4e5b936` passed both
  retained store receipts and the Reference Mac opt-ins for synthetic
  Metal, both G3a model suites, FLUX store smoke, both default diagnostics,
  the isolated TF32-off replay, and all four release daemon tests. All
  555 frozen G3a gate lines matched the G6c replay. Warm offline list
  took 0.01–0.26 s on the read-only G6a store. The follow-up changes the
  evidence contract and documentation, so the prior Metal results apply.
  See [G7a results](docs/validation/RESULTS.md#g7a-store-evidence-and-lease-interfaces).
- **Known limits:** cross-volume fallback was exercised through a synthetic
  error fixture. Offline verification requires a full rehash on a cold
  cache, mismatch or explicit `--rehash`. Engine-owned external bundle
  fixtures passed both validators. G7a acceptance still requires the
  separately produced and validated Benchmark fixture.
- **Outcome:** smaller store footprint, faster offline listing, and the two Engine-side
  interfaces the Benchmark is waiting for.
- **Do:**
  - APFS clone import (open item 9): `clonefile` when source and store share a
    volume, byte-copy fallback otherwise; sealing (0400), SHA-256 verification and
    MOD-006 immutability unchanged; ADR 0009/0013 updated; a test proves a changed or
    removed source leaves the store intact.
  - Offline `model list`/`inspect` (open item 6): reuse verified results while file
    identity (inode, size, mtime) is unchanged; full rehash on demand and on any
    mismatch.
  - Evidence bundle revision 2 (U2, MCP-005): a provider-neutral producer identity so
    non-Engine trials can be exported without fabricated Engine fields; revision 1 stays
    readable; published conformance fixtures cover acceptance and rejection.
  - Measurement lease (U6, REL-014): a documented lock that a measurement session holds
    while generation continues, that blocks activation and maintenance but not jobs,
    reported in `status`, released on holder exit or expiry.
  - D1 as decided by the user.
  - FP32 witness diagnostic with TF32 disabled (open item 1), setting recorded.
- **Acceptance:** pure suite; clone and fallback tests; a bundle revision 2 fixture
  produced and validated by the Benchmark for a non-Engine provider; lease fixtures
  (held during a generating run, competing activation deferred, holder crash); offline
  list under 2 s with unchanged files; G3a acceptance unchanged (no numerics change).
- **Stop:** contract changes beyond additive fields go to the user.

### G8a — BF16 memory reduction (evidence-driven)

- **Status:** done (merged 2026-12-08) · **Role:** Codex implementation session · **Branch:** `m/g8a-memory`
- **Candidate:** `37447eb` (records below written before the history rewrite cite
  `03e7353` for it and `7c7e9c5` for the baseline `4bc95a1`; see
  [history rewrite map](docs/provenance/history-rewrite.md)). Merge candidate `0c9cf48`.
- **Claude review:** approved. Klein's sealed BF16 text-encoder shards are mapped
  read-only from the store under the daemon's read lease, and admission still
  charges the full weights. The shared allocator cache cap went from 512 to
  384 MiB. Both G3a suites matched the baseline byte for byte. Full suite on
  `0c9cf48`: pure fmt, Clippy and tests, and every README GPU tier (synthetic
  Metal, both model suites with G3a acceptance, Z-Image lib, TF32-off FP32
  witness, release daemon tests) passed.
- **Benchmark build-versus-build (2026-12-08, user-confirmed, real tier, ABBA,
  keep-awake, GPU lock and measurement lease held in all 8 blocks):** baseline
  `4bc95a1`, treatment `0c9cf48`. Klein 512², 4 steps (compare verdict improved,
  5% budgets): warm median 3.248 → 2.957 s (−9.0%), daemon peak physical
  footprint 14.93 → 9.03 GiB (highest treatment trial 9.11 GiB, at most 11.1 GiB),
  daemon RSS 13.29 → 7.49 GiB, MLX allocator peak unchanged at 15.33 GiB,
  model-cold time 13.76 → 13.96 s (+1.5%). Z-Image 512², 9 steps (observation
  study; the Benchmark has no Z-Image verdict yet): warm median 7.602 → 6.927 s
  with non-overlapping ranges, peak footprint 20.63 → 20.61 GiB, RSS 19.04 → 19.03 GiB.
  Every trial was ok, with no host compromise, no swap growth and normal pressure.
  D3 is met.
- **D3 thresholds (declared before candidate measurements):** FLUX.2 Klein at
  512×512 and 4 steps through `resut` and `resutd`: daemon lifetime maximum
  physical footprint ≤11.1 GiB and warm median ≤3.468 s (3.40 s × 1.02).
  Z-Image at 512×512 and its default steps: daemon peak at or below its
  measured baseline on `7c7e9c5`, with warm median within 2% of that baseline.
  Both models must pass all frozen G3a schema 5 bars without numerical change.
- **Baseline (`7c7e9c5`):** Klein 15.22 GiB and 3.41 s warm median.
  Z-Image 20.96 GiB and 7.65 s warm median. Z-Image's resulting ceilings are
  22,509,894,896 bytes and 7.803 s. The release build and pure fmt, all-target
  Clippy and workspace tests passed on the baseline code.
  See [G8a results](docs/validation/RESULTS.md#g8a-bf16-memory-reduction).
- **Outcome:** Klein peak 15.22 → 9.13 GiB, warm median 3.41 → 2.89 s,
  cold 14.17 → 14.57 s. Z-Image peak 20.96 → 20.69 GiB,
  warm median 7.65 → 6.96 s, cold 27.39 → 25.72 s.
  Both models met D3. The candidate maps sealed Klein BF16 text weights
  and uses a 384 MiB shared cache cap. The planner charges full weight
  bytes and reserves 5 MiB for Klein mapping prefixes.
- **Checks:** pure fmt, all-target Clippy and workspace suite passed.
  On the reference M5 Pro, every README `RESUT_GPU_TESTS=1` command
  passed under the shared lock. Both frozen schema 5 suites and both
  512² PNG hashes matched their baseline measurements. All measured
  admission peaks stayed below estimates, including the two explicit-budget
  2048² runs. The public suite observed refusal before allocation.
- **Limits:** timing and daemon physical footprint are from the pinned 512²
  pear workload on the reference Mac. The reviewer owns the Benchmark
  comparison. Rotary alignment was left for a separate numerical change.
- **Do:** measure both baselines through the Engine daemon and CLI first; profile where the
  Klein peak comes from (resident text encoder during denoising, VAE workspace,
  allocator cache, intermediate lifetimes); change one hypothesis at a time (e.g.
  component residency per stage, earlier release of intermediates, chunked VAE
  decode where it is exact); recalibrate the admission planner from the new measured
  peaks (open item 5) while keeping refusal before allocation; fold in the optional
  rotary-angle alignment (open item 3) only if the G3a re-run is happening anyway.
- **Acceptance:** Engine baseline and candidate measurements with the predeclared
  thresholds; reviewer-owned Benchmark build-versus-build verdict; G3a acceptance for both models with all frozen bars;
  measured peaks never above the admission estimate (release blocker 4); daemon and
  CLI suites.
- **Stop:** a frozen bar fails → evidence and `needs-user`; a speed/memory trade-off
  outside D3 goes to the user.

### G7b — Instrumentation build variants and telemetry (OBS-001…009)

- **Status:** done (merged 2026-12-14) · **Role:** Codex implementation session · **Branch:** `m/g7b-observability`
- **Claude review (2026-12-14):** approved, no blocking findings. Candidate
  `813f962`, merge candidate `ad68996` (same code; the records after it only
  touch docs). Minimal compiles out every collector, and the model pipelines
  are unchanged apart from `cfg`-gated trace calls. Standard keeps the G8a
  per-job counters (MLX allocator, admission plan, pressure and swap, model
  loads) and adds bounded stage timings with drop and failure counts.
  Reviewer checks on `ad68996`: fmt, all-target Clippy for Minimal and
  Research, and the workspace tests passed. The GPU suite results on
  `813f962` recorded below are reused.
- **Paired Benchmark acceptance (2026-12-14, user-confirmed, real tier,
  ABBA, 2 rounds, keep-awake, GPU lock):** Benchmark thresholds
  `suites/thresholds/engine-g7b-overhead.toml`, committed before measurement.
  Baseline is the G8a release build `0c9cf48`, which has the same code as `bba0e28`.
  Medians are baseline → candidate, with the upper bound of the bootstrap
  ratio interval in brackets:

  | Variant | Model | Warm median (s) | Daemon peak footprint |
  | --- | --- | --- | --- |
  | Minimal | Klein | 3.013 → 2.999, −0.5% [1.015] | −0.0% [1.006] |
  | Standard | Klein | 2.996 → 3.036, +1.3% [1.030] | +0.1% [1.010] |
  | Minimal | Z-Image | 7.174 → 6.938, −3.3% [0.986] | +0.1% [1.004] |
  | Standard | Z-Image | 7.140 → 6.931, −2.9% [1.007] | +0.0% [1.004] |

  In every gating row, the warm-time upper bound is within +3% and the footprint upper bound within +2%: **gate met**.
  The Z-Image warm rows read `inconclusive` only because the interval
  crosses the *lower* (faster) budget bound. Minimal reports no MLX
  allocator counters by design, so its `mlx_peak_bytes` rows are
  `inconclusive` without samples. Informational Observable and Research runs
  stayed within +3% warm time and +0.4% daemon footprint for both models.
  Their CLI client footprint grew about 350 KB (+4–10% of 3.5 MB), which is not
  part of the gate. All 28 outputs per run, baseline and candidate,
  matched one PNG hash per model. The first attempt at the four gating runs
  was refused before any block (an active wallpaper process) and was rerun
  unchanged. The earlier sequential and interleaved development deltas
  (+3.45% / +2.96% Minimal Z-Image) were not reproduced under pairing.
  Evidence: Benchmark `build/g7b/` (ignored), run IDs `276c0526…`, `eb3818cc…`,
  `a21b9aac…`, `4f7b6f65…`.
- **Optional follow-ups (not blocking):** with `RESUT_TRACE_EVERY` above 1,
  unsampled jobs report no measurements at all, including the G8a standard
  counters; document this, or keep the fixed counters on every job.
  `RESUT_TRACE_CAPACITY` accepts only 128, so it is effectively a constant.
- **Original development thresholds (predeclared in `48e30e1`):** relative to G8a main (`bba0e28`),
  Minimal and Standard may increase warm median public CLI time and daemon
  lifetime peak physical footprint by at most 2% each, for each pinned 512²
  pear workload at its default step count. Observable and Research use the
  same 2% time and footprint thresholds as informational comparisons.
  The reviewer owns the authoritative paired Benchmark measurements.
- **Corrected authoritative budgets (reviewer decision):** the reviewer-owned
  paired Benchmark ABBA comparison against G8a main (`bba0e28`) allows at
  most +3% warm median time and +2% daemon peak physical footprint in Minimal
  and Standard. Observable and Research results are informational. The
  original 2% time bar overlaps the observed spread between identical-build
  medians at n=10. The authoritative paired run supersedes the sequential
  development stop and still gates acceptance. The interleaved Engine
  re-check is diagnostic evidence.
- **Stop evidence:** on candidate `813f962`, the Minimal Z-Image 512² warm
  median was 7.19 s versus 6.95 s on G8a main `bba0e28` (+3.45%, ceiling
  7.089 s). Its peak footprint was 22,214,933,768 bytes (+0.04%). Klein was
  2.93 s versus 2.99 s (−2.01%), with a peak of 9,807,993,696 bytes (−0.06%).
  Both Minimal PNG hashes matched their baseline on every trial. This was
  a sequential Engine development run. The authoritative paired Benchmark
  verdict is pending. See [measurements and receipts](docs/validation/RESULTS.md#g7b--instrumentation-build-variants-and-telemetry).
- **Interleaved development re-check (Z-Image Minimal):** A1/B1/B2/A2 warm
  medians were 7.02 / 7.15 / 7.11 / 6.92 s. With ten warm requests per
  build, the pooled medians were 6.925 s on G8a and 7.130 s on Minimal
  (+2.96%). Peak footprint rose 0.01%. All 24 PNG hashes matched G8a.
  The re-check was below the +3% diagnostic trigger.
- **Remaining development cohorts:** Standard warm medians were 2.95 s
  (−1.34%) for Klein and 6.95 s (0.00%) for Z-Image. Observable recorded
  3.01 s (+0.67%) and 7.25 s (+4.32%). Research recorded 3.01 s (+0.67%)
  and 7.28 s (+4.75%). All 36 PNG hashes matched G8a.
  [Full measurements and footprint deltas](docs/validation/RESULTS.md#g7b--instrumentation-build-variants-and-telemetry).
- **Checks on `813f962`:** pure fmt, all-target Clippy for each feature
  set, workspace tests, all four clean release builds, and Minimal dependency
  and symbol inspection passed. All five README GPU commands passed,
  including both 2048² fits and the TF32-disabled witness. Both G3a suites
  matched all 573 G8a rows byte for byte. The daemon fixture passed across
  all four variants, including a saturated Research terminal event.
  The G8a CLI read the Research result through the existing contract,
  and the private store pruned the expired diagnostic job on restart.
- **Review candidate:** `813f962`. Build the four executable pairs with
  the commands below from a clean checkout of that commit. The paired
  Benchmark remains the acceptance gate. [ADR 0017](docs/adr/0017-observability-builds.md)
  describes the host profiling and unavailable Metal device timestamps,
  individual allocator lifetimes and serving-time reference deltas.

  ```sh
  . ./tools/native/env.sh
  cargo build --locked --release -p resut --bins --no-default-features --target-dir build/variants/minimal
  cargo build --locked --release -p resut --bins --no-default-features --features telemetry --target-dir build/variants/standard
  cargo build --locked --release -p resut --bins --no-default-features --features profiling --target-dir build/variants/observable
  cargo build --locked --release -p resut --bins --no-default-features --features diagnostics --target-dir build/variants/research
  ```

- **Outcome:** Minimal, Standard, Observable and Research builds from one commit; the
  minimal build carries no project instrumentation.
- **Do:** compile-time removable collectors (OBS-001); runtime toggles and bounded
  buffers with drop counts (OBS-003); standard telemetry (OBS-004), profiling and opt-in
  diagnostics (OBS-005, OBS-007); execution-plan trace (OBS-006); build identity
  already present (OBS-009) extended to feature flags.
- **Acceptance:** same-commit feature matrix builds; dependency/symbol inspection of the
  minimal build; Benchmark same-commit paired runs give the overhead per variant
  (OBS-008) with thresholds written first.
- **Stop:** a breach of the corrected authoritative budgets in Minimal or
  Standard goes to the user. Investigate or record a Minimal Z-Image warm
  delta above +3% in the interleaved development re-check.

### G7c — Read-only MCP server `resut-mcp` (MCP-001…006); closes G7

- **Status:** done (merged 2026-12-14) · **Role:** Codex implementation session · **Branch:** `m/g7c-mcp`
- **Claude review (2026-12-14):** approved, no blocking findings; closes G7.
  Merge `b269f63`. The server is a separate stdio process pinned to MCP
  2025-11-25 with five read-only tools. It has no daemon, socket, database or model-store access,
  and neither the CLI nor the daemon depends on it. Roots open component by component
  with no-follow and stay bound to their directory handle. Entry IDs and
  bundle paths use the contract patterns, which cannot start with a dot, so
  `..` is impossible. Artifact integrity is checked by length and SHA-256. No
  file bytes are returned. The dependencies were already in the lockfile.
  Reviewer checks on `58e8ee8` (code identical to `f1c789e`): fmt, Clippy with
  defaults and `--no-default-features`, and the 53 workspace tests passed. The
  implementer's GPU, lifecycle and OBS-008 results are reused. Idle overhead
  was +0.16% time and +0.004% footprint, and active overhead −0.46% and −0.17%.
- **MCP-006 reviewer exercise (MCP alone, daemon stopped):** a stdio client
  paged `list_runs` over the engine snapshot root and the three Benchmark roots
  and ran `inspect_run`, `list_metrics` and `list_artifacts` on all 84 trials.
  It grouped them by producer build commit. Klein run `07dbb63b…`, from
  `4bc95a1` to `0c9cf48`, warm medians: daemon physical footprint
  14.91 → 9.03 GiB, daemon RSS 13.29 → 7.49 GiB, warm time 3.248 → 2.957 s.
  MLX allocator peak (15.33 GiB) and active bytes (13.11 GiB) were unchanged.
  Z-Image run `ecf82595…`: footprint 20.64 → 20.61 GiB, with MLX counters
  unchanged and warm time 7.598 → 6.926 s. G7b control run `276c0526…`
  reproduced the `0c9cf48` Klein levels (9.07 GiB, 3.013 s). Every artifact
  verified with one PNG digest per model. **Supported hypothesis:** the Klein
  saving is outside MLX allocations. After G8a the footprint is about 4 GiB
  below the allocator's active bytes, consistent with clean file-backed
  mappings of the text-encoder weights. The Z-Image speedup has no memory
  counterpart, so it needs a separate explanation, for example the lower cache cap.
  **Follow-up experiment:** repeat the Klein warm cohort for `0c9cf48`
  under induced memory pressure and record page-ins and warm time. The recorded
  settings are 512², 4 steps, seed 42, suite `7e2315de…` and model revision `e7b7dc27…`.
  This tests whether evicted mapped pages cost re-reads.
  **Evidence gaps reported by MCP:** bundle revisions 1 and 2 carry no request,
  cold/warm label or trial order (`inputs.availability: partial`). For Minimal
  builds without MLX counters, model-cold and warm trials can only be told
  apart by wall time. Engine evidence needs an explicit snapshot export.
- **Optional follow-ups (not blocking):** a bundle revision 3 with phase and
  request fields would remove the main MCP-006 gaps. A CLI subcommand for the
  snapshot export would replace the README shell recipe.
- **Candidate:** `f1c789e7f1f8bcf8bf77feab15b1ab1a490aca73`.
- **Pure tier:** fmt, workspace all-target Clippy with defaults and
  `--no-default-features`, and the workspace tests passed (53 tests).
  Stdio tests covered both bundle revisions, unsupported versions,
  rejected fixtures and path escapes, byte and item pagination, token
  argument rejection, measured zero, and concurrent atomic snapshot writes.
  Published contract types and schemas are unchanged.
- **Reference GPU tier:** all five README opt-in commands passed under
  `$RESUT_GPU_LOCK`, including both 2048² fits and the TF32-off witness.
  All 573 G3a numerical rows and both public serving PNG checks
  matched the prior accepted evidence. A Minimal build without an MCP
  executable generated the expected 512² Klein PNG. An Observable job
  completed with that same PNG after the separate MCP process was killed.
- **OBS-008:** the clean Observable release passed both paired comparisons
  (ABBA, 10 warm requests per arm). Idle warm median changed
  2.91118 → 2.91589 s (+0.16%) and median daemon lifetime peak footprint
  9,812,040,580 → 9,812,433,784 bytes (+0.0040%). Active warm median changed
  3.00540 → 2.99150 s (−0.46%) and footprint
  9,818,471,276 → 9,801,800,568 bytes (−0.17%). The active reader made
  279 two-tool cycles at 9.17 cycles/s while jobs ran. All 48 cohort
  PNG digests matched G7b.
- **Daemon-stopped acceptance:** the stdio client discovered five read-only
  tools, inspected a completed Engine snapshot, enumerated all 84 supplied
  Benchmark trial manifests, and inspected one trial and verified its
  output digest in each external root.
- **Known limits:** Engine evidence requires an explicit terminal snapshot
  export. Bundle revisions 1 and 2 can omit the exact request, trial order
  and cohort labels. The overhead gate measured one workload and query
  pattern. Claude owns the MCP-006 investigation and milestone approval.
  [G7c results](docs/validation/RESULTS.md#g7c--read-only-mcp-server).
- **Predeclared overhead thresholds (OBS-008):** on the reference Mac, use the
  same clean Observable build, model store, and pinned 512² BF16 Klein pear
  request (4 steps, seed 42) in every arm. Compare idle MCP and active MCP
  independently with a no-MCP control using ABBA blocks, one cold request
  and five timed warm public CLI requests per fresh daemon per block.
  Active MCP must stay within +3% of pooled warm median wall time and +2%
  of pooled daemon lifetime peak physical footprint. Idle signed deltas
  must stay within ±2% warm time (the observed paired time noise floor)
  and ±2% footprint (the measurement budget). Active querying continuously
  reads the most recent committed Engine result and stage measurements
  at 10 query cycles per second or as fast as the server responds if
  slower. Report observed query counts/rate and include the shared lock,
  build identities and output digests in the receipts. Use the paired
  Benchmark exports as read-only compatibility inputs. The same-binary
  MCP overhead arms use an Engine-owned external CLI harness because
  this session is isolated from Benchmark.
- **Stop:** any numerical or PNG change, non-additive public contract
  change, or overhead above a predeclared threshold sets `needs-user`.
- **Outcome:** a separately launched, read-only local MCP process that exposes Engine
  evidence and authorized external bundles.
- **Do:** pinned MCP protocol revision (REF-16); list/inspect runs, stages and metrics
  with pagination, filters, bounded payloads, units and provenance (MCP-002); root
  containment and traversal/symlink rejection (MCP-003); snapshot reads without
  blocking inference (MCP-004); bundle revisions 1 and 2, unknown versions reported
  unsupported (MCP-005); never required for generation (OBS-002).
- **Acceptance:** MCP client lists only read tools and inspects a completed Engine run
  and a Benchmark-produced bundle with the daemon stopped; negative path tests;
  killing MCP does not interrupt a job; idle and active query overhead measured
  (OBS-008); the MCP-006 reviewer exercise: Claude investigates the G8a memory change
  through MCP alone.

### R3 — Quantization reference bars (research, can run in parallel with G7a/G8a)

- **Status:** done (8-bit bars frozen; 4-bit fixed-input bars frozen, 4-bit free-running stages diagnostic) · **Role:** Codex research session · **Branch:** `r/r3-quantization-bars`
- **Decision (2026-12-14, decision owner: the user):** "Freeze 8-bit". The 8-bit
  bars for both models in the R3 document are frozen exactly as proposed (ceilings,
  diagnostic stages and the image review protocol). G8b encodes them as tolerance
  schema 6 without changing any value. The 4-bit bars stay proposed and are decided
  before G8c starts, informed by G8b's measured Engine drift.
- **Decision (2026-12-14, decision owner: the user):** "Gate on fixed inputs and
  images". For 4-bit, the pooled fixed-input ceilings of both models in the R3
  document and the R3 image review protocol are frozen exactly as proposed and
  gate G8c. The 4-bit free-running per-fixture ceilings are recorded as
  diagnostics and do not gate. Basis: in G8b the R3 free-running ceilings did not
  transfer to the Engine's conditioning (53 of 57 exceedances were free-running,
  up to 3.3×), while the fixed-input ceilings, which isolate the per-step
  quantization error, held to within 1.31×; several 4-bit free-running ceilings
  exceed 1.0 relative L₂ and barely constrain. A fixed-input exceedance stops
  G8c (needs-user).
- **Review:** Claude sanitization review passed 2026-12-08: prose, shapes, packing
  facts from public MLX documentation and black-box probes, measured tables; no code,
  pseudocode or source pointers. Merged as the R3 merge commit. Open: the user freezes
  (or revises) the proposed bars before G8b.
- **Candidate:** `e76c593` · [quantization profiles](docs/specs/quantization.md) ·
  [measured deviations and proposed bars](docs/validation/R3-quantization-bars.md).
- **Checks:** model tier on the reference M5 Pro for both models and both low-bit
  modes on all three G3a fixtures. Pure and Metal synthetic affine probes,
  exact fixture-input and repeat checks, image validity and prompt review, and
  independent metric spot checks passed. The paired Diffusers/MLX reference
  covers the measured profiles and fixtures. G8 owns Engine and MFLUX
  performance verification.
- **Outcome:** proposed per-stage bars for 8-bit and 4-bit modes of both models, set
  before any Engine quantized candidate is measured (verification strategy §3, MOD-005).
- **Do:** sanitized description of candidate schemes (group size, scale/zero-point,
  packing, exceptions) from public documentation; measure quantized-versus-BF16
  per-stage deviations of independent quantized implementations on the G3 fixture
  prompts as reference self-variation; propose bars and an image-quality review
  protocol (final images are checked for validity and quality, not closeness).
- **Acceptance:** Claude sanitization review; the user freezes the bars (new tolerance
  schema) before G8b starts.

### G8b — 8-bit quantization (MOD-005), then G8c — 4-bit; close G8

- **Status:** done (merged 2026-12-14) · **Candidate:** `fb8b7cd` · **Role:** Implementation · **Branch:** `m/g8b-q8` · **Baseline:** `cdf3a94`
- **Outcome:** each mode either passes its frozen bars and ships as an explicit
  capability with recorded memory/time trade-offs, or stays unavailable with a
  recorded gap (§2: never advertise a mode that has not passed).
- **Thresholds declared before measurement:** all schema 6 8-bit gates and
  the R3 image protocol, with the BF16 G3a gates and PNG hashes preserved.
  At 512×512 with the default step count (Klein 4, Z-Image 9), the
  resource target is lower converted store bytes and lower daemon peak
  physical footprint than BF16. Treat warm-time differences within 2%
  as measurement noise and report larger differences, model-cold time
  and MLX peak bytes as trade-offs. The independent reviewer owns the
  Benchmark ABBA comparison to main and the comparison to MFLUX.
- **Evidence (reference Mac, 2026-12-14):** schema 6 transcription test
  passed in the pure tier. The synthetic Metal affine probe matched R3.
  Model-tier BF16 G3a acceptance passed for both models with 573 ledger rows
  byte-identical to G7c. Klein pear passed the paired 8-bit gates. Klein
  boat exceeded 28 free-running ceilings, starting at `denoiser_00`
  (cosine distance `9.50265284284102e-5` versus `7.882E-5`), and passed
  the pooled fixed-input ceilings. At `denoiser_02` the maximum absolute
  error was `1.06640625` versus `0.3779`. Both captured Klein pairs passed
  automated PNG validity. [Full measurements and scope](docs/validation/RESULTS.md#g8b--8-bit-qualification-stopped).
- **Reviewer findings:** the stop was correct, the schema 6 transcription
  was exact and every BF16 value was preserved. The blind Klein pear and
  boat pairs were practically indistinguishable and all four PNGs passed
  R3 steps 2 and 3.
- **User decision (2026-12-14, “Yes, investigate”):** complete the 8-bit
  matrix and localize the boat stop under the existing freeze.
- **Investigation (reference Mac, model and Metal tiers):** 57 of 510
  gating comparisons exceeded their ceilings. Klein boat had 28
  free-running misses, Klein pitcher 21 free-running and three fixed,
  Z-Image pear four free-running, and Z-Image pitcher one fixed. The
  largest margin was 3.3265× at Klein boat `denoiser_02` cosine distance.
  Two fresh runs each of boat and pitcher reproduced the metrics, stage
  tensor hashes and PNGs. All 12 PNGs passed automated validity.
- **Localization:** MLX 0.32.2 and 0.32.5 matched the packed tensors and
  every BF16 output word of all 100 first-step Klein boat linears on
  the same captured activations. Replacing Engine conditioning with G3a
  conditioning reduced two of the three first-step excesses below their
  free-running ceilings. Cosine distance increased. The R3 BF16 caption
  is outside the permitted handoff. No profile defect was observed.
- **Investigation review:** accepted. All six BF16 and 8-bit image pairs
  passed R3 steps 2 and 3 in blind review and were practically
  indistinguishable. Both Z-Image pitcher images show soft window light
  in place of clearly sunlit window light. The BF16 control shares
  this model trait.
- **User decision (2026-12-14, “Amend exceeded bars”):** amend exactly the
  57 exceeded ceilings to 1.25 times the measured Engine values, rounded
  upward to four significant figures. These schema 7 ceilings are
  regression guards for the Engine's 8-bit representation. All other
  schema 6 values, diagnostic designations and the R3 image protocol
  retain their freeze.
- **Production verification:** pure formatting, all-target Clippy with
  and without default features, and all 56 workspace tests passed.
  The reference Mac passed every README opt-in command. Both BF16 G3a
  suites reproduced the 573-row ledger and both models' serving PNG
  digests matched prior runs. All 510 schema 7 comparisons passed,
  with all 750 observed metrics and 12 byte-validated PNGs identical
  to the reviewed investigation. Both 8-bit modes passed the public
  daemon tests, including no fallback and packed-weight admission.
- **Standard 512² cohorts, BF16 → 8-bit:** each mode had one model-cold
  and five resident runs. Both memory targets were met. Warm median
  increases exceeded the 2% noise floor.

  | Model | Converted store (GiB) | Daemon peak (GiB) | MLX peak (GiB) | Cold (s) | Warm median (s) |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | Klein, 4 steps | 13.11 → 9.90 | 9.14 → 5.92 | 15.33 → 12.12 | 14.76 → 13.45 | 2.88 → 3.17 (+10.1%) |
  | Z-Image, 9 steps | 18.86 → 13.50 | 20.68 → 15.32 | 21.07 → 15.72 | 25.68 → 24.46 | 6.83 → 7.46 (+9.2%) |

- **Review handoff and limits:** the clean Standard binary pairs are in
  `build/g8b-baseline-bin/` and `build/g8b-candidate-bin/`. A daemon
  epoch uses one store, with one mode per model revision. Local
  measurements are sequential and use the pinned models and reference
  hardware. Formal Benchmark ABBA and MFLUX verdicts remain with the
  reviewer. [Production results](docs/validation/RESULTS.md#g8b--production-8-bit-quantization).
- **Claude review (2026-12-14): approved and merged.** No blocking findings.
  The store packs exactly the R3 selection (100 Klein and 270 Z-Image
  matrices, asserted by test) as `mlx-affine-q8` revision 1 and verifies
  recipe, source hash, roster, shapes and payload hashes on read; one
  conversion per store root, so reference and 8-bit campaigns use separate
  roots and daemon epochs. The daemon advertises `optimized`/`u8` only for an
  8-bit entry, rejects the other mode with `unsupported_capability` (no
  fallback) and charges the smaller verified shard bytes in admission. The
  reviewer independently recomputed all 57 schema 7 amendments from the
  investigation measurements (1.25×, upward to four significant figures) and
  confirmed no other tolerance value changed. Pure tier re-run on the
  candidate: fmt, Clippy with and without default features, 56 workspace
  tests passed. GPU tiers reused from the implementation session.
- **Benchmark BF16 no-regression (reviewer, reference Mac, Standard builds
  built by the reviewer from `cdf3a94` and the candidate, BF16 store,
  thresholds committed first as Benchmark `318810a`: warm time ≤ +3%,
  daemon footprint ≤ +2%):**

  | Run | Warm median | Upper bound | Daemon footprint | Verdict |
  | --- | ---: | ---: | ---: | --- |
  | Klein, first run | +13.1% | 1.236 | +0.2% | regressed |
  | Klein, replication | −1.3% | 1.012 | −0.1% | within budget |
  | Z-Image | −2.3% | 1.006 | −0.2% | within budget (interval crosses the faster bound only) |

  The first Klein run's excess comes entirely from one candidate block
  (warm 3.86–4.53 s against 2.94–3.46 s in every other block) with no host
  violation recorded; the unchanged replication passed. The BF16 path's only
  runtime change is a map lookup per linear. Recorded as an unexplained
  transient; both runs are kept.
- **Benchmark 8-bit comparisons (reviewer, Benchmark M12 merged, Engine
  `main` `75953cb`, 2026-12-14; the user decided "Report only, no gate", so
  they do not gate G8, and confirmed the Z-Image runs):**

  | Comparison | Warm time | Model-cold time | Peak memory |
  | --- | --- | --- | --- |
  | Klein BF16 → 8-bit | +5.2% (3.03 → 3.18 s) | −5.7% | daemon −36% (9.75 → 6.21 GiB) |
  | Z-Image BF16 → 8-bit | +2.8% (interval 0.90–1.14) | −2.9% | daemon −26% (22.16 → 16.42 GiB) |
  | Klein, Engine 8-bit vs MFLUX 8-bit | 3.43 s warm vs 5.05 s full MFLUX run | 14.30 s model-cold vs 5.05 s | 6.38 vs 13.01 GiB lifetime max |
  | Z-Image, Engine 8-bit vs MFLUX 8-bit | 7.79 s warm vs 12.71 s | 24.89 s model-cold vs 12.71 s | 16.46 vs 29.89 GiB lifetime max |

  MFLUX's 8-bit mode quantizes more components than the Engine's
  denoiser-only profile. Details: Benchmark PLAN M12.
- **Optional follow-ups:** Engine cold start: a complete MFLUX invocation
  (process start, model load, on-load quantization, generation) is 2–3× faster
  than the Engine's first 8-bit generation after a model load (measured for 8-bit only);
  investigate the model-load path. Investigate the 8-bit warm slowdown (dequantizing
  matmul at 512²) once MFLUX's 8-bit numbers exist; the investigation's R3
  caption question stays open under the clean-room handoff.
- **Do:** conversion into new store entries recording group size, scheme, packing,
  exceptions, algorithm revision and source hash (MOD-002); runtime execution;
  capabilities and admission per mode; no automatic fallback (OD-04).
- **Acceptance:** per-stage frozen bars against the BF16 pipeline; image validity and
  quality review on fixture prompts; Benchmark build-versus-build and versus MFLUX
  quantized modes with thresholds written first; BF16 G3a acceptance unchanged.
- **Stop:** a mode that fails stays unavailable; whether to seek a scope decision goes
  to the user.

### G8c — 4-bit quantization (MOD-005); close G8

- **G8 closed** by the user on 2026-12-14 ("Close G8 now"), with no 4-bit
  Benchmark or MFLUX 4-bit comparison.

- **Status:** done (merged 2026-12-14) · **Role:** Implementation · **Branch:** `m/g8c-q4` · **Baseline:** `57636f3` · **Candidate:** `e059a23`
- **Frozen gate:** schema 8 at `1089f08` preserves schema 7 and applies
  the R3 pooled fixed-input checks and image protocol. Free-running
  results are diagnostic. The resource target at 512² is lower store
  bytes and daemon footprint than BF16. The established 2% warm-time
  noise floor applies to the reported trade-offs.
- **Qualification checks (`ead823a`):** pure tier passed formatting,
  both all-target Clippy configurations and 57 workspace tests. The
  reference Mac passed the README Metal and model tiers. All 255 fixed-input gates and 12 R3
  step 1 image checks passed. Maximum fixed-input ratios were 0.9080×
  for Klein and 0.8280× for Z-Image. All 255 free-running diagnostic
  ratios stayed within their numeric ceilings. The BF16 G3a ledger,
  BF16 serving PNGs and schema 7 comparisons reproduced G8b.
- **Same-build 512² Standard cohorts, BF16 → 8-bit → 4-bit:**

  | Model | Converted store (GiB) | Daemon peak (GiB) | MLX peak (GiB) | Cold (s) | Warm median (s) |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | Klein, 4 steps | 13.11 → 9.90 → 8.18 | 9.13 → 5.93 → 4.20 | 15.33 → 12.12 → 10.41 | 14.28 → 13.88 → 12.40 | 2.90 → 3.11 → 2.91 |
  | Z-Image, 9 steps | 18.86 → 13.50 → 10.64 | 20.69 → 15.34 → 12.47 | 21.07 → 15.72 → 12.86 | 26.03 → 24.56 → 23.02 | 7.00 → 7.68 → 7.25 |

- **Independent review of `ead823a`:** no blocking findings. The
  reviewer confirmed schema 8 preserves every schema 7 value and
  transcribes the R3 4-bit tables exactly. The contract change is
  additive. All six BF16/4-bit image pairs passed R3 steps 2–3. The
  review was partially blinded because the reviewer recognized several
  BF16 hashes from G8b. Benchmark BF16 and 8-bit no-regression runs
  were within budget. The reviewer owns the detailed Benchmark record
  and the 4-bit Benchmark and MFLUX comparisons.
  [Full numerical, image and serving evidence](docs/validation/RESULTS.md#g8c--production-4-bit-qualification).
- **Follow-up checks (`e059a23`):** pure tier passed formatting, both
  all-target Clippy configurations and 57 workspace tests. The reference
  Mac passed the release 4-bit and 8-bit public daemon tests under the
  GPU lock. The 4-bit store now advertises and serves `optimized` /
  `u4` in a standard daemon epoch.
- **Claude review (2026-12-14): approved and merged.** No blocking findings.
  The reviewer recomputed schema 8 against the R3 4-bit tables (all 78
  entries exact, no schema 7 value changed), checked that `u4` is an additive
  contract value and that 8-bit store tensor names are unchanged, re-ran the
  pure tier on `ead823a` and on `e059a23`, and did the image review recorded
  above. The `e059a23` follow-up only removes the pre-review serving gate.
- **Benchmark BF16 and 8-bit no-regression (reviewer, Standard builds built by
  the reviewer from `57636f3` and `a45ba93`, same store per pair, thresholds
  committed first as Benchmark `dd966a3`: warm time ≤ +3%, daemon footprint
  ≤ +2%):**

  | Suite | Warm median | Upper bound | Daemon footprint | Verdict |
  | --- | ---: | ---: | ---: | --- |
  | Klein BF16, first run | +5.5% | 1.115 | −0.3% | inconclusive |
  | Klein BF16, replication | −2.3% | 0.988 | +0.1% | within budget (faster bound only) |
  | Klein 8-bit, first run | +2.5% | 1.078 | −1.0% | inconclusive |
  | Klein 8-bit, replication | −0.4% | 1.016 | +0.3% | within budget (faster bound only) |
  | Z-Image BF16 | −2.3% | 1.014 | −0.4% | within budget (faster bound only) |
  | Z-Image 8-bit | −0.2% | 1.004 | +0.1% | within budget |

  As in the first G8b Klein run, the BF16 excess sits in the candidate's
  second block only; the first candidate block matched the baseline. The
  8-bit runs show a steady rise within each block. Both first runs are kept;
  the unchanged replications passed.
- **Not covered:** the Benchmark admits BF16 and 8-bit only, so there are no
  4-bit Benchmark or MFLUX 4-bit comparisons; the 4-bit trade-offs rest on the
  implementation session's sequential cohorts above. Benchmark follow-up: the
  recurring Klein first-run block anomaly and within-block warm drift suggest
  more rounds or cool-down between blocks.

### G9 — Distribution, compatibility and physical hardware (planned 2026-12-18)

G9 qualifies the Engine as an installable product without publishing anything
(requirements G9; signing, the production key and publication stay with G10). It
covers reproducible builds and CI (REL-005, NFR-007), verified native binaries and a
clean install (NFR-006, AT-21, REL-016), physical reference-Mac stress and fault tests
(AT-17, NFR-004, NFR-009, open item 8), licenses, notices and provenance (AT-18,
OD-11), honest capability claims (NFR-010) and the documented support matrix (NFR-001,
OD-02). Developer ID signing stays deferred (NFR-008; user decision 2026-12-18).

User decisions (2026-12-18): GitHub Actions on the private repository is allowed,
limited to pushes to `main` and milestone branches. The clean-install test uses a
second standard macOS user account that the user creates on the reference Mac; the
user's own account is untouched.

#### G9a — CI and reproducible builds

- **Status:** done (merged 2026-12-18) · **Role:** Codex implementation session · **Branch:** `m/g9a-ci-reproducible` · sandboxed, no GPU
- **Candidate:** `92481fb`. All five hosted jobs passed, including the pure tier,
  26 E2 fixture cases, all four Metal variant packages and the byte-identical
  Standard archive comparison. Engine CI run 50258235718 in the private development repository.
- **Local checks:** fresh native setup, fmt, both Clippy configurations, CPU-only
  workspace tests (65 passed, 21 ignored), E2 fixtures and two byte-identical Standard
  packages from fresh Cargo targets. Metal-enabled workspace tests reported five
  MLX failures in the managed sandbox (60 passed, 21 ignored). Claude reruns those
  tests on the reference Mac. GPU and model opt-in tiers were not run.
  [Commands, toolchains and hashes](docs/validation/G9a-ci-reproducible.md).
- **Do:** a GitHub Actions workflow with pinned third-party Actions and least-privilege
  permissions, running fmt, both Clippy configurations, workspace tests, the four-variant
  build matrix, packaging and the E2 fixture checks on hosted macOS arm64 runners, for
  pushes to `main` and `m/*`. GPU and model tests are not run in CI and are labelled as
  reference-Mac tiers (REL-005). Commit a documented, reproducible native setup:
  the Metal Toolchain requirement and its check, pinned MLX and native inputs, and the
  `tools/native` environment, so a fresh Mac or runner builds without manual fixes
  (G1 follow-up 1, the 2026-12-15 Metal Toolchain incident). Packaging the same commit
  twice produces byte-identical archives; record toolchain versions in provenance.
- **Acceptance:** the workflow passes on the milestone branch on GitHub; a local
  from-scratch build following only the documented setup passes; two packaging runs
  are byte-identical. No secrets, signing or publication.
- **Claude review (2026-12-18): approved and merged**, no blocking findings. The
  workflow runs only on pushes to `main` and `m/*` with read-only `contents`,
  SHA-pinned `actions/checkout` without persisted credentials, and no secrets. The
  verifier's new `--os` override is accepted only in fixture mode, which a test pins.
  The CI OpenSSL is built from the official release archive checked against a pinned
  SHA-256. `RESUT_CPU_ONLY` builds MLX without Metal only for the hosted test job, and
  packaging refuses it. CI run 50258235718 on `92481fb` passed all five jobs. On the
  reference Mac the documented setup and preflight passed, followed by fmt, both
  Clippy configurations and `cargo test --workspace` with Metal (65 passed, GPU
  opt-in unset).
- **Observed during review:** Xcode updated itself from 27.2 to 27.3, which again
  left the Metal Toolchain missing. The new preflight stopped with the exact remedy;
  the user approved reinstalling it (Metal Toolchain 27C47). Expect this after every
  Xcode update.
- **Stop:** any need for secrets, signing, paid services beyond Actions minutes, or
  publication goes to the user.

#### G9b — Physical qualification on the reference Mac

- **Status:** done (merged 2026-12-18; one known limit, deliberate pressure refusal) · **Candidate:** `6f17747` · **Role:** Codex implementation session · **Branch:** `m/g9b-physical` · Reference Mac GPU under `lockf -k "$RESUT_GPU_LOCK"`
- **Reference Mac GPU/model tier, clean build `6aae365`:** native preflight
  and all three release builds passed. Both models completed separate
  Standard and Research ABBA comparisons against Minimal and capacity-1
  saturation, 114 successful jobs in 22 daemon epochs. Standard warm time
  and footprint met the frozen limits for both models. Research overhead
  was diagnostic. All capacity-128 Standard and Research traces had zero
  drops and failures. Both models passed saturation and reproduced their
  pinned PNGs. Five Standard release daemon opt-ins and the separate Minimal
  and Research observability opt-ins passed. [Completion results](docs/validation/G9b-completion.md).
- **Pure tier, same source revision:** formatting, default, no-default and
  diagnostics Clippy, and the locked default and diagnostics workspace
  suites passed locally. Hosted CI remains pending due to the account limit.
- **Retained reference Mac evidence, `f7b9139`:** all 72 AT-17 stress jobs,
  three disk-full trials, crash recovery, and missing and corrupted model
  refusals. Git verified that only collectors and their tests changed
  after the restart. [Restart results](docs/validation/G9b-restart.md).
- **Known limits:** deliberate physical pressure refusal remains unqualified
  within the frozen 8 GiB cap. Default BF16 stress switched by eviction
  under ADR 0023. Numeric CPU speed and scheduler limits were unavailable.
  The two release daemon tests containing intentional crashes were excluded
  from the new GPU checks. The earlier G9d suite and G9b restart supply the
  historical crash evidence. [Frozen budgets](docs/validation/G9b-budgets.md) ·
  [Original physical results](docs/validation/G9b-physical.md).
- **Do:** freeze budgets before measuring (memory, swap, temperature or throttling
  indicators, duration). Resource stress (AT-17): repeated generations and model
  switches for both models and precisions, checking leaks, swap and throttling. Fault
  injection (NFR-004, open item 8): admission and refusal under real memory pressure,
  disk full during generation, export and model import, daemon crash mid-job and
  recovery, missing or corrupted model files. Instrumentation overhead and loss for
  Minimal, Standard and Research (NFR-009).
- **Acceptance:** results against the frozen budgets in `docs/validation/G9b-*.md`,
  with commands, builds and the reference hardware; every failure mode ends in a
  documented, non-corrupting outcome. No frozen tolerance is relaxed.
- **Claude review (2026-12-18): approved and merged**, no blocking findings. The
  budget file is unchanged since it was frozen in `773eaa6`. Warm-time ratios
  recomputed from the raw ledgers match the record. The two release daemon tests
  the session skipped, `public_flux_daemon_acceptance` and
  `public_two_model_daemon_acceptance`, were run by the reviewer on the reference Mac
  under the GPU lock and passed. The reviewer's G9e rerun of formatting, the three
  Clippy configurations, both workspace suites and packaging covers identical code.
- **Open after G9b:** refusal under deliberate physical pressure is not qualified
  (NFR-004, partial); the G9c support matrix and limits must say so. A hosted CI run is
  still owed once the account limit is resolved; the run on `2ee92a9` did not start.
- **Stop:** a budget miss, data corruption or unsafe recovery goes to the user with
  evidence before any fix that changes public behaviour.

#### G9d — Pressure-aware model residency (fix for the G9b stop)

- **Status:** done (merged 2026-12-18) · **Candidate:** `5f3c9d9` · **Role:** Codex implementation session · **Branch:** `m/g9d-residency` · Reference Mac GPU under `$RESUT_GPU_LOCK`
- **Checks:** Pure tier passed formatting, both Clippy configurations and
  the workspace suite (67 passed, 21 opt-ins ignored). Reference GPU and model
  tiers passed all seven release daemon tests, BF16 G3a with 573 ledger rows
  matching the accepted replay, and all 36 jobs across the BF16, 8-bit and
  4-bit default-budget epochs. Each model and precision reproduced its PNG
  digest, and the BF16 digests matched prior serving results. Pressure, swap,
  thermal, memory and duration checks met the frozen G9b budgets.
  [Commands and per-job results](docs/validation/G9d-residency.md).
- **Known limits:** Elevated pressure was injected in the pure tier. Physical
  fault injection, explicit low-budget stress and instrumentation
  qualification remain in G9b. The reference OS exposed no numeric CPU speed
  or scheduler limits.
- **Why:** G9b stopped at its third job. With the default 48 GiB budget the daemon
  kept Klein BF16 resident while loading Z-Image-Turbo BF16 for a 512² job. Its own
  load drove macOS to memory-pressure level 2, and the ADR 0012 pressure checkpoint
  then refused the job (`resource_refused`). Nothing was corrupted, but a plain model
  switch on the 64 GiB reference Mac fails with default settings. The daemon never
  releases an idle resident model to make room. User decision (2026-12-18): fix the
  Engine first; G9b resumes afterwards with its frozen budgets unchanged.
- **Do:** make residency pressure-aware. Before loading a different model, and before
  refusing a job because of non-normal macOS pressure, the daemon releases idle
  resident models (no running or admitted job needs them), returns MLX cache, waits a
  bounded time for pressure to return to normal and re-checks. It refuses only if
  pressure stays elevated or the plan still cannot fit. Revisit the default residency
  policy so that the default configuration on a 64 GiB Mac does not keep two BF16
  pipelines resident when the combined plan leaves too little host headroom;
  explicitly budgeted dual residence keeps working where it fits. Keep
  `admissible_max_square`, the status residency fields and job outcomes truthful.
  Changes stay additive to the published contracts (ADR 0004); record the policy in an
  ADR 0012 amendment or a new ADR, with the eviction order, timing bounds and what
  clients observe.
- **Acceptance:** pure-tier tests for the eviction and re-check decisions (including
  no eviction of a model a queued job needs, and the refusal when pressure persists).
  GPU tier on the reference Mac under the GPU lock: the G9b BF16 dual-residence epoch
  (Klein, Klein, Z-Image, Z-Image ×3 at 512², default settings) completes at normal
  pressure within the frozen G9b budgets, with repeatable PNG digests and model
  identity; the same for one 8-bit and one 4-bit epoch; BF16 G3a acceptance and
  serving digests unchanged; the existing release daemon tests pass.
- **Claude review (2026-12-18): approved and merged**, no blocking findings. The
  default keeps the 48 GiB solo budget and adds a 32 GiB combined-residency ceiling
  (half of unified memory); an explicit `RESUT_MEMORY_BUDGET_BYTES` sets both. The
  worker unloads the other model only under the job mutex and only when no queued job
  needs it; a needed model that cannot be retained ends in `resource_refused`.
  Pressure handling releases idle residents, clears the MLX cache and rechecks at
  100 ms for at most two seconds before refusing. Wire contracts and stored formats
  are unchanged (ADR 0023). Evidence checked: all 36 acceptance jobs within the
  frozen G9b budgets at normal pressure, matched-job growth at most 67 MiB RSS and
  zero MLX active or cache growth, repeatable PNG digests, the BF16 512² hashes equal
  to G8a, seven release daemon tests and all 573 G3a rows unchanged. Rerun on the
  reference Mac: preflight, documented setup, fmt, both Clippy configurations and
  the workspace suite (67 passed, 21 GPU opt-ins ignored). CI run 50269717518 on
  `1e9ce82` passed.
- **Limits:** host swap sat at about 1.2 GiB during the candidate epochs (flat, so
  within the growth budgets) after the earlier daemon suite; the 2048² fits ran in
  that suite. Elevated pressure is covered only by injected pure-tier inputs here;
  deliberate physical pressure, faults and instrumentation stay in G9b.
- **Stop:** a non-additive contract change, or a need to change a frozen tolerance or
  a G9b budget, goes to the user.

#### G9e — Complete Research traces (fix for the second G9b stop)

- **Status:** done (merged 2026-12-18) · **Role:** Codex implementation session · **Branch:** `m/g9e-research-trace`
- **Candidate** `0eb8002`. [Validation and per-job results](docs/validation/G9e-research-trace.md).
- **Pure tier:** formatting, default and no-default Clippy, diagnostics Clippy,
  the locked workspace suite and the diagnostics-enabled workspace suite passed.
- **GPU tier:** native preflight, release builds, the BF16 512² trace checks for
  both models and the Minimal, Standard and Research daemon observability tests
  passed under `lockf -k "$RESUT_GPU_LOCK"`. At capacity 128, Research retained
  63 entries for Klein and 96 for Z-Image, with every denoising step represented,
  zero drops and zero collector failures. Their PNG digests matched baseline.
  At capacity 1, each Research job retained one entry and reported its original
  observation loss. Standard and Minimal controls matched baseline measurement
  structure.
- **Known limits:** diagnostics-enabled Research at capacity 128 guarantees
  complete traces through 50 Klein steps and 32 Z-Image steps in the worst
  case. Longer Z-Image traces can report drops. G9b's separate overhead and
  physical qualification stay pending.
- **Why:** a 512² nine-step Z-Image job with Research diagnostics produced 392 trace
  events. The list kept 128 and reported 264 drops, against the frozen G9b budget of
  zero at capacity 128. Retention is first-come, so the later part of the job is the
  part that goes missing. User decision (2026-12-18): fix Research first; G9b resumes
  afterwards with its budgets unchanged.
- **Do:** make a default-capacity Research trace cover the whole job for both models,
  for example by folding repeated per-step or per-block observations into bounded
  summaries. Establish the worst-case event count over the supported step ranges and
  build variants, and either fit it in the capacity or document where it stops
  fitting. Keep the 128-entry cap, the 64 KiB terminal frame, honest drop and failure
  counters, and the published contracts (ADR 0004, ADR 0017). Summaries say what they
  cover; an observation that is discarded without being represented counts as a drop.
  Record the decision in an ADR 0017 amendment or a new ADR.
- **Acceptance:** pure-tier tests for the folding, the worst-case count, the frame
  limit and drop accounting under forced saturation. On the reference Mac under the
  GPU lock, Z-Image and Klein 512² Research jobs with diagnostics at capacity 128
  report zero drops and zero collector failures, cover every denoising step, and keep
  their PNG digests; capacity 1 still reports drops with at most one retained event.
  Standard and Minimal measurement output is unchanged.
- **Claude review (2026-12-18): approved and merged**, no blocking findings. Raw
  ledgers checked: Z-Image at capacity 128 went from 264 drops, with step summaries
  missing after step 04, to zero drops and ranges covering steps 01 to 09; the folded Klein
  means equal the average of the earlier per-step means. Loss accounting charges
  every original observation, so capacity 1 reports the same loss as before.
  Trade-off: per-step tensor statistics and host spans become one range summary;
  completed-step durations stay individual.
- **CI evidence:** hosted run 50287475032 on `287e286` did not start any job because
  of an account billing or spending limit. The same steps were run locally on
  `287e286` instead: preflight, setup, fmt, three Clippy configurations, the
  workspace suite (67 passed; 71 with diagnostics), the release fixtures, all four
  variant packages and a byte-identical repeated Standard package. A hosted run is
  still owed once the limit is resolved.
- **Stop:** a non-additive contract change, or a need to change a frozen tolerance or
  a G9b budget, goes to the user.

#### G9c — Clean install, documentation, legal and support matrix

- **Status:** done (merged 2026-12-18) · **Branch:** `m/g9c-install-docs` · **Candidate:** `88c5d22` · **Base:** `c899a3f`
- **Records:** [install kit and rehearsal](docs/validation/G9c-install-journey.md),
  [README completeness](docs/validation/G9c-documentation-audit.md),
  [legal and provenance](docs/validation/G9c-legal-provenance.md),
  [claims and support matrix](docs/validation/G9c-claims-support.md).
- **Checks:** On `b5ac680`, the reviewer passed native preflight, setup, formatting,
  both Clippy configurations and the full workspace suite with 67 passed and
  21 GPU/model opt-ins ignored. The BF16 mapped-view test passed outside the
  sandbox. The earlier sandbox failure was caused by denied Metal access.
  The rebuilt kit's release verifier and OpenSSL 3.6.3 matched all 26
  labelled fixture outcomes. This revision changes documentation and
  release tooling only.
- **Packaging and local install tier:** The candidate and its local version-only
  fixture child `d23eb6c` built all four variants through the normal packager.
  Verified all eight archives and checked system-only linkage, no rpaths,
  symlinks or embedded builder paths, matching build identities and MCP
  presence. The README's applicable commands passed with minimal environment
  and isolated roots through Klein BF16 SHA-256 verification, socket health,
  upgrade, replay rejection, rollback, simulated interruption recovery and
  uninstall. A changed archive failed closed before extraction.
- **Review follow-up:** The pseudo-terminal rehearsal takes shell blocks from
  the rebuilt kit's README and pastes each as a unit into interactive macOS
  `/bin/sh` with the documented minimal environment. Unedited placeholders and
  a bad checksum fail within the block and leave the same shell active. The
  preconverted-store path and original-snapshot import and BF16 conversion
  path both ran. A fresh shell restored the saved roots, verified receipts
  and recovered a simulated interrupted activation. The PNG retention check
  used a sentinel file and saved test result. The production download block
  exercised its placeholder guard. A live production download awaits G10.
- **Claude review (2026-12-18): approved and merged.** The first candidate `0edf098`
  went back for README defects that broke pasted commands; `88c5d22` fixes them. The
  [clean-account journey](docs/validation/G9c-install-journey.md#clean-account-result)
  passed on a second standard account with the development workspace blocked,
  including a PNG identical to the recorded reference and recovery from a killed
  activation. The full suite passed on `627d23a`: 67 passed, 21 GPU/model opt-ins
  ignored, formatting and Clippy clean.
- **Known limits:** Gatekeeper behavior for quarantined, ad-hoc-signed downloads and
  deliberate physical pressure refusal remain unqualified. A hosted CI run is owed
  once the account limit is resolved. Production trust and the remaining
  redistribution questions stay with G10 and the decision owner.
- **Do:** a manual install of a locally packaged, fixture-signed archive on the second
  user account following only the README (verify, install, activate, generate with a
  separately configured model store, upgrade, rollback, uninstall; AT-21, REL-016,
  AT-26). A README completeness audit (REL-006). Third-party notices, model licenses and
  the clean-room provenance audit (AT-18, OD-11: document what was checked, certify
  nothing). Check every public capability claim against tests (NFR-010). Publish the
  support matrix: verified only on the reference M5 Pro, 64 GB, macOS 27.3; everything
  else is listed as unverified, with the packaging floor distinguished from physical coverage (NFR-001, OD-02).
  Clarify in ADR 0021 whether `dirty: false`, `profile: release` and all four variants
  are normative release-manifest rules (Studio S3 review note).
- **Acceptance:** the clean-account journey passes as documented, with no access to
  the development checkout; audits and the support matrix are recorded in
  `docs/validation/G9c-*.md`.
- **Stop:** a licensing or redistribution question goes to the user; nothing is
  published.

### G10 — Source release

- **Status:** part A done (merged 2026-12-18); part B `needs-user` (publication) ·
  **Branch:** `m/g10-source-release` · **Source candidate:** `6e82df8`
- **Local checks:** preflight, locked native setup and negative hash and lockfile
  checks passed. Pure tier formatting, both Clippy configurations, schema export
  comparisons and the CPU-only workspace suite passed (64 passed, 21 ignored).
  The Metal-enabled pure suite passed 59 tests and had five failures due to the
  sandbox denying a Metal device. All four release-profile Metal variants and
  their 0.1.0 identities passed. The scratch zsh source-build journey exercised
  model verification and CPU conversion, idle lifecycle, commit switching,
  build removal and model removal.
- **Review follow-up:** the reviewer accepted the removal, CI configuration,
  contracts and history audit on `7f03540`. Outside the sandbox, formatting,
  both Clippy configurations and the Metal-enabled suite passed (64 passed,
  21 ignored). The new candidate addresses the README findings and gives a
  direct diagnostic for a build without Git metadata. Formatting and both
  Clippy configurations passed again. The CPU-only suite passed (64 passed,
  21 ignored). The sandboxed Metal suite reproduced the same five failures. The
  ordered non-GPU README run passed through forward switch, rollback and
  removal in one fresh interactive zsh.
- **Claude review (2026-12-18): part A approved and merged.** The first candidate went
  back for README steps a newcomer would have missed. The
  [clean-account source build](docs/validation/G10-source-release.md#independent-clean-account-build)
  passed from the README alone, including the reference PNG, a newer build, going back
  and removal. The full suite passed on `e4fac9c` outside the sandbox (64 passed,
  21 GPU/model opt-ins ignored). An independent scan of every blob in history agreed
  with the publication audit.
- **Before part B:** the user's answers to the rights
  questions, and a decision on the finished remote branches, which would become
  visible. Recommended: delete the merged ones first.
  [Local checks](docs/validation/G10-source-release.md) ·
  [Publication audit](docs/validation/G10-publication-audit.md) ·
  [Rights questions](docs/validation/G10-legal-provenance.md) ·
  [Draft release notes](docs/validation/G10-release-notes.md).
- **Why:** users build the Engine from source.
- **User decision (2026-12-18):** source only. No binaries, no signing key, no managed
  install or update (requirements §13.1).
- **Do, part A (private):**
  - Rewrite the README around the source path: prerequisites and where to get them
    (Xcode with the Metal component, Rust through the pinned toolchain), clone, native
    setup, build, obtain and convert a model, generate, check the PNG. Then update to a
    newer tag, go back, and remove the build and its data. Document where the built
    files must stay together and which path clients such as Studio use.
  - Remove `resut-release`, the release-manifest and release-key schemas with their
    fixtures, and the package, install, kit and OpenSSL tools with their CI steps and
    dependencies. Keep the lifecycle commands (REL-014), build identity (OBS-009), pinned
    native inputs and, in CI, a Metal build of all four variants.
  - Replace ADR 0021 with a short source-release ADR. Amend ADRs 0002, 0004 and 0022, the
    support matrix, the license inventory and the legal audit. The remaining rights
    questions cover source, notices and dependencies only.
  - Scan the published tree and the complete Git history, including branches that would
    become visible, for credentials, personal or machine details and material that must
    not be published. Report findings; do not rewrite history.
  - Prepare the `v0.1.0` changelog and draft release notes.
- **Acceptance, part A:** the CPU suite, formatting, Clippy and all four variant builds
  pass after the removal, with a Klein PNG digest identical to the recorded reference. On
  a second account without a checkout, Rust toolchain or build cache, the reviewer builds
  a local clone by following only the README, generates an image, rebuilds at another
  commit, goes back and removes it. Required system components may already be installed
  for all users; the record says which.
- **Do, part B (publication, user decision):** the user reviews the history scan and
  the remaining rights questions, then approves making the repository public. Enable
  protection for `main` and release tags. Authorized tags can precede
  publication and rest on local checks. Once public, run hosted CI on the
  release commit and repeat the clone and build from the public URL. Any
  authorized GitHub Release uses notes and source only.
- **Stop:** no publication, visibility change, tag, release or history rewrite without
  the user. A change to the CLI, IPC or generation contracts goes to the user; removing
  the unreleased release-manifest schemas is approved.

### E2 — Release contract: package, signed manifest, fixtures, install layout (for Studio S3)

- **Retired 2026-12-18:** source-only releases need no manifest, packages or signing.
  G10 removes this code; the record below is history.
- **Status:** done (merged 2026-12-15) · **Role:** Codex implementation session · **Branch:** `m/e2-release-contract` · **Baseline:** `e2cc529` · **Candidate:** `51a1a3c`
- **Why:** Studio S3 (verify an offered Engine package before installing it) and
  S4 (managed install) need a frozen, published release contract. None exists yet
  (ADR 0004: no installable binary release). This is the contract half of G9/G10;
  publishing, CI signing and the production key stay with G10.
- **User decisions (2026-12-14):** plain Ed25519: a detached signature over the
  exact manifest bytes, with no canonicalization; a base64 raw public key with a key
  ID; verifiable by hand with OpenSSL and in Studio with CryptoKit. Codex may generate
  throwaway **fixture-only** test keypairs, committed and labelled untrusted. The real
  manifest signing key (U2) is created later, at G10; E2 generates no production key.
- **Do:**
  - **Manifest schema** `schemas/v1` (additive, ADR 0004 compatibility): bind
    repository identity, product, SemVer version, tag, commit, architecture, minimum
    OS, CLI/IPC/discovery revisions, feature variant, prerelease flag, exact archive
    filename, size and SHA-256 (REL-009, REL-012). Add freshness and anti-replay
    fields (issue time, expiry or monotonic sequence) with documented selection rules:
    stable by default, prerelease opt-in, reject unexpected downgrade and stale or
    replayed metadata.
  - **Signature envelope and key format:** a detached Ed25519 signature file, a key ID,
    the key format and rotation fields; an ADR covering the trust anchor, rotation,
    compromise recovery and key backup (REL-011, OD-14), but not the key itself.
  - **Reference verifier:** a small Rust verifier (library plus `resut-release verify`
    or an equivalent tool) that fails closed. Use a maintained Ed25519 crate, recorded
    in the ADR with its license.
  - **Fixtures** `schemas/fixtures/release/`: small synthetic archives and manifests
    signed with fixture keys. Valid stable and prerelease packages, plus tampered
    archive, substituted manifest, wrong key, wrong repository, wrong product,
    missing signature, unsupported platform or OS, digest mismatch, size mismatch,
    incompatible CLI revision, downgrade, and stale or replayed metadata, each labelled
    with the expected outcome (AT-23).
  - **Packaging:** a local, reproducible packaging command that builds the native
    arm64 archive per variant (REL-007): binaries, public contracts, notices,
    provenance and checksums. It also emits an unsigned or fixture-signed manifest
    under `build/`. No upload, no GitHub Release.
  - **Install layout and lifecycle:** freeze the user-writable `versions/<SemVer>/<variant>/`,
    `current` and launcher rules (REL-013, OD-15) in an ADR 0002 amendment or a new
    ADR. Document the drain → lock → activate → health → unlock sequence on the
    existing `maintenance` commands (REL-014), and the manual verify, install, upgrade,
    rollback and uninstall steps (REL-016) in the README.
- **Acceptance:** every fixture verifies or fails exactly as labelled in pure-tier
  tests and with the documented OpenSSL commands. Packaging a Standard build
  produces an archive whose manifest verifies against a fixture key, and whose
  extracted `resut --version --json` matches the manifest identity. Schema
  fixtures validate. The full pure tier passes (fmt, both Clippy configurations,
  workspace tests). No GPU needed.
- **Candidate checks (2026-12-15):** Formatting, both all-target Clippy
  configurations, schema conformance, and all 26 release verification cases
  passed. The documented OpenSSL 3.6.3 checks agreed with the labels, and
  CryptoKit agreed on all 25 supplied signatures. All four native arm64
  variant archives verified with the fixture pin. Two Standard package
  runs produced byte-identical outputs. The extracted Standard CLI
  identity and the daemon digest matched the signed manifest. The Standard
  archive SHA-256 is
  `0e35fdb4a669c513c66e45286ab388ad0a7e8c02c74255b0f2e3a592cfc6c02d`.
- **Pure-tier blocker:** The workspace suite ran with the GPU opt-in unset.
  At the candidate, 59 tests passed, five failed and 21 were ignored. The
  same five pre-existing MLX tests failed at the baseline in this sandbox.
  The affected targets are the FLUX library, FLUX exact and model tests,
  and Z-Image exact tests. MLX reported that no Metal device was available.
  The documented full pure-tier check remains outstanding before review.
  No opt-in GPU or model tier ran. Production trust and publishing remain
  with G10.
- **Pure-tier blocker resolved:** the five MLX test failures came from a missing
  Xcode Metal Toolchain component after the macOS 27.3 update, not from the
  sandbox. The user approved installing it (`xcodebuild -downloadComponent
  MetalToolchain`, 2026-12-15).
- **Claude review (2026-12-15): approved and merged**, no blocking findings. The
  verifier checks the strict Ed25519 signature over the exact bytes before parsing,
  refuses the published fixture keys in release mode, then checks identity,
  platform, OS, version range, revisions, variant, freshness, downgrade and replay,
  and finally size and SHA-256, without extracting or executing anything. New
  dependencies are `ed25519-dalek` (std only), `base64` and `semver`. Reviewer
  checks on the candidate tip `133fb94`: fmt, both all-target Clippy configurations
  and `cargo test --workspace` (64 passed, GPU opt-in unset); the 26 fixture cases
  matched their labels with the documented OpenSSL 3 commands; a locally packaged,
  fixture-signed Standard archive verified, its extracted `resut --version --json`
  matched the signed version, commit, variant and clean state, and the same package
  was rejected in release mode (`InvalidKey`).
- **Follow-ups for G10 (non-blocking):** manifests are valid for at most 30 days, so
  installable published versions need freshly signed offers (ADR 0021 hands this to
  G10). Manual verification needs OpenSSL 3, which macOS does not ship (LibreSSL lacks
  Ed25519); add a verification path that needs no extra install (for example a
  documented Swift/CryptoKit check) to satisfy "no package manager is mandatory"
  (REL-016). Codex built its OpenSSL from the `openssl-src` crate under `build/` and
  recorded this in provenance.
- **Stop:** a non-additive change to published contracts, or any need for a real key,
  CI secret, GitHub Release or Developer ID, goes to the user.

### E3 — Implement the published artifact export (for Studio S1)

- **Status:** done (merged 2026-12-14) · **Role:** Codex implementation session · **Branch:** `m/e3-artifact-export` · **Baseline:** `8b6179d` · **Candidate:** `5c59be8`
- **Why:** the Engine publishes `artifact_export` (IPC request schema, ADR 0001
  "Artifact inspect/export take an artifact ID, with `--directory` for export",
  ADR 0002 export rules), but at the baseline the CLI had no
  `artifact export` command and the daemon answered
  `unsupported_capability`. Studio S1 stopped at its E3 condition because it may
  not read the private `objects/` store. Decision (user, 2026-12-14): implement it
  as a small Engine milestone while S1 finishes its mock work.
- **Do:** `resut artifact export ID --directory ABSOLUTE_DIR [--json]` and the
  daemon operation, exactly per the published schema and ADR 0002: an explicitly
  passed absolute directory owned by the calling user is an authorized export
  destination; exclusive creation with no overwrite of existing files; verify the
  artifact's recorded SHA-256 and size before and after copying; atomic write;
  structured errors for unknown artifact, missing or non-directory destination,
  permission, existing file and digest mismatch. Additive only; no schema changes
  beyond what the published contract already defines (record any needed
  clarification in an ADR).
- **Acceptance:** pure-tier tests for parsing and every error; GPU tier: generate,
  export into a temporary user directory, bytes and SHA-256 match the result,
  repeat export refuses to overwrite; BF16 G3a and serving PNG digests unchanged;
  README documents the command.
- **Pure tier:** `cargo fmt --check`, both all-target workspace Clippy
  configurations with `-D warnings`, and `cargo test --locked --workspace`
  passed. The 62 tests cover CLI parsing, structured errors, concurrent
  export, integrity and the v1 conformance fixtures.
- **Reference GPU tier:** All seven release daemon `public_` tests and
  the BF16 model suite passed on the reference M5 Pro with 64 GiB under
  `lockf -k "$RESUT_GPU_LOCK"`. The isolated daemon generated the BF16
  Klein pear at 256×256, and the export matched its managed bytes and
  result size and SHA-256. A second export returned `invalid_input` with
  resource `export_target_exists` and left the file intact. The daemon
  stopped cleanly. Both serving PNG digests matched
  [G8c](docs/validation/RESULTS.md#g8c--production-4-bit-qualification).
  Both G3a suites reproduced all 573 ledger rows byte for byte
  (SHA-256 `483e315c081683dc1e684f7641bca4e13491628cc9a188c0aae8266765f3c93d`).
- **Limits:** Filesystem verification covered local APFS. The foreign
  ownership case used an injected expected UID. Crash and disk-full
  stress remain outside E3 coverage.
- **Claude review (2026-12-14): approved and merged.** No blocking findings.
  The destination is opened component by component from `/` without following
  symlinks, owned by the peer-authenticated UID, written through a private 0700
  staging directory (inherited ACLs refused), synced, re-verified and published
  with a no-replace rename; schemas stay at revision 1 and only fixtures were
  added; `tempfile` is a dev-dependency only. The reviewer re-ran the pure tier
  (fmt, both Clippy configurations, 62 tests) and probed a real daemon:
  unknown artifacts return `not_found`, relative and root paths `invalid_input`.
  Consequence to note for clients: any symlinked component is refused, so
  `/tmp/...` (a symlink on macOS) fails with `export_destination_symlink`.
- **Stop:** a non-additive contract change goes to the user.

### E4 — Model management (for Studio S9)

- **Status:** done (approved 2026-12-19) · **Role:** Codex implementation session ·
  **Branch:** `m/e4-model-management` · **Candidate:** `f46f1d2`
- **Why:** on 2026-12-19 the user asked for a model manager in Studio before the first
  public release: download by link, a choice of precision, disk use and removal. The CLI
  has no `model download` yet (MOD-001), a store holds one conversion per model, and
  long model operations report no progress.
- **Do:**
  - several precisions of one model side by side in one store, selected by the request's
    existing profile and precision. Existing stores keep working without conversion;
  - `resut model download` for the supported catalog, from a Hugging Face link or model
    name, with a plan step that reports support, license and size before any transfer,
    resumable transfers, verification against the pinned digests, and reuse of matching
    files in the local Hugging Face cache. Only this command uses the network, and only
    the CLI, never the daemon;
  - machine-readable progress for download, import and conversion, and safe cancellation;
  - removal of one precision, of the originals, or of the whole model;
  - per-precision state, size and admissible square in the public model information.
- **Contract:** additive optional fields, commands and events within the unpublished
  revision 1, as for G7a. Studio refreshes its copy in S9.
- **Acceptance:** pure tier with a local transfer stand-in; on the reference Mac a real
  download of both models, all three precisions in one store, unchanged BF16, 8-bit and
  4-bit reference images, interruption and resume, and removal.
- **Checks:** formatting and both all-target Clippy configurations passed on
  `f46f1d2`. The CPU-only workspace suite passed 67 tests with 21 opt-ins
  ignored and four socket tests filtered. The Standard and Minimal Metal-enabled
  release builds passed on `716c4bb`. Review of `f2802a9` confirmed real
  acquisition and resume, serving digests, removal and read-only cache reuse.
- **Review:** approved with the real run on the reference Mac. See the
  [reviewer result](docs/validation/E4-model-management.md#reviewer-result).
- **Stop:** no new models, no change to numerical results, no browsing of Hugging Face,
  no writing to the shared Hugging Face cache.

### Not scheduled here

Seed-to-noise parity (open item 7) stays a documented limit unless a client needs it.
Deliberate physical memory-pressure refusal remains open after G9b
(open item 8).
P1 features and further Studio work are planned later.

## Open items

Carried from G6 (schedule when the next milestones are planned):

1. Resolved in G7a. The FP32 witness replay ran with
   `MLX_ENABLE_TF32=0` and recorded the setting and measurements in RESULTS.
2. Resolved by D1 and G7a. Capabilities report the planner's
   `admissible_max_square` alongside the static dimension limits.
3. Optional: align the Engine's rotary angle rounding with the spec'd FP64→FP32
   angle construction (R2: cosine-lane RMSE ≤1.5e-7; not the cause of the gap).

Still-open review follow-ups and limits (details in the linked records):

4. Re-run rule: any change to kernels, MLX version or op order re-runs the G3a
   acceptance for both models and re-measures admission peaks. Borderline passes
   expected to fail first: FLUX pear final RGB cosine (0.74% headroom), boat text
   encoder cosine (3.40%), Z-Image pitcher text-encoder p99 channel L2 (96.5% of
   its bar); FLUX 1024² admission margin is about 3% (G5b, G5c, G6b).
5. G8a recalibrated the cache and mapping-prefix allowances and verified
   admission through 2048². The planner retains conservative workspace
   allowances and charges full BF16 weight bytes under pressure.
6. Resolved in G7a. Offline list and inspect reuse verified receipts while
   file identity matches. A full rehash remains available on demand.
7. Seed-to-noise parity with the reference is not demonstrated; G3a replays
   serialized noise. Public seed repeatability is bit-exact (G5b, G5c).
8. The [G9b restart](docs/validation/G9b-restart.md) qualified disk-full
   generation, export and model import on disposable images. Physical refusal
   remains unqualified after the 8 GiB ramp stayed at normal pressure. The
   first scheduled BF16 switch reached macOS pressure level 2 and returned a
   terminal refusal before G9d. G6c also recorded host-wide swap growth
   during the combined AT-02 replay. [Original results](docs/validation/G9b-physical.md).
9. Resolved in G7a. New imports clone original payloads on APFS when
   supported, with a byte-copy fallback. The clone and fallback fixtures
   verify sealing and source independence. ADRs 0009 and 0013 record the
   shared import behavior.
10. GPU lock overlap, 2026-12-08. Engine-side sessions called `lockf` without
    `-k`. `lockf` then deletes the lock file on exit, so a waiting session can lock a
    new inode while another still holds the old one. R3 detected one overlap, a
    Z-Image BF16 repeat against a G7a check, excluded that capture and reran it.
    Overlaps may also have gone undetected during the G7a and R3 runs.
    Assessment: the G3a gate lines, the TF32-off FP32 witness, the R3 deviations
    and proposed bars, and the R3 image review are deterministic numerics. They are
    unaffected, and G3a and TF32-off reproduced on the G7a merge candidate. G7a's
    admissible maxima (1888 for FLUX, 1680 for Z-Image) are computed by the
    admission planner from budget and configuration, not measured. R3's elapsed
    times and allocator samples were never used. The only host-dependent G7a
    numbers are the offline `model list` wall times (cold 30.37 s, warm
    0.01–0.26 s, `--rehash` 30.10 s). Treat them as possibly measured under
    contention. The 2 s warm acceptance holds because contention can only slow a
    run. Re-measured after the incident with the `4bc95a1` release build under
    `lockf -k`, with no other GPU or disk work running: cold 27.49 s, warm 0.01 s
    three times, `--rehash` 27.45 s.
    The G6c external measurement (2026-12-06) finished before the concurrent R2
    round 2 started, so it is unaffected. Fix: always `lockf -k "$RESUT_GPU_LOCK"`
    and never delete the lock file.
11. The arithmetic source of Turbo's native BF16 step-1 offset remains
    open. The isolated stage gate accepts four capped values for this
    case under the Turbo-only rule.
    [T2 qualification](docs/validation/T2-qwen-turbo-qualification.md#acceptance-decision).

## Retained local inputs (ignored, not in Git)

- The configured Hugging Face cache with complete pinned FLUX.2 Klein,
  Z-Image and FLUX 3 snapshots supplies BF16 weights and original
  tokenizer and diagnostic files.
- `artifacts/g3a` supplies the approved G3a handoff for FLUX.2 and
  Z-Image. `artifacts/n1-attempt2` supplies the FLUX 3 replay captures.
- `build/native/` from `tools/native/setup`, and `build/target` as the active
  Cargo cache.
- Small review witnesses under `build/` (G5a/G6a evidence, G5b and G6b logs,
  `build/g6b-bisect/`) and the workspace-only G5c and G6c measurement logs back the
  linked records.
