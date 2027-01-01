# SW · Native Swift Engine (target 0.7.0)

Historical commands using drafts or paired comparisons refer to the
[`swift-migration-evidence` tree](https://github.com/brampf/resut-engine/tree/swift-migration-evidence).

Plan and gates. Decision owner's assignment, 2026-12-30: implement the Engine in
Swift as a Swift package, using the system SDK in place of third-party libraries,
with the focus on the mathematical operations, memory use and hardware
acceleration. Prove it on the simplest model first. If it is as fast and as small
as the Rust Engine or better, port the other models and replace the Rust Engine
as 0.7.0.

## Roles for this work

The decision owner assigned them for SW and they replace the AGENTS.md roles here.

| Role | Who |
|---|---|
| Plan, spike questions, gates, GPU runs, coordination | Claude session |
| Implementation, tests, documentation | Codex, GPT-6.3-Astra, low effort |
| Independent review | Codex, GPT-6.3-Astra, high effort, separate session, read-only |
| Merge to `main`, tag, publication, tolerance changes | Decision owner |

## Fixed constraints

1. **No third-party packages** in the shipped targets. Allowed: Swift standard
   library and frameworks from the macOS SDK. MLX is not a dependency. It is the
   control in measurements, through the existing Rust Engine. Adding any package
   needs the decision owner.
2. **Clean room.** The repository's Rust code and the sanitized specs in
   `docs/specs/` are the template. Implementers don't open the research corpus, the
   source of MLX, mlx-rs, MFLUX, Diffusers or any other inference implementation,
   including copies in Cargo or build caches. Apple's SDK headers, Swift interfaces
   and documentation are permitted.
3. **No copies of weights.** Read the pinned Hugging Face snapshots in place. No
   converted model packages, no compiled models that embed weights.
4. **Same public behaviour.** CLI commands, JSON contracts, schemas (`schemas/`),
   exit codes, IPC endpoint, data layout and job history stay compatible with
   0.5.0. Clients only see another version number.
5. **Quality first.** Keep the frozen files unchanged. Swift must pass
   exact checks, the [teacher rule](#swift-teacher-decision) and frozen trajectory
   bars. Visible image damage fails the gate regardless of speed.
6. **Small.** One package, few targets, no speculative abstraction. Port what is
   used, not everything that exists. Retired U8/U4 conversion is not ported. Its
   leftover private versions must still be listed and removable.

## Shape of the package

`Package.swift` at the repository root, beside the Rust workspace until the
replacement is accepted. Sources in `swift/Sources`, tests in `swift/Tests`
(`tests/` already exists and the file system ignores case). Fixtures, specs,
schemas and tolerances are shared with the Rust code, never duplicated. Build
output goes to ignored `build/swift`.

| Target | Contents |
|---|---|
| `ResutMetal` | Device, buffers, residency, command encoding, kernels, memory plan. No model vocabulary (ARC-003, ARC-005). |
| `ResutModels` | Tokenizer, safetensors, text encoders, denoisers, decoders, schedules |
| `ResutContracts` | Codable documents, shared schema validation, limits and errors. No Metal. |
| `ResutEngine` | Library product for the model store, jobs and daemon service. |
| `resut`, `resutd` | CLI and local daemon |
| `resut-dev` | Development and validation only |

SW3 adds the instrumentation build variants. Merge targets if a boundary does not earn its place.

## SW0 · Spikes

Code in `drafts/swift/`. Findings here, under Results. Each spike answers one
question and stops there.

| Spike | Question | Decides |
|---|---|---|
| **S1 toolchain** | Can plain `swift build` produce the CLI and its Metal kernels, including MetalPerformancePrimitives headers and BF16? Compare a build-time library with runtime compilation plus a binary archive. | Build route, minimum macOS |
| **S2 arithmetic** | For the real FLUX.2 Klein shapes, how fast are (a) our Metal kernels on MetalPerformancePrimitives `matmul2d`, (b) MPSGraph, and (c) the Rust Engine's MLX path? Cover the large linear layers, joint attention and one 3×3 decoder convolution. | Compute backend |
| **S3 Core ML and Core AI** | Can either run a large BF16 transformer block from weights that stay in the safetensors file? Can the Neural Engine take any stage without an extra weight copy or precision below the bars? | Use, or a documented no |
| **S4 weights** | Map the safetensors file into a no-copy Metal buffer, or read it into a shared buffer? Compare first use, repeat use and physical footprint. | Loader |

S2 shapes, all BF16, `N` = 1536 and 4608 tokens (512² and 1024² with 512 text
tokens), and 14912 (2560×1440):

- linear `N×3072 → 27648` and `N×12288 → 3072`, no bias
- attention, 24 heads of 128, full, `N` keys and queries
- text encoder attention, 512 tokens, 32 query and 8 key heads, causal mask
- convolution 3×3, 512 → 512 channels at 128×128, and 128 → 128 at 1024×1024

Report the median of at least 10 repetitions after warm-up from GPU timestamps,
the wall time, peak footprint and the error against FP32 or FP64. A timing without
a correctness check does not count.

**Go** when one backend made only of system frameworks is, summed over one
denoiser evaluation, no slower than MLX by more than 5%, and correct. Otherwise
stop and report the gap with its cause before building a model.

## SW1 · FLUX.2 Klein 4B

Chosen as the simplest model: least code, four steps, one conditional pass, no
guidance. Deliver a measurable end-to-end pipeline: prompt, tokenizer, text
encoder, denoiser, decoder, PNG. A small developer executable is enough. The
service comes after the gate.

Starting points for optimization. Measure each, keep it only if it helps:

- One explicit memory plan. Intermediate tensors share a few reused allocations
  computed ahead of time, instead of an allocator cache.
- Weights stay file-backed where S4 shows it pays off. Stages that are finished
  don't stay resident unless repeat jobs benefit.
- Encode a whole block or step per command buffer, wait only where memory requires.
- Fuse pointwise work into the neighbouring kernel (modulation, SwiGLU, rotation,
  residuals) with the specified rounding points.
- Attention without materializing the full score matrix.
- Tile the decoder only if its peak exceeds the denoiser's, and prove seams are absent.

Checks, in this order: pure tests, exact stages (token IDs, masks, noise, schedule,
geometry), teacher-forced stages against both FP32 witnesses and trajectories
within the frozen bars for pear, boat and pitcher, then full images.

## SW2 · Gate: Swift against Rust

Same Mac, same snapshot, release builds, pinned Rust baseline `4e4aa29`. One GPU
lock acquisition per size, warm-up first, order Rust, Swift, Rust, Swift, Rust, with
at least five measured jobs per engine at 512² and three at the larger sizes. No
other builds or heavy processes meanwhile. The three request sizes are 512²,
1024² and 2560×1440, with four steps and identical prompt, seed and initial noise.

| Measure | Passes when |
|---|---|
| Warm job time | Swift median ≤ Rust median at every size (differences within the Rust controls' own spread count as equal) |
| Cold job time | Swift ≤ Rust at 512², fresh process |
| Peak physical footprint | Swift ≤ Rust at every size, from `ri_lifetime_max_phys_footprint` |
| Accuracy | Every exact stage, both teacher witnesses and all trajectory bars |
| Image | Independent look at each pair: no new defect, prompt followed equally |

Footprint alone can flatter file-backed weights, so also report resident size,
Metal allocated size and file-backed bytes. Both engines are measured alike.

All five pass: continue with SW3. Any failure: profile, fix, repeat. If a limit
looks fundamental, stop and give the decision owner the numbers.

## After the gate

| Step | Delivers | Done when |
|---|---|---|
| **SW3 service · approved** | Contracts, cache-backed model store and downloads, daemon, CLI, admission, cancellation, history and telemetry for Klein | Existing schema fixtures and the ported daemon and CLI behaviour tests pass. Studio's real-Engine tests pass against it |
| **SW4** | Z-Image-Turbo | SW2 method against Rust |
| **SW5** | Qwen-Image-2.1-Turbo, then the 40-step base on the same code | SW2 method, Turbo first |
| **SW6** | FLUX 3 Image Klein with the area-limited acceleration policy | SW2 method, exact path above the limit |
| **SW7** | Studio accepts 0.7.x, Benchmark compares both, Rust code removed on the branch, docs updated. Remove `resut-mcp` from README, AGENTS.md, build variants and CHANGELOG when Swift replaces Rust | Full suites, five-model switch, long run, then the decision owner decides on merge and tag |

## SW3 · Service compatibility inventory

Approved 2026-12-30 for Klein in independent review 7 through `ab24c5f`.
The mixed-model admission and eviction findings belong to SW4.

Baseline `4e4aa29`, [CLI and IPC](../adr/0001-local-ipc-and-cli.md),
[paths](../adr/0002-paths-and-permissions.md), [limits](../adr/0003-runtime-limits.md)
and [schemas](../../schemas/README.md). SW3 serves Klein. The remaining
adapters follow in SW4–6. On 2026-12-30, `git log 4e4aa29..main` reached
`932c76b` (0.5.1). T2 Turbo qualification, evidence, replay tests and
diagnostics landed through `4438be3`. The release commits after that
change version metadata, licenses and documentation. No CLI, schema or
store interface changed in this range. No merge here.

| Slice | CLI | Daemon and wire behaviour |
|---|---|---|
| 3a | `--help`, `model --help`, `--version`, `capabilities`, `hardware`, request-file validation in `generate` | Typed contracts, including both evidence revisions. Offline Klein discovery assumes an empty inventory. Rust obtains capabilities by `model_list` then a fresh hello, and hardware by `hardware`. Connect these in 3c. No standalone validation verb. |
| 3b | `model list`, `inspect`, `download`, `import`, `convert`, `remove` | Offline store, `--store-root`, pagination, `--rehash`, `--revision`, `--directory`, `--plan`, `--offline`, `--precision`, `--originals`, `--partial`, JSONL progress and results. Default live reads route to `model_list` and `model_inspect` in 3c. Mutations need the stopped guard. |
| 3c | `start`, `stop`, `status`, `resutd --serve-local` | Local launch, stopped status, hello and version negotiation, `stop`, `status`, `hardware`, model reads and peer authentication. `model_import`, `model_download`, `model_convert`, `model_load`, `model_unload`, `model_remove` are schema operations returning unsupported capability in the live Rust daemon. |
| 3c | `generate --request FILE` with wait, `--detach` or `--events jsonl`, `job list/status/wait/cancel`, `artifact inspect/export` | `generate`, `job_list`, `job_status`, `job_wait` (including events), `job_cancel`, `artifact_inspect`, `artifact_export`. FIFO admission, recovery, cancellation, retention, atomic PNG publication and export. |
| 3d | `maintenance status/drain/resume/lock/health`, `measurement lock HOLDER --ttl-seconds N` | `maintenance_status`, `maintenance_drain`, `maintenance_resume`, `maintenance_lock`, `maintenance_health`, `measurement_lock`. Hold lease connections open. Schema operations `metrics`, `trace_list`, `trace_export` currently return unsupported capability and have no baseline CLI verb. Preserve build variants and telemetry in job results. Advertise `mcp_tools: []`. |

Machine output uses one JSON document plus LF or one event per LF. Preserve
human output for model commands. Exit groups are 0 success, 2 input/path,
3 unsupported/version, 4 unavailable/access, 5 execution/integrity/deadline,
6 cancelled/interrupted, 7 resource/size. IPC uses a four-byte big-endian
length and one UTF-8 object per frame. Client hello, requests and events
allow 64 KiB, server hello and replies 1 MiB. One command per connection,
half-close the writer except for leases. The limits document carries queue,
connection and deadline defaults.

| Slice | Files and environment |
|---|---|
| 3a | `resut`, `resut.build-info` and `Resut_ResutContracts.bundle/{v1,v2}` from the shared schemas. The helper records Git commit and dirty state, Swift compiler and the SHA-256 of Package.swift in `cargo_lock_sha256` (Cargo.lock before SW7 step 2). Rust embeds `RESUT_BUILD_COMMIT`, `RESUT_BUILD_DIRTY`, `RESUT_BUILD_TARGET`, `RESUT_BUILD_COMPILER`, `RESUT_BUILD_LOCK`, `RESUT_BUILD_PROFILE`, `RESUT_BUILD_FLAGS` at build time. Development builds default to Standard. |
| 3b | Data root D is `RESUT_DATA_ROOT` or `$HOME/Library/Application Support/de.brampf.resut.engine`. Store S is `--store-root`, `RESUT_MODEL_STORE_ROOT` or D. S contains `store.lock`, `downloads/PIPELINE/{store.lock,files/INDEX}` and `models/PIPELINE/REVISION/` with `manifest.json`, `original/`, `runtime/`, `converted{,-bf16,-q8,-q4}/` and their manifests and catalog payloads. Recover `pending-import`, `pending-conversion`, `pending-remove`. D holds `model-verification/v1-[hub-]PIPELINE-STORE_SHA256` fingerprint receipts. The developer receipt option selects a private data root for this same format. |
| 3b | Hub H is `HF_HUB_CACHE`, `$HF_HOME/hub` or `$HOME/.cache/huggingface/hub`. Preserve `models--OWNER--NAME/{snapshots/PIN/PATH,blobs/BLOB}`, `blobs/PREFIX/XET`, `.locks/REPO/BLOB.lock`, `BLOB.resutenginev1.incomplete`. Exact per-file names, sizes and hashes are in the [asset catalogs](https://github.com/brampf/resut-engine/tree/swift-migration-evidence/crates/model-store/src). Isolated `.load-*` clones are unlinked. Only explicit downloads use the network. |
| 3c | `RESUT_RUNTIME_ROOT` or the per-user Darwin temporary directory plus `de.brampf.resut.engine` holds `s` and `daemon.lock`. D contains `daemon.log`, `jobs.lock`, `jobs.sqlite3` revision 1 including nullable residency plans and SQLite journals, `objects/.pending-png` and `objects/SHA256.png`. Export through `.resut-export-*/png` to `SHA256.png`. `RESUT_CONNECTIONS`, `RESUT_WAITING_JOBS`, `RESUT_MEMORY_BUDGET_BYTES` control admission. Rust ships `mlx.metallib` locally. Swift uses the Metal and model bundles. |
| 3d | Runtime `measurement.lock`. `RESUT_TELEMETRY`, `RESUT_PROFILING`, `RESUT_DIAGNOSTICS`, `RESUT_TRACE_EVERY`, `RESUT_TRACE_CAPACITY`. |

Creation and serving of private U8/U4 variants are retired under
[ADR 0035](../adr/0035-full-models-only.md). Preserve their schemas,
inventory, history and removal.

**Decision, 2026-12-30.** The Swift Engine ships without `resut-mcp` from
0.7.0 because no client uses it outside its own acceptance exercise.
Rust 0.5.x keeps its server. Preserve the published v1 contracts, including
the `mcp` feature value, and both evidence bundle revisions and fixtures
for Benchmark exports. See [ADR 0038](../adr/0038-native-swift-engine.md).

Run `sh swift/build.sh test`, `sh swift/build.sh build` and
`sh swift/compare-cli.sh` from the root. The last uses a private absent
endpoint. It compares deterministic stdout, stderr and status with
`build/baseline/resut`, checks each executable digest, and checks local
hardware and capabilities separately. The service script checks live discovery.

3a CPU check, 2026-12-30. The release build passed, with 28 tests run and
eight opt-in tests skipped. All 121 fixtures across 22 schemas agreed with
their validity labels. The CLI matched Rust byte for byte in 41 cases.
Version, stopped status and stop matched after excluding build-specific
fields. Exact checks passed for pear and boat (10 each) and the nine tracked
pitcher stages. Pitcher's external noise capture was unavailable here.

### 3b · Klein store

`ResutEngine` has no Metal dependency. Discovery, explicit download and
inference share the pinned catalog and the Rust snapshot fingerprint over
all 18 files. On a hit, inference still isolates the descriptors it uses
and hashes owned buffers. A complete Hub snapshot requires no import.
Explicit private import and BF16 conversion remain available. Removal
never deletes Hub links or blobs. U8 and U4 are inventory and removal only.
The model-operation JSONL result can include the complete manifest and
uses the 1 MiB response limit. Job events retain their 64 KiB limit.

The CPU suite checks receipt invalidation, recovery, scoped removal, leases
and URLSession transfers with an in-process protocol. For the socket test
run `RESUT_LOOPBACK_TESTS=1 sh swift/build.sh test --filter loopbackTransfers`
on a host that allows a loopback listener. It uses only a synthetic cache.
No public download is part of verification.

With `RESUT_SNAPSHOT` set to the pinned Hub snapshot, `sh swift/compare-cli.sh`
also checks the read-only cache and receipt reuse in both directions. Set
`RESUT_STORE_INTEROP=1` for concurrent offline Rust and Swift publishers
in a temporary Hub and both directions of private import, conversion,
original removal and reinspection. This needs APFS cloning and room for
a private conversion. The full exercise passed against Rust 0.5.0, including
identical converted manifests and payload digests. The list comparison
selects Klein because the other four Rust pipelines are outside this slice.
Download plans omit volatile free space from comparison. The coordinator also verified
loopback transfers and interoperation with Rust.

The comparison scripts clear inherited Engine and Hub settings, check
resolved roots and seed separate stores. Only interoperability checks share
temporary state. During each private rehash, the other implementation must
refuse removal with `store_in_use` and preserve staged data. Both directions
passed. Rehash clears the locked receipt first. Conversion hashes the
isolated shard it projects. Publication reuses those checks only when file
identities still match. Download attempts use a 30-second low-speed window
at 1 KiB/s. Locking and verification retain bounded deadlines.

### 3c · Klein service

One worker owns the Klein adapter, its mapped weights and at most one
geometry's graphs. Connection handlers can query and cancel while it runs.
A cancellation or failed job releases the adapter. Denoising checks before
submitting each evaluation and reports completed steps after draining the
corresponding buffers. The queue drains on stop. Startup reconciles
unfinished jobs as interrupted before accepting work. As in Rust, the
live daemon handles inventory and rejects model mutation RPCs. The CLI
guards private changes with the stopped endpoint lock.

Admission charges 14,078,577,094 bytes for active Klein coefficients and
packed headers, including mapped weights that do not appear in footprint.
The first full verification of a new source probes anonymous cloning on the
weight descriptors. Buffered loading reserves all 15,964,212,614 shard bytes
plus 168,120,878 bytes for the transient VAE alignment copy. Private
conversions use the smaller 14,078,577,094-byte mapped charge. Buffered reads and hashing
use the final shared Metal allocation. An unexpected clone failure cannot
allocate buffered weights beyond the admitted budget.
Add 2 GiB plus 3,072 bytes per output pixel for workspace including allocator
overhead. This gives 2.75, 5 and 12.55 GiB of workspace at 512², 1024² and
2560×1440. Margins over SW2 warm peaks are 0.47, 1.08 and 1.09 GiB
(at least 9% at those sizes). Other geometries are estimates. Headroom is
the budget less both charges. The budget defaults to 75% of physical memory.
Pressure triggers idle unloading and a two-second grace period with 100 ms
rechecks at admission and execution checkpoints.

CPU coverage uses a fake generator, socket pairs and temporary roots.
Run `sh swift/compare-service.sh` for the private listener with an empty
cache. With `RESUT_GPU_TESTS=1` and `RESUT_SNAPSHOT` pointing to the pinned
Hub snapshot, the script holds the GPU lock, exercises both CLIs against
both daemons, reopens the same database in each direction and compares
Swift pixels with `resut-dev`. The coordinator verified both service runs
on the 3c commit, including shared history and identical Swift pixels.
The coordinator also checked refusal of private mutations while live.
The post-review script samples physical footprint at 512×512, 768×512
and 512×512 in one Swift daemon, cancels at load and decode and checks
reload after a failed publication. The coordinator verified these checks.
Across 18 size changes the daemon stayed between 2.4 and 2.8 GB.

First verification previously drove the daemon's lifetime peak to 18.48 GB
versus 2.42 GB with a receipt. In a separate CPU process, verifying a
256 MiB sparse file grew the peak by 269,811,904 bytes before the fix and
4,374,528 bytes with the reusable reader. The regression limit is 64 MiB.
Hashing the pinned cache took 5.10 and 4.94 seconds serially, 2.59 seconds
in both three-reader runs. Bulk verification uses up to three 4 MiB buffers.
Operations emitting progress remain serial. A full Swift CLI rehash took
2.72 seconds. In a separate rehash the last sampled lifetime peak was
16,941,512 bytes (50 ms polling interval). Before loading the adapter,
the host script now checks the lifetime peak against the 512² workspace
allowance of 2.75 GiB. This daemon measurement awaits a host run.

The daemon looks up discovery, catalog, validation, prompt and size
allowances and the adapter factory by model ID. Only Klein is registered.
One worker owns one resident adapter. Dispatch verifies the source again
and unloads a stale adapter before running a queued job. Hello checks
receipts without hashing. Shutdown drains accepted jobs, allows handlers
five more seconds and interrupts their remaining socket operations.

### 3d · Lifecycle, measurements and evidence

Maintenance drain suspends admission while accepted work finishes. An idle
maintenance lock blocks generation. A measurement holder keeps the daemon
ready for jobs, owns the runtime `measurement.lock` and releases its ordinary
connection slot. Either lease excludes stop, phase changes and another lease.
Closing its socket releases it. Measurement expiry also releases it.

`sh swift/build.sh test` defaults to Standard. Append `--disable-default-traits`
for Minimal, `--traits Profiling` for Observable or `--traits Diagnostics` for
Research. Run the default build last.

Compiled collectors accept 0 or 1. Telemetry and profiling default on,
diagnostics off. Sample the first dispatch and then every
`RESUT_TRACE_EVERY` dispatches (1–1,000,000, default 1). Keep at most
`RESUT_TRACE_CAPACITY` events (1–128, default 128) plus fixed plan, host
and collector counters. Successful jobs carry the measurements in history.
Stage durations measure host time between completions. A denoising step
includes the Euler update and can overlap encoding of the following step.
Profiling reports available Metal device intervals. Allocation sizes are
Metal counters. Individual kernel times and allocation lifetimes are
unavailable. The model adapter uses no MLX counters. Research with
`RESUT_DIAGNOSTICS=1` drains each step before velocity reuse and summarizes
at most 256 elements per tensor. It retains no samples. Repeated steps share a summary per operation.
Reference deltas require the separate validation runner.

The service comparison checks each CLI against the other daemon for drain, health, resume,
status, measurement exclusion and expiry.

CPU check, 2026-12-30. Each of the four variants executed 80 tests with
10 opt-in skips and reported its expected build identity. The Standard
release build, 72 CLI byte comparisons, read-only Hub checks, and
receipt reuse in both directions passed. Exact stages
passed for pear and boat (10 each) and the nine tracked pitcher stages.
Live cross-engine lease checks and GPU telemetry await host runs.

**Client integration remains open.** The current Studio client accepts
SemVer 0.3.x, 0.4.x and 0.5.x excluding prereleases at patch zero. The
development identity is `0.5.1-swift.dev`. Studio checks discovery revision
1, CLI revision 1, a matching live build apart from the binary digest, an
executable sibling `resutd` and a readable regular `mlx.metallib`.
Swift instead needs `resut.build-info` and the four SwiftPM resource bundles
for ResutContracts, ResutEngine, ResutModels and ResutMetal. There is no
MLX library in this build. Studio needs a native companion check. Its
journey test also requires Z-Image-Turbo, and the 0.5.x cache test requires
all five models. A Klein-only client test or a later integration gate is
needed. No client code is part of the Engine build or tests.

For generation the client checks `text_to_image`, installed BF16 with a
usable state (available, loading, resident or unloading), profile, bounds,
alignment, area, steps and admission. The journey checks replay, ordered
events, verified PNG export and recovery after killing its private daemon.
The cache test requires a cache-backed BF16 row, positive cache bytes and
zero private bytes for every model. It expects Klein, Z-Image-Turbo, FLUX 3
and both Qwen-Image-2.1 variants on 0.5.x.

After the companion check and model prerequisites are met, run these from
the Engine checkout with `STUDIO` set to the client checkout, the shared
GPU lock configured and the required snapshots already cached. The
journey uses the client's default Hub and a fresh private store. The
second test takes an explicit `HF_HUB_CACHE` and acquires its own lock.

```sh
cli="$PWD/build/swift/product/release/resut"
(
  set -eu
  cd "$STUDIO"
  umask 077
  root=$(mktemp -d /private/tmp/resut-journey.XXXXXX)
  mkdir "$root/store"
  lockf -k "$RESUT_GPU_LOCK" env \
    TEST_RUNNER_RESUT_STUDIO_REAL_ENGINE=1 \
    TEST_RUNNER_RESUT_STUDIO_TEST_ROOT="$root" \
    TEST_RUNNER_RESUT_STUDIO_TEST_STORE="$root/store" \
    TEST_RUNNER_RESUT_STUDIO_TEST_CLI="$cli" \
    nice xcodebuild -jobs 4 -project 'macOS/Resut Studio.xcodeproj' \
      -scheme 'Resut Studio' -destination 'platform=macOS,arch=arm64' \
      -derivedDataPath "$root/DerivedData" \
      -only-testing:ResutStudioCoreTests/RealEngineTests/testRealEngineJourney test
)
sh "$STUDIO/tools/check-cached-models.sh" "$cli"
```

### SW4 · Z-Image-Turbo

Approved with fixes in review 8, 2026-12-30. Klein and Z-Image share the catalog and receipt code,
Qwen3 blocks, tokenizer, pair rotation, SDPA and VAE decoder. The bundle chooses
the pinned assets, runtime files, conversion and validation settings. Z-Image uses
the assistant prefix, valid rows at layer 34 and a 16-channel VAE without a
post-quantization convolution. Both profiles have scalar prompt limits. A profile
can charge a verified tokenizer's prompt cost and use a worst case for discovery.

The worker retains another current model only if the combined estimate fits half
of physical memory or the explicit budget. Submission assumes earlier work
can finish. Dispatch and pressure reclamation protect queued models. Running
checkpoints can release idle adapters. A verified tokenizer counts once outside
the service condition. The queued job retains that allowance.

The **provisional** Z-Image estimate charges the used text and VAE shards,
half the original transformer bytes and 1 MiB per used shard for headers.
Add 2 GiB and 4096 bytes per pixel. Casting originals adds a 32 MiB
allowance for the measured reader overhead. For buffered originals, take the
larger of the three FP32 shards together or the pixel allowance. Private BF16
and warm dispatch of a current adapter need neither casting scratch nor the
FP32 source. The cast overlaps text. The worker publishes residency and counts
a load only after all cast lanes have joined successfully. Cancellation is
checked per 4 MiB cast chunk and per 8 MiB buffered read. The selected loader rounds the FP32 transformer
once into an owned BF16 buffer. Four workers cast disjoint ranges while the
tokenizer and text encoder run. Inference writes no converted weights. Explicit private store conversion
uses Rust's revision 2 with per-tensor cast metadata.

The residual stream, small projections, modulation and Euler state use FP32.
Large products take BF16 inputs. As in P8 the nine-point schedule runs eight
evaluations. The frozen Z-Image trajectory compares with the BF16 capture and
checks the unchanged last sample as scheduler_08. Only the teacher run evaluates
denoiser_08. All ten teacher stages use the approved comparison with Rust against
both FP32 witnesses. The evidence lives under `build/teacher/z-image-turbo/`.
Use the G3a artifact root for `RESUT_REFERENCE`. It includes pitcher.

CPU checks passed for all three cases, 33 Z-Image and 30 Klein exact comparisons,
including Z-Image's boolean mask, decoder input and velocity sign. The release
suite ran with the pinned Z-Image snapshot. The Rust control built offline and
the Metal source compiled offline. Both engines read each other's Hub receipts.
Host results before the parallel cast and rotary correction, 2026-12-30.
The smoke image was clean. At 512², casting at load took 4.62 s warm and
21.3 GB Metal versus 6.44 s and 34.3 GB for graph casts, with identical pixels.
Rust took 6.2–6.3 s (22.8 GB footprint, 22.1 GB MLX peak). All 30 teacher
pairs passed. The trajectory gate remains open on all three cases.

G3a pear denoiser_00 BF16 versus FP32 has RMSE 0.0369545 and cosine
distance 0.000211481. Equal uncorrelated errors predict RMSE and small-angle
cosine ratios of √2/1.25 and 2/1.25. Observed RMSE ratios at this step are
1.137, 0.806 and 0.732 for pear, boat and pitcher. The pear match alone
cannot establish independence. The spec rounds the rotary angle before
trigonometry. Swift now does this too.

Run `sh swift/z-sweep.sh build`, then `step pear` and `step boat`. For each case
run `rust`, `rounded`, `original` and `full` with the case as second argument.
The full runs compare core and the two lowest geometric mean first-prediction
cosine distances to G3a FP32 across pear and boat. Under `build/sw4/control`,
`weight_only` compares identical local FP32 trajectories with rounded versus
original transformer weights. Arithmetic errors use the rounded FP32 control
as origin. These are trajectory differences, including upstream drift.
`local_fp32` measures the original-weight control against G3a. Correlations
are centered Pearson coefficients, omitted for zero variance. Timing includes
separate solver submissions in this diagnostic. Confirm the selected arithmetic
with `sh swift/z-image.sh stages` and product timings before acceptance.

Noise, seed 42, 32,768 FP32 samples against the Rust black box. Scalar logf
and double log rounded to Float each differed in 427 entries (maximum
4.77e−7). Accelerate vvlogf differed in 1,246 (maximum 7.16e−7). Keep logf.
Recorded-noise gates do not establish service noise identity.

#### SW4b · Z-Image arithmetic and loading, 2026-12-30

Selected `qk` for Z-Image only. Keep the normalized, gain-scaled query and key
in FP32 through rotary arithmetic and round at the attention input. Klein is
unchanged. The choice followed the sweep. Pear and boat are the small
512×512-class cases, actually 256×256 and 320×256. Pitcher is 1024×1024.
The geometric mean covers ten trajectory observations, including the repeated
terminal sample. GPU times are diagnostic runs with separate solver commands.

| Case | Core cosine to FP32 | QK cosine to FP32 | Core / QK GPU ms | Worst QK / Rust error |
|---|---:|---:|---:|---:|
| Pear | 1.50e−4 | 3.49e−5 | 1479 / 1478 | 0.556 |
| Boat | 1.03e−4 | 2.36e−5 | 1782 / 1812 | 0.431 |
| Pitcher | 2.17e−4 | 3.15e−4 | 21741 / 23589 | 0.694 |

Pitcher regressed against core. Against G3a FP32, QK beat the Rust control
in all 90 comparisons (mean absolute, RMSE and cosine distance at each stage).
The small-case timings were within observed noise. These observations do
not measure repeatability, 512² product latency or QHD accuracy or performance.

| Text cosine distance to FP32 | QK | Rust | BF16 reference | QK / reference error correlation |
|---|---:|---:|---:|---:|
| Pear | 8.74e−7 | 1.71e−5 | 1.75e−5 | −0.297 |
| Boat | 8.90e−7 | 1.84e−5 | 1.82e−5 | −0.292 |
| Pitcher | 1.02e−6 | 1.88e−5 | 1.93e−5 | −0.274 |

The text errors relative to FP32 point partly in opposite directions, increasing
their distance to each other. The unchanged BF16 bars still fail text cosine
(pear 1.037×, boat 1.029×, pitcher 1.011×), boat text maximum channel relative
L2 (1.024×), boat decoder cosine (1.024×) and boat final cosine (1.020×).
The 30 teacher pairs passed on the preceding core build. Rerun them on qk
with `sh swift/z-image.sh stages`, including all three full runs.

**Trajectory decision, 2026-12-30.** After seeing these results, the decision
owner approved a Swift criterion for Z-Image, both Qwen-Image models and
FLUX 3. The old bars can reward shared rounding. Z-Image text exceeded them
with about one twentieth of Rust’s cosine distance to FP32. For every case
and stage compare both engines to the same captured FP32 trajectory. Swift
must be no worse in each of mean absolute error, RMSE and cosine distance.
Report maximum absolute and channel errors. Klein keeps its existing bars
and reports the comparison. All exact stages, tolerance files and Rust
limits stay unchanged. This supersedes Turbo C for Swift. A and B remain
informational. FLUX 3 implementation follows in SW6.

The Rust control runs the shipping pipeline with captured noise. A single
manifest covers the teacher and trajectory producers. Verify checks the
current binaries, model pin, capture and fixture digests, case, group, stage,
precision, output length, finiteness and digest. It recomputes Swift live.
Missing or invalid evidence fails. The [historical Rust distances](SW4-rust-trajectory.json)
are the `stages.*.rust` rows of the SW4b full QK reports, identical across
the three full variants, using recorded inputs and the verified pinned model.
Rust control SHA-256 `6b11d2739b2b051087175f9f7b9f12a009008aea15bc649c305cf147ea580515`.
This historical comparison does not affect the verdict.

The host measured 18.7–20.5 s for the first 512² job after parallelizing
mapped reads, with 44.9 GB sampled Metal. A CPU-only reproduction using four
interleaved readers and mapped fresh clones took 11.99 s across the three
shards, even without Metal. The new path streams contiguous quarters with
four 4 MiB pread buffers and SIMD round-to-nearest-even into one BF16
destination. No FP32 transformer buffer is registered with Metal. The
non-cloning fallback still requires the separately budgeted owned host copy.

With fresh APFS clones and no disk-cache purge, the CPU benchmark took
1.85 s including isolation and header checks after verification. Peak footprint
above the 12,309,817,472-byte host destination was about 24 MB. Run
`RESUT_CAST_TEST=1 sh swift/build.sh test --filter transformerCast` with
`RESUT_SNAPSHOT` pointing to Z-Image. Metal wiring, simultaneous text execution
and first-image latency remain unmeasured on this build. A Klein CPU probe
using its read-ahead pattern followed by one touch per page took 0.762–0.780 s
on three fresh transformer clones. No evidence connects its isolated 10 s
delay to Metal wiring.

### SW5 · Qwen-Image-2.1

**Implementation handoff, 2026-12-30.** Turbo precedes base. Both are local-only
research/evaluation profiles with independent asset manifests and tokenizer pins.
Both share the tokenizer, causal language graph, rotation, attention, Euler,
convolution, PNG and service adapter. The new path keeps FP32 running states
and rotates normalized Q/K in FP32 before BF16 SDPA. Each layer computes the
causal caption prefix once and caches K and V for image queries. The single-frame
FP32 decoder submits the prefix once and the last three stages once per band.
The band height follows the memory budget below. It retains alpha through verification and
emits RGB without compositing. Developer timings split decoder encoding from
the wait for completion and report graph and feed time within encoding.

**Host baseline.** On 3ffd717 the 256² and 512² Turbo images looked clean.
Warm 512² took 13.2 s versus Rust’s 9.5 s. The goal is 6.5 s. The previous
3.4 s decoder wall included loading and many waits. Their individual costs
and the revised GPU times remain unmeasured.

**SW7 correction to the memory results below.** Metal wiring of a read-only
`MAP_PRIVATE` mapping copied 9 GB of a 9 GB file into anonymous pages on the
reference host. These survived idle time and were missing from process
footprint. Earlier file-backed byte counts describe the mapping sizes, not
how much memory remained evictable. The Engine now uses `MAP_SHARED` with
`PROT_READ` on the same unlinked clones. The clone isolates cache mutations.
Admission still charges the active weights.

**Mapped reuse.** The adapter keeps isolated text and transformer mappings,
starts read-ahead in that order and prepares the FP32 VAE during denoising.
The serial stages need only their own active coefficients on the GPU. There
is no explicit residency request. Inactive clean mapping pages are evictable
when no command needs them. Owned buffers cannot be reclaimed that way.
On the CPU, touching one word per page in a fresh 512 MiB Turbo text clone
took 168 ms and 32,762 page-ins. The first transformer shard took 149 ms
and 32,766 page-ins. Second passes took 0.21 and 0.22 ms, both with zero
disk bytes and page-ins. This measures mapping reuse without Metal or pressure.

**Turbo memory investigation, 5efb51c.** Quiet-host medians in seconds,
peaks in GiB and sampled Swift Metal in decimal GB. QHD failed both gates.

| Size | Rust / Swift warm | Rust / Swift peak | Metal |
|---|---:|---:|---:|
| 512² | 9.49 / 6.81 | 14.6 / 6.3 | 37.3 |
| 1024² | 38.98 / 34.87 | 14.5 / 12.2 | 43.0 |
| 2560 × 1440 | 150.7 / 181.3 | 16.1 / 28.1 | 57.7 |

At 512² the verified first image took 12.5 s versus Rust’s 10.1–10.4 s.
In the faster first Swift run, text and denoising together read 29.8 GB.
The second text passes took 1.72 and 0.31 s in the two runs with only
25 MB and zero disk reads respectively. Wiring, faults on resident pages
or queue delay could contribute. No timing identifies a unique cause.
Compare stage `_enqueue_ms`, `_overlap_ms`, `_wait_ms` and GPU intervals
before changing read-ahead. There is no second mapping pass on a quiet host.

Between warm QHD jobs Metal still showed 57.698 GB. Subtracting 31.765 GB
of mapped shards and 1.012 GB of FP32 VAE leaves **24.921 GB**. This is
close to the 24.8 GB footprint but the counters measure different things.
The old explicit prefix destinations totalled 2,721 MiB and the largest
band 3,352.5 MiB. The serial model retained neither array by design. Even
adding both cannot explain that residual. Cached executable workspaces,
MPS temporary heaps and retained graph bindings are candidates. The old
samples cannot distinguish them. Warm decode read 8.9–13.9 GB and took
35–48.5 s for 10.1–10.4 GPU seconds. Zero process page-ins does not exclude
GPU-related disk traffic or prove swap.

**Owned allocation table.** Product generation, APFS clones, 32 retained
tokens (46 text rows). MiB of logical Metal storage before allocator
rounding. Counts grouped on a row are totals. Only rows marked retained
survive a job by design. Verification additionally saves captured outputs.

| Stage and buffer | 512² | 1024² | QHD | Lifetime |
|---|---:|---:|---:|---|
| FP32 VAE coefficients | 965.39 | 965.39 | 965.39 | retained after first load |
| Turbo text cosine and sine, BF16 | .011 | .011 | .011 | retained per geometry |
| Base text cosine and sine, FP32 | .022 | .022 | .022 | retained per geometry |
| Turbo IDs, BF16 mask and two FP32 states | 1.442 | 1.442 | 1.442 | text |
| Base IDs, FP32 mask and two FP32 states | 1.446 | 1.446 | 1.446 | text |
| Turbo conditioning, BF16 | .25 | .25 | .25 | text to denoiser |
| Base conditioning, FP32 | .5 | .5 | .5 | text to denoiser |
| BF16 noise | .125 | .5 | 1.76 | text to denoiser |
| K and V, 32 layers | 16 | 16 | 16 | denoiser |
| Prefix pair, phases and mask | 1.018 | 1.018 | 1.018 | prefix submission |
| Scale, modulation and time features | .079 | .079 | .079 | one stream |
| Image phases | .5 | 2 | 7.03 | denoiser |
| Current, velocity, next, FP32 | .75 | 3 | 10.55 | step, final sample to decoder |
| Image state pair **inside arena** | 32 | 128 | 450 | denoiser only |
| Decoder input after latent scaling | .25 | 1 | 3.52 | prefix |
| Arena A | 288 | 274.5 | 1080 | decoder scratch |
| Arena B | 144 | 137.25 | 540 | decoder scratch |
| Arena C | 72 | 72 | 270 | decoder scratch |
| Arena quarter-resolution plane | 72 | 288 | 1012.5 | prefix through final band |
| RGBA output | 4 | 16 | 56.25 | decoder through PNG |
| **Arena plus RGBA** | **580** | **787.75** | **2958.75** | released each job |

Use only the rows for the selected model. For L text rows and T retained
tokens, IDs and two residual states cost 4L and 32768L bytes in both.
Mask, phases and conditioning cost 2L², 256L and 8192T bytes on Turbo,
or 4L², 512L and 16384T on base. K/V costs 524288 bytes per retained token. The
decoder reuses the image pair's allocation after Euler drains. Entry,
mid-block residuals, QKV, context, projection, skips, upsampling and the
last convolution use non-overlapping views for simultaneous inputs and
outputs. No separate tile copies. CPU pixel extraction can use 16 bytes
per pixel for RGBA, 12 each for RGB and rescaling, then 3 each for RGB8,
scanlines and compressed PNG data plus framing. These are job locals.

The 3 GiB budget includes the quarter-resolution plane and RGBA. Each
quarter-resolution row including halo needs 8064 bytes per image column
across A/B/C, each also large enough for a prefix state. QHD uses five
72-row bands with 12 halo rows on each side. Edge windows shift inward
to keep a single compiled shape. 512² fits one band. After SW5f,
1024² uses seven bands of up to 37 rows (61 with halo). The window target
grows linearly with area from 65,536 column-rows at 1024² to 245,760 at
QHD, with a 48-row floor subject to the 3 GiB cap. CPU tests
cover the budget and halos for all 4,827 legal geometries.

Qwen supplies uncached temporary heaps to MPS and drops compiled graphs
when more than 1.5 GiB remains outside mappings and the shared arena.
After each stage it releases Metal bindings while retaining isolated mappings.
The next stage can rebind without cloning. Check `*_heap_requests` for
provider use, `*_owned_bytes` for sampled Metal less mapped bytes,
`*_owned_before_trim_bytes` and `*_owned_after_bytes` for the effect of
graph release, and `*_explicit_after_bytes` for live Engine allocations.
The three `idle_*` counters sample after the job pool drains. Internal
allocations between samples can be missed. The revised 1024² target
of about 6 GB decoder-owned and bit equality need another host run.

**Other models at QHD.** Klein and Z-Image already reuse 1,800 + 900 +
900 MiB decoder buffers. Four latent attention planes add 225 MiB. With
latent/projected inputs, statistics, conditioning, phases and active VAE
weights, the explicit decoder-stage totals are about 3.86 GiB for Klein
and 15.30 GiB for Z-Image including its 11.46 GiB owned transformer cast
(original source). Their denoiser state pairs use 349.5 and 422.8 MiB
respectively at 32 caption tokens. These are code-derived live payloads,
excluding graph internals. Neither keeps explicit activation arrays across
jobs. Their heap policy and arithmetic are unchanged.

**SW5f host measurements at cdc3d2f.** Turbo, seconds and decimal GB.
Stage columns give wall / GPU / disk read (text omits GPU). Peak and idle
are process footprint. VAE gives owned Metal before / after graph trim.
Idle owned and explicit were both 1.01 GB throughout.

| Size/job | Total | Text | Denoiser | VAE | Peak | Idle | VAE owned | Metal |
|---|---:|---|---|---|---:|---:|---|---:|
| 512²/1 | 13.58 | 2.85/27.24 | 9.85/5.17/2.62 | .56/.50/0 | 4.73 | 1.92 | 3.88/1.02 | 36.78 |
| 512²/2 | 7.56 | 1.55/0 | 5.43/5.27/0 | .54/.50/0 | 4.74 | 1.99 | 3.88/1.02 | 36.78 |
| 512²/3 | 6.39 | .24/0 | 5.57/5.51/0 | .54/.50/0 | 4.74 | 2.63 | 3.88/1.02 | 36.78 |
| 512²/4 | 6.53 | .24/0 | 5.71/5.65/0 | .55/.50/0 | 4.74 | 1.63 | 3.88/1.02 | 36.78 |
| 1024²/1 | 37.83 | 2.91/27.16 | 31.02/26.69/3.07 | 3.40/2.04/.01 | 15.38 | 2.74 | 12.49/1.03 | 48.78 |
| 1024²/2 | 35.33 | 4.38/1.17 | 28.17/26.99/0 | 2.60/2.51/0 | 15.42 | 4.70 | 12.49/1.03 | 48.78 |
| 1024²/3 | 32.07 | 1.40/0 | 27.54/27.06/0 | 2.94/2.48/0 | 15.42 | 1.22 | 12.49/1.03 | 48.78 |
| QHD/1 | 149.11 | 2.84/26.20 | 134.51/130.78/3.65 | 10.87/10.23/.01 | 14.48 | 1.31 | 10.86/1.08 | 47.65 |
| QHD/2 | 140.05 | 2.82/.42 | 126.43/125.11/0 | 10.20/10.13/0 | 14.54 | 1.33 | 10.86/1.08 | 47.65 |

All three images retained their hashes. Pear, boat and native decoder checks
passed. QHD job 2 sampled 1.02, 7.43 and 15.89 GB owned at stage peaks.
Of 47.65 GB sampled Metal, 31.76 GB was clean mapped storage. The drop
from 10.86 to 1.08 GB at decoder trim demonstrates graph retention.
The old 24.8 GB idle footprint cannot be attributed entirely to it.

**Staged admission after SW5f.** Charge the FP32 VAE (1.012 GB) and
768 KiB per retained token plus the largest of these working sets.

- Text shards (17.53 GB including inactive layers, 15.14 GB active) plus 3 GiB.
- Transformer shards (14.23 GB) plus the arena and 4 GiB.
- Decoder reserve of 16 KiB/pixel bounded to 4–16 GiB, still covering
  the pre-banding 1024² peak.

**SW7 · 2026-12-31.** Base and Turbo now always stage the text encoder
and transformer. In three Turbo jobs per fresh daemon, the peak increase
in system anonymous, wired and compressed memory was 35 GB with both
bound and 18.4–20.8 GB staged (Rust 0.5.1 used 15 GB). Warm times were
6.24–6.86 versus 6.55–7.04 s at 512² and 30.1–34.3 versus 30.1–30.6 s
at 1024², respectively. Shared mappings make rebinding cheap. Only the
staged column below applies now. The other Swift column is historical.

Clean mappings remain available to the OS for eviction. Buffered fallback
drops inactive allocations and authenticates them again on demand.
The reserves are empirical. The table gives GiB at 32 retained tokens.
Rust 0.5.1 stages execution but charges 30,379,334,224 + 1,245,708,288
bytes, 896 MiB, 2560 bytes/pixel, the same prompt allowance and another
506,140,968 bytes for Turbo.

| Geometry | Swift staged | Swift both bound | Rust base | Rust Turbo |
|---|---:|---:|---:|---:|
| 512² | 20.30 | 35.11 | 30.98 | 31.45 |
| 1024² | 20.30 | 46.55 | 32.85 | 33.32 |
| 1536² | 20.30 | 46.55 | 35.98 | 36.45 |
| QHD | 21.05 | 46.55 | 39.14 | 39.61 |
| 2048² | 21.08 | 46.55 | 40.35 | 40.82 |

With no other jobs, pressure or retained models, default budgets on 32,
48 and 64 GiB hosts are 24, 36 and 48 GiB. Swift admits all listed sizes
on each for this prompt. The former policy kept both bindings at none, 512² only and all
respectively. Rust admits none, through 1536² base or 1024² Turbo, and
all respectively. At 8,191 tokens add 5.98 GiB. Then Swift admits none,
all and all, Rust none, none and all. Worst-prompt discovery can therefore
show no square on 32 GiB even when a short request fits. These are plan
calculations, without host trials on smaller machines.

**Text latency.** Cold process reads included concurrent transformer
read-ahead. At 9e3cf9e this work started after text submission, or after
text drained when staged. Disk reads alone cannot explain the second 512² job.
Metal manages residency implicitly. Under the `text_encoder_` prefix,
`bind_ms` measures weight preparation, `read_ahead_ms` completed
asynchronous page hints, `encode_to_commit_ms` time through first submit,
`first_commit_ms` the CPU call, and `commit_to_kernel_ms`,
`kernel_to_gpu_ms` and `commit_to_gpu_ms` the first root's scheduling
when timestamps permit. These overlap. `gpu_ms` covers the union of GPU
intervals. None directly measures page-table work. The developer command
now always reports `staged_residency` as 1 for Qwen.

**Checks.** All five [Q1](Q1-qwen-image-reference.md) and five
[T2](T2-qwen-turbo-reference.md) exact replays passed with the pinned cache and
captures. The 0.5.1 CLI comparison includes both Qwen plans and offline errors.
Synthetic tests check delayed ctime recovery and rejection of changed bytes.
P8 retains nine scheduled Z-Image steps and runs eight evaluations. On the first
host build Turbo pear passed A with worst ratio 0.008. C had two pear
maximum errors over 1 (1.22 and 1.08) and none on boat. The first-step
pear RMSE ratios were 0.692 for qk, 0.587 for rounded and 0.683 for
attention32. One step does not decide the arithmetic.

Swift reports [T2](T2-qwen-turbo-qualification.md) A and B including the
four native caps. The four smaller Turbo cases repeat the product run and
check tensors and PNGs. Base reports Q1 limits including the scoped pitcher
exception. Isolated text and denoising use Swift32 and MLX32. For isolated
decode both engines receive the FP32 capture’s own latent and compare with
its independent decoded output. Using Rust as its own witness would give
zero distance by identity. B still uses the primary latent.

**SW5b arithmetic, 2026-12-30.** Selected W on all eight isolated Turbo
steps of pear and repairs. W is `time32+mod32+image32+text32+head32+mlp32+solver32`.
Across the three deciding metrics its geometric mean Swift/Rust error ratio
was 0.249 and its worst was 0.631 (qk 0.659 and 2.508). Repairs GPU time was
26.7 s versus 27.3 s. W is the FP32 time embedding, modulation, image and text projections,
output head, MLP activation arithmetic and Euler state with BF16 large
products. W still rounded the scalar before the embedding. W+time also
keeps t/1000 in FP32 through the sinusoid. Both Qwen products now use
W+time. Recorded BF16 times remain exact checks and isolated inputs.
The verifier separately checks the FP32 schedule and captured model times.

**SW5c trajectories, 2026-12-31.** Selected on pear and repairs, confirmed
on boat and pitcher, then at native size. Base GPU qualification is pending. Each Turbo case compares 57 Swift/Rust error ratios against FP32
(19 stages times three deciding metrics). The sweep code has been removed.

| Case | Role | W ratios > 1 | W+time geometric mean | W+time worst | W+time ratios > 1 |
|---|---|---:|---:|---:|---:|
| pear | selection | 14 | 0.115 | 0.346 | 0 |
| repairs | selection | 0 | 0.052 | 0.592 | 0 |
| boat | confirmation | 0 | 0.170 | 0.694 | 0 |
| pitcher | confirmation | 0 | 0.069 | 0.356 | 0 |

Pear’s worst ratio with W was 1.509. The scalar change alone removed
all 14 misses. At step 1 the previous first sinusoidal argument differed
from FP32 by 2.016 radians.

**Isolated Qwen decoder decision, 2026-12-31.** After seeing the results,
the owner approved an allowance for both Qwen models only in part
`decoder`, stage `vae_decode`. Both engines and the captured witness use
FP32 on the same input. For each of RMSE, cosine distance and mean
absolute error (only if it has a frozen limit), Swift must equal or beat
Rust or use at most 0.001 of that metric’s frozen gate B limit. Use the
case’s frozen decoder ceiling for base. Neither file supplies a mean
limit, so report mean without gating it here. Full trajectories including
decode and final image retain the previous rule. Rust and frozen files
are unchanged.

At 8c7db77 only pear and boat exceeded Rust on isolated decode. Swift/Rust
mean absolute errors were 3.20e-7/2.75e-7 and 2.48e-7/2.37e-7 respectively.
Pear ratios were 1.164 mean, 1.031 RMSE and 1.046 cosine. Boat exceeded
Rust in mean (1.044) and cosine (1.036). Splitting a fused multiply-add
moved pear RMSE from 1.031 to 1.035 and boat cosine from 1.036 to 0.937.
Across five captures Swift used at most 2.891e-5 of the RMSE ceiling and
1.450e-9 of the cosine ceiling.

**Turbo accuracy complete on all five cases.** Applying the decision to
the recorded 8c7db77 results, pear, boat, repairs and pitcher passed text,
denoiser, trajectory and A with worst Swift/Rust ratio 0.694 outside
isolated decode. Native passed all parts, using 0.056 of A. Its worst
Swift/Rust ratios were 0.404 for denoising, 0.357 for trajectory and 0.948
for isolated decode. Current-build receipts must be regenerated after
rebuilding the verifier. The Turbo performance comparison at `5efb51c` failed at QHD.

**Warm text outlier.** A 512² job spent 3.4 s in text instead of 0.25 s.
One resident model retains the mappings and only requests read-ahead on
creation. In a CPU probe a 512 MiB text pass took 166 ms and 32,762
page-ins. After two passes over 512 MiB of transformer weights the text
pass took 0.30 ms with zero page-ins and disk bytes. This does not reproduce
the full working set or indexing load. Stage `_pageins` and
`_disk_read_bytes` are process deltas including concurrent work. They can
show renewed I/O but cannot identify which file faulted or why.

**Time scalar measurements.**

| Turbo step | FP32 | BF16 | BF16 minus FP32 |
|---|---:|---:|---:|
| 0 | 1 | 1 | 0 |
| 1 | 0.978452981 | 0.980468750 | +0.002015769 |
| 2 | 0.954180002 | 0.957031250 | +0.002851248 |
| 3 | 0.926626027 | 0.929687500 | +0.003061473 |
| 4 | 0.895079970 | 0.894531250 | −0.000548720 |
| 5 | 0.845148027 | 0.843750000 | −0.001398027 |
| 6 | 0.704533994 | 0.703125000 | −0.001408994 |
| 7 | 0.414568007 | 0.414062500 | −0.000505507 |

Klein also rounds twice in the product and retains FP32 in the witness.
Z-Image uses FP32 (1000−t)/1000 in both. FLUX 3 specifies source and target
times divided by 1000 before model rounding, ending at zero. Rust keeps both
scalars and angles in FP32 like the witness. No other model changed.

Build the controls with `sh drafts/swift/teacher/build.sh`.
Run `sh swift/qwen.sh turbo smoke` before longer jobs. Set `RESUT_REFERENCE`
to the directory containing the pipeline directory. Use `sh swift/qwen.sh turbo PART CASE` or substitute `base`.
Run `text`, `decoder`, `denoiser` and `trajectory` individually. `stages`
groups the first three. Turbo reports B during isolated checks and C
during trajectory. Run `A` separately. A fourth argument splits long
runs into `rust`, then `mlx32` (text and denoiser only), then `swift`.
Omit it to collect the required controls and verify. Successful parts
resume under `build/sw5`. Each process acquires the GPU lock separately.
At 2048² allow minutes per trajectory, especially for FP32 and 40 steps.
`512`, `1024` and `2560` run one job by default and accept a repeat count.
The last size is 2560 × 1440.

## Sharing the Mac

- Every GPU command runs under `lockf -k "$RESUT_GPU_LOCK"`, one case at a time.
- Swift builds use at most four jobs under `nice`, and don't start while
  `resut-bench` or another timing run holds the lock.
- Codex sessions stay sandboxed and can't reach the GPU. They prepare exact
  commands. The coordinating session runs them and returns the results.

## Results

### Decision · GO for the SW1 denoiser

The coordinating session measured these mean wall times in ms on M5 Pro.
Each cell lists MLX / MPSGraph / own kernels (two SIMD groups). These
arithmetic cases passed the synthetic FP32 checks.

| Tokens | Attention | Up | Down |
|---:|---:|---:|---:|
| 1536 | 2.77 / 2.44 / 3.85 | 10.4 / 10.2 / 10.1 | 5.9 / 4.8 / 4.9 |
| 4608 | 12.2 / 10.9 / 27.8 | 31.1 / 30.6 / 29.9 | 15.3 / 14.1 / 13.8 |
| 14912 | 130.8 / 120.7 / 355 | 100.3 / 100.1 / 97.0 | 46.3 / 44.8 / 46.2 |
| Text 512 | 1.68 / 1.31 / 2.02 | — | — |

Online attention was accurate. GPU ms for online / graph were 3.86 / 1.53
at 1536, 32.6 / 10.73 at 4608 with four groups (36.8 / 10.73 with two),
and 1.09 / 0.53 for text. Serial slab with two groups took 2.72 / 1.55 at
1536. Runtime MPP compilation worked with the component installed.

**Unresolved convolution failure.** Even after explicit padding and clipped
stores, MPP selftest maximum absolute error remained 7.361. Exclude it.
MLX also missed the 128×128×512 FP32 convolution check (0.43 maximum
absolute error). Graph measured 0.028. Use MPSGraph convolution and SDPA.
Keep linears in the reusable graph for the first correctness pass.

Warm page cache, 7.75 GB transformer: mmap first use 0.48 s and 54 MB
footprint, parallel pread 0.33 s and 7.81 GB. Both repeated in 63 ms.
Choose mmap for transformer (16-byte alignment) and text (256 and 8).
Align the active VAE tensors separately (2-byte minimum). See
[ADR 0038](../adr/0038-native-swift-engine.md).

### SW1 developer handoff

From the repository root, set `RESUT_SNAPSHOT` to the pinned snapshot and
`REFERENCE` to the directory containing the approved G3a manifest. The
developer tool reads the repository role table, fixtures and frozen bars.
No download or conversion occurs. Keep both resource bundles beside the binary.

```sh
sh swift/build.sh test
dev=build/swift/product/release/resut-dev
"$dev" verify --snapshot "$RESUT_SNAPSHOT" --reference "$REFERENCE" --case pear --stage exact
RESUT_GPU_TESTS=1 sh swift/build.sh test
# Generate all 24 teacher pairs below before full verification.
for case_name in pear boat pitcher; do
  lockf -k "$RESUT_GPU_LOCK" "$dev" verify --snapshot "$RESUT_SNAPSHOT" \
    --reference "$REFERENCE" --case "$case_name"
done
lockf -k "$RESUT_GPU_LOCK" "$dev" generate --request tests/fixtures/g5c/pear.json \
  --snapshot "$RESUT_SNAPSHOT" --out build/swift/pear.png --jobs 1
"$dev" compare build/swift/pear.png "$RUST_PNG"
```

The build helper already takes the shared lock. Export `RESUT_SNAPSHOT` for
cached tokenizer, header and mapped-offset tests. The GPU tests also check
synthetic 8/16/256-byte offsets and Euler rounding. `--stage` accepts
`exact`, `teacher`, `trajectory`, a fixture stage, or a qualified name such
as `teacher.denoiser_00`. Pear and boat exact runs use Git noise. Pitcher also
requires its external G3a noise and promoted witness. Generate the
[teacher evidence](#swift-teacher-decision) before teacher or full
verification. Trajectory witnesses remain FP32. Every gate reports a JSON
line. A missed threshold fails the command after the other comparisons.

Job one includes initialization. Each job tokenizes the prompt and regenerates
the BF16 sample, reporting `initial_noise_sha256`. Noise preparation overlaps
text execution and counts toward both input and text wall times. Later jobs
reuse the tokenizer configuration, validated buffers, phases and graphs.
Job one starts read-ahead for text and transformer weights before tokenizer
setup (`tokenizer_setup_ms`). Their initial preparation counts toward inputs.
The denoiser includes Euler. Stage GPU time measures the union of underlying
command-buffer intervals, bounded by stage wall time. Earlier sums counted
overlapping intervals twice. Neither measure directly describes GPU utilization.
The CPU breakdown replaces `denoiser_encode_ms` with `denoiser_weights_ms`
(including early preparation), `denoiser_graph_prepare_ms`,
`denoiser_command_buffer_ms`, `denoiser_feeds_ms`,
`denoiser_mpsgraph_encode_ms` and `denoiser_other_encode_ms`.
`denoiser_gap_ms` sums positive GPU gaps between successive evaluations.
File-backed bytes count all retained mapped shards. Metal allocated bytes
and resident size are end-of-job samples,
with a separate sampled Metal maximum and process lifetime footprint peak.
Jobs replace the same output atomically. Pixel hashes cover uncompressed
8-bit RGB. Identical images report null PSNR (positive infinity).

CPU checks passed for all three exact fixture inputs available in Git,
including pear and boat noise, the four cached shard headers, Unicode
tokenization, service noise digests, graph shapes, metric calculations and
PNG round-trip. The coordinator confirmed offset binding, exact stages, a
plausible pear image and bit-identical repeats on M5 Pro. MPSNDArray required
packed rows for the FP32 rotary factors. The regression test also exercises
three-channel BF16 output.

#### SW1 arithmetic decision · 2026-12-30 (before review fixes)

The decision owner selected **core** (round 4 `small32+residual32+mod32`)
for witness distance and cost. It is the only generation and verification
path. The table uses the coordinator's M5 Pro results against all nine
frozen trajectory stages per case, including schema 8 pitcher. Ratios
below one are better than the bar. The geometric mean uses cosine distance
ratios. The worst ratio covers all 45 comparisons.

| Case | Baseline misses | Baseline worst | Core misses | Core worst | Cosine geomean, baseline → core | Core teacher misses |
|---|---:|---:|---:|---:|---:|---:|
| Pear | 2 | 1.19 | 0 | 0.964 | 0.53 → 0.241 | 4 |
| Boat | 23 | 1.60 | 0 | 0.794 | 1.24 → 0.479 | 6 |
| Pitcher | 0 | 0.92 | 0 | 0.796 | 0.35 → 0.232 | 12 |

Qwen and transformer residual streams, gated additions and modulation
vectors stay FP32. Layer normalization and scale/shift stay FP32 until the
projection input. Large projections and attention use BF16. The time MLP,
image and context embedders, modulation heads and output projection use
FP32 products. Only the modulation heads retain the FP32 result. Time MLP
outputs, image/context projections, text taps at handoff, velocity and
Euler state round to BF16. Phase construction, tap order, group sizes,
epsilons and final scale-before-shift order follow the Klein and Qwen/VAE
specs. Pitcher noise is checked against its digest and the promoted
witness since its bytes are external.

Small BF16 products were effectively correctly rounded (0–5 differences
per sampled shape against rounded FP64). The benefit of the combined
choice is retaining results through later arithmetic, especially modulation.
There is no evidence for a better accumulator. Large products differed
at 0–9 of 8192 samples. BF16 graph attention differed at about 13% of
samples, but the sampled-exact MPP alternative took 2.7–3.5× as long.
Wider Q/K lost margin on boat. Full FP32 cost about 4.6× on its denoiser.

Warm four-step 512² denoiser GPU time rose from 1806 to 1858 ms (+2.9%),
with 2188 ms total wall time. Earlier session reuse gave bit-stable warm
512² and 1024² totals of 2154 and 7458 ms and a QHD first job of 37211 ms.
Peak footprints were 1.15, 3.6 and 10.65 GiB. Explicit residency requests
only moved the initial wait. Those earlier timings precede core.

#### Swift teacher decision

On 2026-12-30 the decision owner approved this rule **after seeing the
isolated results**. The old limits measured 1.25× Rust’s distance from the
BF16 capture, rounded upward. They rewarded matching MLX rounding even
when Swift was closer to FP32. The study below informed the choice, so it
is retrospective evidence. SW1 remains open pending verification.

For each of three cases and eight teacher stages, compare Swift and Rust
to **each** independently computed FP32 output on exactly the recorded
inputs. Swift must be no farther than Rust in mean absolute error, RMSE
and cosine distance, separately, with equality allowed. Maximum absolute
error and both channel errors are diagnostic. No averaging across stages
or witnesses. The old BF16 values, limits and ratios stay visible in
`verify` (zero over zero reports zero, positive over zero reports null).
Rust’s limits, exact checks, trajectory bars and `tolerances.toml` are unchanged.

The draft runs the Engine Qwen, predictor and VAE on the recorded teacher
inputs, then repeats with `Weights::widen_bf16`. A build-only copy of
the predictor widens its three dtype checks and Fourier feature conversion.
Swift Testing runs core and a separate FP32 graph evaluation. Both FP32
runs promote the recorded floating inputs and checkpoint coefficients
exactly. Positions and masks are unchanged. Neither takes inputs from
the FP32 trajectory. The VAE starts at its recorded unpacked latent.
Each comparison uses the fixture shape and channel axis and frozen norm
floor. Scheduler comparisons use Rust Euler and Swift Metal Euler, with
independent FP32 calculations in MLX and Swift on promoted samples and
velocities using the recorded FP32 sigma difference.

Run from the root with the approved G3a manifest directory in `REFERENCE`.
One command builds the producers, resumes valid pairs, prints the table and
runs all three full verifications. It takes the GPU lock separately for each
new pair and verification. A failure returns a nonzero exit status.

```sh
export RESUT_REFERENCE="$REFERENCE" RESUT_SNAPSHOT
sh drafts/swift/teacher/all.sh
```

The build writes `build/teacher/manifest.json` with SHA-256 digests of the
Swift test executable, Rust control and their Metal resources. Each receipt
and report carries the manifest digest. Verification and aggregation check
the current binaries and require the same build throughout. The test binary
also produces the table’s BF16 output. Verification computes its own live
BF16 output, so no stored candidate is trusted. The Rust helper hashes and
loads only private APFS clones held through evaluation. It requires the
capture, weights and `build/` to support cloning on the same volume.

The helper and aggregate table exit nonzero on failure. `verify` reads
Rust, MLX32 and Swift32 tensors under `build/teacher/CASE/STAGE/` and
recomputes distances with the current Swift output. It requires finite,
complete tensors and matching receipts for the run, case, stage, precision,
asset catalog, fixture, capture and tensor bytes. Missing evidence fails.
Keep tensors outside Git. Each `metrics.json` contains all six distances
for the recorded BF16 output, Rust and Swift against each FP32 evaluation,
Swift32 against MLX32, and the original teacher comparisons and limits.
The table reports closest candidates per metric and FP32 agreement.
The independent review rejected `5d5cd39`. The 15 isolated measurements
for that candidate have now been checked against both witnesses. Each gives
the same counts across the five metrics per stage.

| Comparison | Result |
|---|---:|
| Swift closer than Rust | 74/75 |
| Swift at least as close as the recorded BF16 reference | 68/75 |
| Largest cosine distance between Swift32 and MLX32 | 4.4454 × 10⁻¹¹ |

The exception against Rust is pitcher `denoiser_02` maximum absolute
error (Swift 0.979, Rust 0.824). This is **pre-correction** evidence.
These five-metric counts cannot establish the new mean absolute check.

Preliminary core wall times before the fixes were 2188 ms warm at 512²,
7805–8018 ms warm at 1024² (4.05 GiB) and 37558 ms on the first QHD job
(11.41 GiB). Those repeats reused noise and tokens. Remeasure for SW2.

#### Review corrections awaiting GPU verification

- Qwen residual RMS now multiplies by the gain in FP32 before rounding
  for projection. Q/K inputs still use BF16. Rerun the isolated evidence
  and all three full checks. Each draft dump now carries a per-run ID,
  case, stage, precision, asset manifest digest, capture and output digests.
- Every consumed asset is isolated before use. Map unlinked copy-on-write
  clones and fall back to checked reads into owned memory when cloning is
  unavailable. The fallback can temporarily hold both owned and Metal bytes.
  Only active weights get views. The tokenizer and four shards use the
  model-store SHA-256 pins. `--receipts DIR` selects a private directory
  (default `build/swift-receipts`). A changed descriptor identity or missing
  receipt requires rehashing the isolated bytes. The reference reader
  hashes and reads the same isolated instance.
- Verification requires the selected subset of 10 exact, 8 teacher and
  9 trajectory stages, with observed shape and dtype checks before metrics.
- Resident weights and device belong to one serial model. A pipeline holds
  one geometry's phases and graphs. Submit one prediction and its optional
  Euler update at a time, checking cancellation between submissions. At most
  one successor queues behind a running evaluation. Drain all Metal roots
  on failure and check graph completion errors.
- Project the narrowing decoder shortcut first and activate the wide input
  in place after both statistic reductions. This halves explicit scratch
  and saves 0.879 GiB of allocations at QHD. Measured peak is pending.
  Defer eliminating expanded upsampling and vectorizing group reductions
  until GPU profiles and fresh accuracy checks are available.

The release CPU run passed 17 tests, with eight GPU or evidence tests
skipped. Pear and boat passed all ten exact checks each. Pitcher correctly
failed without its external manifest. The cached-input test took 5.59 s
including first authentication and 0.29 s on a later receipt hit.
The Metal kernels compiled offline and the revised Rust draft built offline.

Run `RESUT_GPU_TESTS=1 sh swift/build.sh test` with the snapshot exported.
Then `sh swift/geometry.sh` runs two-step 304×432 (four-row attention tail),
256×2560 and 2560×256 jobs under separate locks. A single dimension pair
such as `sh swift/geometry.sh 304x432` selects one. Check the PNGs and
compare warm timings, noise hashes and inter-step gaps. SW1 remains open.

### SW0 handoff · 2026-12-30


#### S1

Xcode 27.3 (27C47), Swift 6.4.4, macOS SDK 27.3, Apple Metal 32023.928.
Target macOS 26, MSL 4.0 for Metal tensors and MPP. This is a compilation
floor, not a hardware support result. The package explicitly copies the MSL
resource. Plain SwiftPM builds the executable and bundle. It does not turn
that copy into a metallib. Keep the bundle beside the executable.

- Offline route: `sh drafts/swift/metal.sh` compiles and links the same source
  with SDK headers, including BF16 MPP matmul and convolution. Use
  `--library=build/swift/spike.metallib`. Source builders need the matching
  Metal Toolchain component (Xcode Settings → Components). If discovery
  misses an installed compiler, set `RESUT_METAL_COMPILER` to that executable.
  Here SDK-qualified discovery worked even when the unqualified launcher failed.
  A SwiftPM build-tool plugin could automate the command.
- Runtime route: omit `--library`. Metal's OS compiler receives MSL via
  `MTLDevice.makeLibrary(source:options:)`. Use `--archive=build/swift/pipelines.bin`
  to create or reload an MTLBinaryArchive for pipeline compilation. It does
  not remove source compilation. This route needs no standalone compiler at
  Swift build time. Whether the OS compiler resolves the MPP include without
  the component is **unverified**. Test that before selecting this route.
  The archive is local generated output. Startup and pipeline creation are
  excluded from arithmetic timings.

#### S2

One process per shape. Each Swift run checks both backends on the same buffers.
The control uses model-mlx Weights.linear, ops::attention and the VAE's MLX
conv2d call with the weight layout transformed before timing. No bias in the
convolution probe. Inputs are exact BF16 multiples of 1/256. No cache reads.
Selftest includes edge tiles, a partial last attention chunk, grouped causal
heads, padding, and both loaders on a synthetic file with a known byte sum.

For each small output compare every element with FP32 Accelerate dot products.
For full shapes compare all Swift elements for finiteness and pairwise error,
plus 17 evenly spaced FP32 witnesses including both ends on each backend.
MLX uses scalar FP32 witnesses and checks finiteness. Diagnostic rejection
limits are relative L2 above 0.025 for the pair or maximum absolute error
above 0.001 + 0.025 times peak reference magnitude. These synthetic checks
cannot certify model quality. Only after a checked warm-up, report medians
of ten fresh submissions with one completion barrier each. Selftest rows
are single checks. GPU time spans the first and last underlying command
buffers. MLX eval exposes no such timestamps through the Engine ops, so
`gpu_ms` is null there. Compare synchronized wall medians across all three.
Swift process peaks include both output buffers and graph resources. They
are not isolated backend peaks.

MPP uses whole threadgroups of `--sg=4` SIMD groups at pipeline execution
width, static interior slices for QK and linear, checked edge slices,
`--tm=64 --tn=64` output tiles, `--cw=8 --ch=8` spatial tiles and
`--relax=0`. Change one option per runtime sweep. For example:

```sh
lockf -k "$RESUT_GPU_LOCK" build/swift/release/spike up 1536 --tm=32 --tn=64 --sg=2
```

The default uses cooperative execution directly into device tensors. No
extra threadgroup staging or explicit cooperative accumulator is needed for
a standalone overwrite. Consider a cooperative destination for fused epilogues.
Relaxed precision is experimental and must pass the same checks.

Attention streams query chunks across heads, reusing one BF16 score slab for
QK, SIMD FP32 stable softmax in place and PV. Scratch is
`2 × heads × min(N, --chunk) × N` bytes. At 256 rows and 14912 tokens this
is 183238656 bytes, plus Q/K/V and outputs. MPSGraph uses native SDPA with
an additive causal mask and grouped KV broadcast for text. Internal graph
and MLX workspace is opaque. Check measured peaks before extrapolating.

#### S3

**Documented.** Local Apple documentation release 2236 (Xcode 27.2),
`/documentation/CoreML/MLModel`, `/documentation/CoreAI` and
`/documentation/CoreAI/InferenceFunction`, checked against SDK 27.3.
Core ML loads compiled models. MLMultiArray.h offers external data pointers
but its element types omit BF16. MLModelConfiguration.h selects allowed
compute units. Core AI (macOS 27) describes conversion to .aimodel and
an InferenceFunction owning weights and intermediates. Its re-exported
runtime interface has NDArray.ScalarType.bfloat16 and Metal buffer views
with byte offsets for inference values. Neural Engine is a delegate option.

**Inference.** Dynamic weight inputs via buffer views are a possible
experiment with an independently prepared graph. None of these contracts
guarantees file-backed BF16 coefficients throughout execution, no staging
or repacking, or Neural Engine placement and accumulation at the required
precision. A buffer aliasing demo cannot decide model-level residency or
accuracy. No suitable prepared block is part of this source-only spike.
Exclude both from SW1 unless a block demonstrates all three properties.
This is not a hardware impossibility claim.

#### S4 and execution

Use separate processes for the two routes. Supply the pinned component
file as an optional argument to the runner, or use its default Hugging Face
cache lookup. The argument is trusted, with no snapshot hash verification.
The descriptor is read-only. mmap rounds up to pages and releases with the
Metal buffer. Four pread workers fill disjoint shared ranges. Only real file
bytes enter the GPU sum. Compare all four checksums. First wall time includes
mapping or allocation/read plus dispatch and wait. Repeat excludes setup.
The CPU sum of partial results is outside timing. First use is process-local,
not necessarily cold storage. Repeat in reverse order to assess cache bias.

From the repository root with the shared lock configured:

```sh
sh drafts/swift/build.sh
sh drafts/swift/build.sh test
sh drafts/swift/metal.sh
sh drafts/swift/control/build.sh
sh drafts/swift/run.sh
```

The control requires already prepared offline native inputs and seeds its
ignored lockfile from the Rust workspace. The runner takes the lock separately
for every process and stops on failure. See [run.sh](https://github.com/brampf/resut-engine/blob/swift-migration-evidence/drafts/swift/run.sh)
for the exact order. Run only on the reference Mac.

Initial SW0 CPU tier: release SwiftPM build and all four Swift Testing tests passed,
including uneven parallel reads and failure propagation, nonuniform causal
scores, grouped heads, convolution taps and shape selection. The bundled
source matched the compiled input and the offline metallib linked. Selftest
failed cleanly before dispatch without a device. Native SwiftPM with debug
info disabled avoided a sandboxed dSYM failure. The sandbox denied the nice
priority change. The four-job limit remained active. Offline Cargo resolution,
formatting and Objective-C syntax passed. The pinned native CMake installation
was initially absent. The coordinator subsequently ran the control. For Swift
rows alone, run `SWIFT_ONLY=1 sh drafts/swift/run.sh`.

### Review corrections verified on the GPU (2026-12-30)

Reference Mac, GPU tier, on the review corrections applied to `5d5cd39`:

- 25 tests passed, including the GPU tier. The three unusual sizes completed.
- Every trajectory bar holds. Worst measured/bar ratio: pear 0.964, pitcher 0.796, boat 0.794.
- Teacher bars still fail: `text_encoder` and `denoiser_03` in all three cases, plus
  `denoiser_02` in pitcher. These are now diagnostic for Swift. Against the FP32
  witness, Swift remains closer than Rust in 74 of 75 metrics.
- Warm wall time, tokens and noise included: 512² 2.32–2.39 s (three jobs), 1024² 8.14 s
  (one job), 2560×1440 38.44 s (one job). Warm peaks were 2.27, 3.91 and 11.44 GiB respectively.
  The first 2560×1440 job peaked at 10.53 GiB. Preliminary, pending SW2.
- A 1024² process recorded about 970,000 page faults with private clones versus
  96,000 with earlier direct mapping. The first 512² denoiser took 3899 ms with
  receipts and 2238 ms after hashing in-process. This suggests a cost for
  faulting in clone pages. Neither observation establishes physical disk reads
  or how much cached data the original and clone share.
- Unexplained: in one series the first 1024² and 2560×1440 jobs took about 10 s
  of additional wall time (20.6 s and 51.4 s in total). Repeats took 11.2–11.7 s and 43.7 s. A size
  never used before took 11.6 s, then 11.8 s in a new process, so per-size compilation
  does not explain it. SW2 must watch for it.

#### Second review corrections on 706675f (CPU tier)

Fresh anonymous clones, elapsed milliseconds through a serial one-byte scan
per page. Two hinted runs bracketed one demand run. Checksums matched.

| Component | Demand | Four parallel MADV_WILLNEED readers including scan |
|---|---:|---:|
| Text, both shards | 4809 | 752–755 |
| Transformer | 6381 | 778–788 |
| VAE | 143 | 17.7–17.9 |

Four readers hint interleaved 16 MiB ranges within one file at a time.
An initial transformer trial including the scan took 0.72 s with these hints,
1.57 s with F_RDADVISE and 3.75 s touching pages in parallel. No private
weight copy is needed. Measured footprint growth with live mappings differed
from demand by at most 0.18 MiB per component. GPU peak remains unmeasured.
Tokenizer loading and table construction took 197–200 ms, pear tokenization
under 0.1 ms and 512² noise with digest about 5 ms. Setup now overlaps the
hints. Target for the first verified 512² job is 4–4.5 s, against 6.2 s
before read-ahead and 5.2 s for Rust. CPU scans cannot predict GPU timings
directly. The extra 10 s remains unexplained pending the new breakdown.

Read-ahead verified on the GPU: a fresh process with verified files needs 4.18 s for its
first 512² image (previously 6.21 s), against 5.23–5.27 s for Rust. Warm jobs take 2.17 s
against 2.64–2.73 s. The image is unchanged. Preliminary, one Swift cold run.

### FLUX.2 Klein accuracy passes (2026-12-30)

Reference Mac, GPU tier. `drafts/swift/teacher/all.sh` regenerated all 24 case/stage
pairs with the current builds, and `verify` passed for pear, boat and pitcher: 10 exact,
8 teacher and 9 trajectory stages each. The teacher stages use the FP32 rule approved by
the decision owner. Swift is closer to both witnesses than Rust in every gated metric,
except that the schedulers are identical in both engines. The only metric where Rust is closer is
the ungated `max_absolute` of pitcher `denoiser_02`. All 32 tests pass.

### SW2 gate · PASS for FLUX.2 Klein (2026-12-30)

Swift `f394f9f` against Rust `4e4aa29` on the reference Mac, other sessions paused. Per
size, the order was Rust, Swift, Rust, Swift, Rust, each block a fresh process, one GPU lock per size.
Median (range) wall seconds. Rust is timed through its CLI, Swift inside its process.

| Size | Rust warm | Swift warm | Change | Warm jobs | Rust first | Swift first | Rust peak | Swift peak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 512² | 2.74 (2.66–2.84) | 2.23 (2.15–2.37) | −19% | 6 / 6 | 5.30 | 4.24 | 9.36 GiB | 2.28 GiB |
| 1024² | 10.23 (10.09–10.31) | 8.80 (8.57–8.88) | −14% | 3 / 4 | 12.74 | 10.18 | 12.60 GiB | 3.92 GiB |
| 2560×1440 | 43.63 (43.31–45.93) | 36.94 (36.43–37.88) | −15% | 3 / 4 | 45.15 | 38.65 | 23.55 GiB | 11.46 GiB |

"First" is the first job of a fresh process with verified files: two Rust runs, one Swift
run. The first job including file verification took 10.62 s and 9.38 s at 512². Process or
daemon start is excluded for both. Peak is the lifetime physical footprint.

The footprint overstates Swift's advantage, because it leaves out file-backed weights.
Swift maps 15.80 GB of files. Rust keeps 14.08 GB of weights resident. Including
weights, the highest Metal allocation sampled by Swift against MLX's own peak is 18.75 / 15.91 GB at
512², 21.49 / 18.86 GB at 1024² and 28.63 / 30.86 GB at 2560×1440. The counters differ
in definition. Mapped weights are clean pages that the system can evict without swap.

Accuracy passed as recorded above. The coordinating session looked at all three pairs:
same composition and detail, prompt followed equally, no new defect (PSNR 37.6, 40.6
and 39.1 dB). The earlier 10 s anomaly did not recur. The full GPU suite ran separately
from the CPU tier with no failure.

### SW4 gate · PASS for Z-Image-Turbo (2026-12-30)

Swift `4976100` against Rust `4e4aa29`, which already skips the terminal step (8
evaluations in both). Same method as SW2, other sessions paused. Median (range) wall seconds.

| Size | Rust warm | Swift warm | Change | Warm jobs | Rust first | Swift first | Rust peak | Swift peak | MLX peak / Swift Metal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512² | 6.25 (6.08–6.62) | 5.32 (5.29–5.59) | −15% | 6 / 6 | 10.04 | 8.33 | 21.32 GiB | 13.49 GiB | 22.1 / 21.3 GB |
| 1024² | 27.40 (26.18–27.77) | 25.05 (24.17–25.25) | −9% | 3 / 4 | 30.13 | 27.70 | 24.66 GiB | 15.68 GiB | 25.0 / 23.8 GB |
| 2560×1440 | 118.25 (117.78–118.55) | 110.63 (110.38–110.70) | −6% | 3 / 4 | 120.22 | 113.84 | 35.58 GiB | 23.25 GiB | 37.0 / 31.9 GB |

"First" is a fresh process with verified files: two Rust runs, one Swift run.
Accuracy: 93 of 93 checks pass, including the FP32 rule for single stages and full runs.
Images: 1024² and 2560×1440 match in composition and detail (PSNR 43.8 and 38.7 dB),
including the lower right corner mark that Rust shows too. At 512² the subject matches,
but blurred background objects differ (22.3 dB); both images are clean.

### SW5 gate · Qwen-Image-2.1-Turbo, final comparison (2026-12-31)

Swift `9e3cf9e` against Rust `4e4aa29` (later Rust changes to this model are test-only).
Same method as SW4, other sessions paused. Median (range) wall seconds.

| Size | Rust warm | Swift warm | Change | Warm jobs | Rust first | Swift first | Rust peak | Swift peak | MLX peak / Swift Metal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512² | 9.56 (9.23–9.62) | 6.90 (6.71–9.80) | −28% | 9 / 8 | 10.24 | 14.16 | 14.64 GiB | 5.38 GiB | 15.1 / 36.8 GB |
| 1024² | 37.71 (35.63–39.04) | 32.52 (31.82–37.27) | −14% | 3 / 4 | 36.18 | 36.92 | 14.50 GiB | 5.07 GiB | 15.1 / 36.6 GB |
| 2560×1440 | 152.07 (150.02–152.41) | 139.31 (137.81–140.00) | −8% | 3 / 4 | 148.61 | 145.70 | 15.80 GiB | 14.62 GiB | 16.5 / 47.7 GB |

"First" is a fresh process with verified files: two Rust runs, one Swift run. Swift is
slower there at 512² and 1024². Swift's Metal figure includes 31.8 GB of mapped files that
the system may evict. The first comparison (`5efb51c`) lost at 2560×1440 with 181.3 s and
28.1 GiB; retained graph memory caused swapping.
Images are clean. PSNR 42.9, 27.4 and 36.1 dB; at 1024² the stem has a different shape.
Accuracy passed in all five cases at `8c7db77`, the isolated decoder of pear and boat under
the allowance of 2026-12-31. It must be repeated on the final build.

### SW5 · Qwen cold start after 9e3cf9e

With receipts, first-job 512² text took 2.5 s with 15.8 GB of reads.
Denoising took 10.4 s (5.1 s GPU) with 14.1 GB of reads. Both engines
isolate the Hub shards as anonymous APFS clones on this volume. Rust
(`model-store/hub.rs`, `model-mapped/direct.rs`, `qwen-image/lib.rs`)
reads active tensor ranges in chunks of up to 8 MiB into owned arrays,
one component at a time in text, transformer, decoder order. Swift maps
the text and transformer clones and hints only active page ranges. The
2.4 GB of unused text weights are already excluded from those hints.

CPU probe `qwenMappedReuse`, last whole-chunk 2 GiB of each first Turbo
shard, milliseconds. Each direct read reused one 8 MiB buffer. No cache purge.

| Component | Original F_NOCACHE | Original prime | Original cached | Fresh clone pread | Another fresh clone hints | Page walk after hints | Repeat walk |
|---|---:|---:|---:|---:|---:|---:|---:|
| Text | 196 | 156 | 62 | 157 | 188 | 1.55 | 0.80 |
| Transformer | 189 | 151 | 61 | 153 | 198 | 1.55 | 0.74 |

Process disk deltas were about 2 GiB each for uncached, prime, clone and
hints, zero for cached and both walks. F_NOCACHE alone did not guarantee
cold reads on a previously touched range. The fresh clones did not inherit
the original's cached pages. Rust's Hub path therefore has no demonstrated
original-cache advantage. Direct reads avoid GPU first-touch on a mapping.
In a separate CPU trial over both transformer shards rounded down to
16 MiB boundaries, four concurrent MADV_WILLNEED lanes plus a page
walk took 1.66 s versus 2.81 s for four pread lanes plus a mapped walk.
Rust does not need the latter walk. Neither probe times Metal.

MPS can submit inside encoding, delaying the old post-encode callback.
Qwen now finishes foreground text hints after graph preparation, starts
transformer hints before text encoding when both fit, and prepares both
denoiser graphs before joining the hints for the prefix. Staged loads
still release text first. The two `*_read_ahead_wait_ms` values isolate
the remaining waits. Hints are best effort and do not pin pages. No
new copies, identity exceptions, arithmetic or tolerance changes. The
10 s first-image target, warm timings and image hashes need host checks.

### SW5 · Base checkpoint at 9e3cf9e

Smoke was clean. Pear and boat passed text, isolated denoising, decoder
and trajectory. Worst Swift/Rust distances to FP32 were 0.346 for text,
0.392 for denoising and 0.435 for trajectory. Isolated decoder mean
ratios of 1.027 and 1.054 passed under the December 31 allowance.
Repairs, pitcher, native and the Rust timing comparison remain open.
Both models need fresh build-bound evidence on the frozen binaries.

### Independent review 9 · 4a1ecfd

Z-Image-Turbo was approved. Both Qwen models were rejected because
resuming could accept incomplete evidence. Both remain open pending
full qualification and review of the revised build.

- Qwen resume hashes the script, verifier and resources, fixtures, both
  tensor captures, manifests, applicable measurements and tolerances,
  control files and report. It checks the exact set of required stage
  names and decisions. A rerun removes the old marker before replacement
  and publishes a new marker by rename only on success. Z-Image and Klein
  run verification live. Their teacher table checks receipts and coverage
  before reuse, and the final verifier re-evaluates the candidate.
- Both Qwen profiles now round RGB8 ties to even, as Rust does. Klein and
  Z-Image retain nearest with ties away from zero. Only Qwen pixel and
  PNG digests can change from this correction, including generated
  artifacts and verification images. Floating-point comparisons precede
  this conversion.
- Before SW7, dispatch selected the Qwen binding plan once. With other models retained,
  the full plan must also fit the combined ceiling (half physical memory
  by default, otherwise the explicit budget). The adapter, history and
  estimated measurements use that choice. At 1024² and 32 tokens on a
  64 GiB host alone, both bindings cost 46.55 GiB with 1.45 GiB headroom.
- Developer GPU totals use only text, denoising and decode. A missing
  timestamp leaves the total unknown. Read-ahead checks job cancellation
  between chunks and retains the mapping through the join.

**Rust 0.5.1 contract comparison.** Checked the four shared model profiles
against the registry and service implementations. Discovery covers ID,
revision, tasks, profiles, precision, schedulers, optimizations, dimensions,
area, steps, guidance, rendered-token ceiling, license, inventory state,
storage sizes and installed variants. The admissible square is calculated
from each backend's memory plan. The empty-store service comparison checks
every shared capability field, interfaces and limits apart from build identity.

At review 9, effective precision matched all five Rust rows. Qwen pixels have FP32
weights metadata, and the VAE stores BF16 for Turbo and FP32 for base.
Both report five arithmetic and three stored-weight counts under
`resut_profile` (instant, no clock). Klein and Z-Image emit none.
The common measurements cover the six admission estimates, host pressure,
swap, peak RSS, loads, cache hits, stage durations and collector counts.
Plan values, explanations and elapsed times are implementation-specific.
Swift reports Metal allocations instead of MLX active, cache, peak and
load-peak counters. Compilation, kernel and lifetime availability reasons
name the actual backend. Profiling uses Metal host and device intervals
instead of MLX host evaluation and its allocator limit. Diagnostics use
Metal tensor metadata and their own observation boundaries and grouping.
These comparisons are from source and CPU tests. Live daemon measurements
and image hashes require a host run.

### Independent review 10 · 175d3da

Both Qwen models were approved with fixes, conditional on full evidence
for that build. On a 48 GiB host the 512² to 1024² transition then charged
the previous 30.53 GiB of bindings through release, even though the next
job uses a 20.30 GiB staged plan. Resume markers cover the retained product
and FP32 verification PNGs as well as the numerical reports. Neither fix
changes image arithmetic.

### SW5 and SW6 · experimental follow-up

Base Qwen native failed the free trajectory from step 10. Five initial
FP32 evaluations passed all 13 comparisons (worst 0.963). Ten and 40
gave almost the same ratios. Each exact step cost about 116 s against
18 s normally. The conditioning comparison below supersedes these trials.

At 4,176 rows Rust accelerated, Rust exact and Swift relaxed blocks took
87.1, 221.9 and 117 ms respectively. SDPA accounted for 21.0, 46.2 and
43.8 ms, and expansion 25.0, 78.2 and 31.3 ms. See the [SW6 measurements
and comparison protocol](SW6-flux3.md) for the different input and block
boundaries. Fused attention and the 3.3 s step target remain unverified.


### SW6j · Qwen-Image-2.1 conditioning

We chose FP32 text after screening several options on the 40-step model.
Each cell is the worst Swift/Rust distance ratio to FP32 across mean
absolute error, RMSE and cosine distance for the reported stages.

| Run | Pear | Boat | Repairs | Pitcher | Native |
|---|---:|---:|---:|---:|---:|
| Through step 10, FP32 text | .211 | .354 | .483 | .315 | .241 |
| Also FP32 K/V | .153 | .473 | .714 | .220 | .444 |
| Both plus relaxed products and BF16 attention on step 0 | .157 | .291 | .806 | .212 | .839 |
| Full 40 steps, FP32 text only | .211 | .741 | .543 | .315 | .241 |

The all-FP32 screen reached at most .0013. Changing only step 0 with
rounded text passed pear (.35) and boat (.38) but failed repairs at
denoiser_10 (mean .91, RMSE 1.59, cosine 2.54). We rejected that option.
Small changes can send a sample down a different trajectory, so the ranking
among passing options is partly chance. The full runs decide. FP32 text
alone passed all 13 stages on all five cases, including native, previously
at 1.11 RMSE and 1.23 cosine. Text runs once per image. Step time was
unchanged. The subsequent Turbo experiment is recorded under SW6n.

For base relative to Turbo, with L rendered tokens and T = L − 14 retained tokens, the extra explicit
Metal storage during text is 8192T bytes of conditioning, 256L bytes of
rotary tables and 2L² bytes of mask. This totals 278,152 bytes for T = 32
and 203,845,202 bytes at T = 8191. Only the conditioning and tables
remain for denoising. Graph temporaries and allocator rounding require
measurement. The prefix cache and mapped weights keep their existing types.

### SW6l · service and evidence follow-up

In SW6l both Qwen models reported FP32 text arithmetic in effective settings and
profile measurements. The BF16 stored-weight fields and v1 schemas stay
unchanged. The generation scripts check repeat identity. Qwen resume also
checks numerical witness records and the isolated decoder allowance.
This historical Turbo configuration was superseded in SW6n.

Qwen now checks cancellation and pressure between language, prefix and
image blocks and decoder operations, including spatial chunks. At most
two submission groups are outstanding. Klein and Z-Image already follow
their Rust step boundaries. See [the FLUX 3 candidate](SW6-flux3.md)
for calibration, fallback and outstanding qualification.

### SW6n · Qwen conditioning decision, 2026-12-31

FP32 text failed Turbo's boat trajectory. Swift/Rust ratios to FP32
for RMSE and cosine distance were 0.986/0.970 at denoiser_07,
1.129/1.309 at vae_decode and 1.129/1.366 at final_image. Pear passed
with a worst ratio of 0.48. The earlier rounded Turbo path passed all
five cases. These small-image trajectories can be chaotic. The choice
is empirical and was made after seeing the results.

Keep FP32 text only for the 40-step base model. Turbo restores the
earlier FP32 residual stream and normalization reductions, BF16 projections
and attention, and BF16 rounding of the retained caption before the FP32
prefix normalization. Both use BF16 stored text weights and report FP32
accumulation. Effective text arithmetic and the corresponding profile
metric are BF16 for Turbo and FP32 for base. FP32 controls remain wide.
Current-build qualification is pending. No limits changed.

The [FLUX 3 large-image decision](SW6-flux3.md) selects split linear
products and strict fused attention above 2,088,960 pixels.

### SW6o · review 12 follow-up

The host reported a passing 148-test suite with GPU and loopback enabled,
13 passing FLUX tests including the service image, both production Qwen
conditioning checks and service comparison with Rust 0.5.1. Turbo boat
passed its trajectory again with rounded conditioning. Full qualification
remains pending.

Decoder resume validation independently checks the exact model and case
limits. Base uses the frozen TOML row. Turbo uses the digest-checked T2
witness row and the isolated multiplier from the pinned TOML. The decoder
allowance and trajectory rules are unchanged.

### SW7 · final comparison with Rust 0.5.1 (2026-12-31)

One reference Mac (M5 Pro, 64 GB), no other GPU work. Both engines ran as
installed daemons behind their own CLI. Blocks alternated, each with a
fresh daemon. Wall seconds are medians of the CLI call, pear case, BF16.
"First" is the first job of a daemon. The first block also read uncached files.

| Model | Size | Rust first | Swift first | Rust warm | Swift warm | Warm change | Jobs per engine first / warm |
|---|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 Klein | 512² | 5.33 | 3.91 | 2.75 | 2.40 | −13% | 3 / 6 |
| FLUX.2 Klein | 1024² | 13.10 | 10.16 | 10.29 | 9.02 | −12% | 3 / 6 |
| Z-Image-Turbo | 512² | 10.23 | 7.92 | 6.56 | 5.40 | −18% | 3 / 6 |
| Z-Image-Turbo | 1024² | 29.67 | 25.60 | 26.68 | 23.43 | −12% | 3 / 6 |
| Qwen-Image-2.1-Turbo | 512² | 10.48 | 12.68 | 9.62 | 7.03 | −27% | 3 / 6 |
| Qwen-Image-2.1-Turbo | 1024² | 42.11 | 38.14 | 35.98 | 30.06 | −16% | 2 / 4 |
| Qwen-Image-2.1-Turbo | 2560×1440 | 154.06 | 145.31 | – | – | – | 2 / 0 |
| FLUX 3 Image Klein | 512² | 14.85 | 14.58 | 14.19 | 12.73 | −10% | 3 / 6 |
| FLUX 3 Image Klein | 1024² | 57.88 | 53.25 | 56.16 | 51.55 | −8% | 3 / 6 |
| FLUX 3 Image Klein | 2560×1440 | 662.08 | 483.66 | – | – | – | 2 / 0 |
| Qwen-Image-2.1 | 512² | 37.14 | 33.14 | 31.62 | 27.69 | −12% | 2 / 2 |
| Qwen-Image-2.1 | 1024² | 148.79 | 143.03 | 152.45 | 137.40 | −10% | 2 / 2 |
| Qwen-Image-2.1 | 2560×1440 | 659.07 | 632.98 | – | – | – | 2 / 0 |

The Qwen rows at 512² and Turbo at 1024² use `3e7822b`, which always
stages the two Qwen components. All other rows use `c758db9`. The later
change affects only Qwen. Base Qwen at 1024² was repeated in Swift on the
final build `63db46f`: 135.1 and 135.8 s warm, same image hash. Both
2560×1440 Qwen rows predate staging and were not repeated against Rust;
Turbo took 145.7 s first and 133.8–134.2 s warm on `3e7822b`. Above 1920×1088, FLUX 3 uses split products in
Swift and exact products in Rust, so that row compares different arithmetic.
Each engine repeated one image hash per case.

Swift loses only on the first Turbo job at 512². A likely cause is that it
maps private clones, and macOS does not share cached pages between a file
and its clone. Reading one uncached 10 GB shard took 0.71 s, again
0.37 s, and its new clone 0.71 s. The stage times fit, but the cause was not
isolated further.

**System memory.** Process footprint omits wired file pages and is not
comparable between the engines. These figures sum anonymous, wired and
compressed pages of the whole system, sampled every 0.15 s, as the
increase over the idle daemon. Decimal GB.

| Model | Size | Rust peak | Swift peak | Rust after | Swift after |
|---|---|---:|---:|---:|---:|
| FLUX.2 Klein | 1024² | 19.2 | 20.1 | 14.7 | 3.1 |
| Z-Image-Turbo | 1024² | 24.3 | 22.7 | 19.6 | 14.5 |
| Qwen-Image-2.1-Turbo | 1024² | 15.2 | 17.9 | 0.2 | 0.4 |
| FLUX 3 Image Klein | 1024² | 21.2 | 14.0 | 0.3 | 0.4 |
| Qwen-Image-2.1 | 512² | 15.3 | 19.8 | 0.6 | 1.0 |
| Qwen-Image-2.1 | 1024² | – | 19.9 | – | 1.9 |

One run per cell, so small differences are not significant. Two jobs (three for Swift Qwen). Repeated Turbo runs of the staged path
ranged from 17.9 to 20.8 GB. Turbo at 2560×1440 peaked at 22.6 GB in Swift; Rust was not
sampled there. Memory pressure stayed normal in every run. Swift needs
more than Rust at the peak for Klein (0.9 GB) and both Qwen models (3 to 6 GB
across all staged runs).

**Faults found and fixed during this comparison.**

- `78d23dd`: private file mappings made Metal copy every weight page into
  anonymous memory. The first Turbo job after Z-Image was refused under
  memory pressure. Mappings of the unlinked clones are now shared and read-only.
- `c758db9`: an unloaded model stayed allocated until the next job ended.
- `3e7822b`: both Qwen components were wired together at each job start,
  a 35 GB peak. They are now always staged.

- `63db46f`: [review 13](#review-13--2026-12-31) corrections.

**Checks on `63db46f`.** 154 tests with GPU and loopback, 13 FLUX tests, both
Qwen conditioning checks, resume tests, and CLI and service comparison with
Rust 0.5.1 passed. The CPU suite passed in all four build variants on `3e7822b`.
Studio's engine journey and its five-model shared-cache test passed with the
installed build. One daemon switching through five models reproduced all seven
images of the evidence build `0b092c7`: every model at 512², FLUX 3 also at 1024² and
2560×1440. The numerical evidence therefore stands on `0b092c7`; it was
not repeated on the final commit.

**Benchmark.** A descriptive Klein run on `3e7822b` at 512² (mug prompt, seed 42, two rounds, ten
warm samples per engine) gave 2.78 s for Rust and 2.40 s for Swift,
−13.6%, ratio interval 0.832–0.884. All 64 recorded statuses were ok. The local
suite copy allowed another, idle Engine daemon to stay open. The tracked suite refuses
one. This is therefore not a qualified run.

**Images.** Reviewed pairs show no damage. Composition can differ: background objects
(Z-Image 512², Klein mug at 512²) and the stem (Turbo 1024²). FLUX 3 pairs look identical.

### Review 13 · 2026-12-31

Independent static review of `0b092c7..ee1746a`. No fault in the mappings,
stage bindings or FLUX 3. Fixed in `63db46f`, each with a regression test:

- A fatal worker error could still admit a job that would never run,
  introduced by `c758db9`. Admission now closes before teardown.
- An adapter that became stale during another unload escaped accounting.
- A fallback to buffered weights kept the smaller mapped charge.
- An idle Qwen model kept its full stage reservation. It now holds only its VAE.
- Binding lifetimes and in-flight cancellation had no real witness. Both
  now have GPU tests.
