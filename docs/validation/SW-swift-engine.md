# SW · Native Swift Engine (target 0.7.0)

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
5. **Quality first.** The frozen tolerance files apply unchanged. A faster result
   that misses a bar or visibly damages an image fails.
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
| `ResutEngine` | Library product: contracts, model store, jobs, daemon service |
| `resut`, `resutd` | Thin executables |

`resut-mcp` and the build variants follow in SW3. Merge targets if a boundary does
not earn its place.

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
geometry), teacher-forced stages and trajectories within the frozen bars for pear
and boat, then full images.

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
| Accuracy | Every frozen bar and every exact stage |
| Image | Independent look at each pair: no new defect, prompt followed equally |

Footprint alone can flatter file-backed weights, so also report resident size,
Metal allocated size and file-backed bytes. Both engines are measured alike.

All five pass: continue with SW3. Any failure: profile, fix, repeat. If a limit
looks fundamental, stop and give the decision owner the numbers.

## After the gate

| Step | Delivers | Done when |
|---|---|---|
| **SW3 service** | Contracts, cache-backed model store and downloads, daemon, CLI, admission, cancellation, history, telemetry, MCP, for Klein | Existing schema fixtures and the ported daemon and CLI behaviour tests pass. Studio's real-Engine tests pass against it |
| **SW4** | Z-Image-Turbo | SW2 method against Rust |
| **SW5** | Qwen-Image-2.1-Turbo, then the 40-step base on the same code | SW2 method, Turbo first |
| **SW6** | FLUX 3 Image Klein with the area-limited acceleration policy | SW2 method, exact path above the limit |
| **SW7** | Studio accepts 0.7.x, Benchmark compares both, Rust code removed on the branch, docs updated | Full suites, five-model switch, long run, then the decision owner decides on merge and tag |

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
for case_name in pear boat; do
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
as `teacher.denoiser_00`. Exact runs need no external artifacts. Teacher
targets are BF16 and trajectory witnesses FP32. Every gate reports a JSON
line. A missed threshold fails the command after the other comparisons.

Job one includes initialization. Later jobs reuse token IDs, noise, phases,
validated weight buffers and compiled graphs. Job one prepares transformer
weights, phases and noise during text execution and VAE weights during
denoising. Those intervals count toward the enclosing stage wall time.
The denoiser includes Euler. GPU duration spans first to last command buffer
timestamps for each submission. File-backed bytes count all retained mapped
shards. Metal allocated bytes and resident size are end-of-job samples,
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

#### SW1 first GPU pass · accuracy still blocking

Both cases missed teacher text and denoiser step 03. Pear missed trajectory
prediction and Euler step 00. Boat missed both at 00, 02 and 03, then VAE
and final image. No tolerance changed. Qwen now computes reciprocal positive
powers. Both complete BF16 phase hashes match the R1 index on CPU. Negative
exponents missed both. The effect on model accuracy remains unmeasured.

```sh
lockf -k "$RESUT_GPU_LOCK" "$dev" probe --snapshot "$RESUT_SNAPSHOT" \
  --reference "$REFERENCE" --case pear --stage text_encoder --blocks "$R1_BF16"
```

Probe either teacher stage (`text_encoder` or `denoiser_03`) for pear or boat.
The optional pear-only directory is the root containing
`flux2-klein-4b/{text_encoder,transformer}.safetensors`. It adds cumulative
text errors at layers 0, 8, 17 and 26 or an isolated replay of the captured
rotary factors. The step 00 capture has the same positions as step 03.
No step 00 hidden states enter the teacher call. Layer errors have no bars.

Each row compares one variant against the BF16 teacher using all five frozen
bars. Baseline includes the phase fix. `oldQwen` restores the previous
formula. Other rows vary SDPA precision, linear precision, RMS/modulation
and residual arithmetic, explicit BF16 rounding of elementwise operations,
explicit FP32 attention, Qwen rotation, FP64 phase construction and MPP
linear projections. `all32` widens the pinned BF16 inputs and
weights and retains FP32 block states and outputs. The probe reports misses
without gating. Use verify for acceptance. Wall times include compilation
and the first variant also loads weights.

Coordinator timings before session caching and decoder reuse, four steps,
wall milliseconds and peak process footprint in GiB:

| Size | Job | Swift | Rust | Swift peak | Rust peak |
| --- | --- | ---: | ---: | ---: | ---: |
| 512² | warm | 2940 | 2690–2830 | 1.14 | 9.34 |
| 1024² | warm | 8119 | 10380–10660 | 3.52 | 12.6 |
| 2560×1440 | first | 37148 | 54124 | 10.55 | 23.5 |

The revised decoder aliases three buffers across resolutions (1280 bytes
per output pixel in total, excluding graph temporaries, RGB and weights).
#### SW1 session reuse and precision diagnostics

The coordinator measured bit-stable generation after caching and overlap.
Warm 512² and 1024² took 2154 and 7458 ms. First-job QHD took 37211 ms.
Peak footprints were 1.15, 3.6 and 10.65 GiB. Explicit residency requests
only shifted the initial wait, so they were removed. The level-zero compiler
and finite-mask probes were also removed after yielding identical outputs.

Teacher results alone do not pick the production path. On boat, FP32 Qwen
rotation still exceeded the text cosine bar by 12%. FP32 linears passed
boat denoiser step 03 but exceeded pear cosine by 6%. The R1 text reader
now decodes only the text index, avoiding tuple-valued transformer outputs.

```sh
lockf -k "$RESUT_GPU_LOCK" "$dev" precision --size 1536
lockf -k "$RESUT_GPU_LOCK" "$dev" sweep --snapshot "$RESUT_SNAPSHOT" \
  --reference "$REFERENCE" --case boat \
  --variants 'text:rope32+linear32/denoiser:linear32,rope32+mpp,baseline'
```

A comma starts another variant, except that a following `denoiser:` can
complete a `text:` selection in place of the slash. Missing stages use the
baseline. Unqualified flags apply to both where meaningful. Sweep uses BF16 text and velocity handoffs. The decoder takes BF16
features after latent unpacking. Each row gives all five ratios per stage. `worst_ratio`,
`misses` (metric count) and `pass` cover only the FP32-witness trajectory.
Teacher ratios and misses are separate. Exact scheduler bars report zero
on equality and "infinity" on a miss. Verify retains both sets of gates.
Teacher predictions are reused per denoiser configuration and excluded
from trajectory GPU times. The probe keeps unrounded `all32` outputs.

`precision` runs all four sequence lengths or just `--size` 512, 1536,
4608 or 14912. Inputs vary signs, exponents and all seven BF16 fraction
bits. Each path times the full workload (median of three GPU durations
after warmup). Shapes are M,N,K for linears and B,H,N,D for SDPA. CPU
FP64 checks cover up to 8192 output positions per linear and a complete query
row per head for SDPA, each with full reductions. Report errors against
FP64, mismatches against directly rounded BF16 and differences from the
FP32 graph. Text uses a causal mask. The largest FP32 SDPA runs one head
per graph call to bound possible score storage. Its timing includes those
24 calls. These comparisons cannot establish an internal accumulation order.

`mpp` selects 64×64 two-SIMD-group cooperative FP32 destinations with
one BF16 store for all Qwen linears and both large joint projections.
Dual, input and final projections remain in graph and can independently
use FP32 via `denoiser:mpp+linear32`. Splits reuse scratch and command
buffers. No SW2 claim.

#### SW1 targeted precision sweep

Round 3 on M5 Pro found 0–9 differences per 8192 sampled large-product
outputs between BF16 graph or MPP and rounded FP64. BF16 graph SDPA
differed at about 13% of positions. Online MPP attention matched all
sampled positions but cost 2.7–3.5 times as much. These data do not
establish the source of drift on real activations.

For boat / pear the baseline worst trajectory ratios were 1.60 / 1.19.
Widening all internal arithmetic gave 0.51 / 0.42, with **seven teacher
metric misses on each case** and a roughly 4.6× boat denoiser GPU cost.
Holding FP32 denoiser linears fixed and changing only text from `rope32`
to `rope32+linear32` moved boat from 29 misses to zero. This is evidence
of conditioning sensitivity. The single-row map bisect in RESULTS was
for Z-Image. It motivates a separate Klein measurement.

- `precision --small` isolates the two time projections, three modulation
  widths, context projection, image input and output projections. The latter
  two run at 256, 320, 1024, 4096 and 14400 image tokens.
- `small32` widens just those products, keeping BF16 outputs unless another
  flag requests FP32. `residual32` retains both block streams and adds
  gated updates in FP32. Large products still consume BF16.
- `mod32` produces FP32 modulation vectors and keeps normalization, scale,
  shift and gate arithmetic wide. `qk32` keeps query/key RMS gains and
  rotation wide until SDPA. Add `attention32` to widen SDPA itself.
- `solver32` keeps Euler state and latent unpacking in FP32. The teacher
  scheduler uses the same FP32 update. Any nonzero error against its frozen
  zero bar is reported as "infinity", including expected rounding departures.
- `generate --variant NAME` applies one sweep setting to a repeated request.
  Compare warm 512² stage GPU times with baseline for the 10% denoiser and
  100 ms text budgets. The default remains baseline.

Rank by `cosine_geomean_ratio` across the nine trajectory stages and inspect
`worst_ratio` over all 45 metrics. Aim for at most 0.7 on each case. Pitcher
has nine frozen Klein sections in schema 8 and runs in the Rust model test.
Its top-level ratios use these same bars. `diagnostic_1_25x_capture` reports
a second comparison using 1.25 times each captured BF16-run error against
the FP32 witness, computed in memory. The final image in the BF16 run is
stored as FP32. For pitcher, validate initial noise against the fixture hash
and FP32 witness since its bytes are external. Keep pitcher held out until
candidate selection. No bar or default arithmetic change is implied.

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
for every process and stops on failure. See [run.sh](../../drafts/swift/run.sh)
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
