# Q3 · Qwen-Image-2.1 inference

**Five cases measured, 2026-12-28.** Branch `m/q2-qwen-image`. Initial
Q3 commits `442336f` and `bb61e9c`, corrected Q1 merge `2ad2bb9`, Euler and
per-case review fixes `05ce1db`, step-zero diagnostic `47cc74f`. On
2026-12-29 the user froze the [Qwen trajectory tolerances](tolerances-qwen.toml)
exactly as proposed, with one documented exception.

[ADR 0033](../adr/0033-qwen-image-inference.md) covers the adapter,
discovery and memory policy. [Q1](Q1-qwen-image-reference.md) defines the
measurements for MOD-004, RUN-007, NFR-002 and AT-02. Claude verified the
[Q2 snapshot](Q2-qwen-image-store.md) before Q3. The implementation session
used no trained weights or GPU. The reviewer copied the ceilings from
the pinned proposal and checked all 325 against the recorded runs.

## Native 2048 and overall result

Claude ran the 2048×2048 comparison once after reviewing the step-zero
controls. The native case had **0 of 65 trajectory exceedances**. Its
MLX peak was 17,958,458,200 bytes against a plan of 43,324,004,944 bytes.
The command took 1,014.49 seconds wall time including comparison stages
(1,011.12 seconds in the test harness, `build/q3/native.log`). Claude
inspected the image at full resolution and found that it followed the
prompt with no visible seams. There was one free run and no native repeat.
The [public CLI size test](Q4-qwen-image-qualification.md) is separate.

Across all five cases, **1 of 325 trajectory comparisons** exceeded its
ceiling. The user accepted the pitcher `denoiser_00` cosine distance as
a documented exception up to the exact recorded value, 7.50093744664726e-5.
The ceiling remains 6.579882193311071e-5. A larger observation fails.
All 325 teacher observations remain without limits or verdicts.

## Four measured GPU cases

Claude ran the weight-free BF16 Metal causality check successfully and
the four cases below on `05ce1db`. Sources are `build/q3/causal.log` and
`build/q3/<case>.log`. The peak is the larger MLX peak in bytes across
both free runs. Time includes the isolated replay and both free runs.

| Case | Seconds | Peak bytes | Trajectory exceedances | Repeat including PNG |
| --- | ---: | ---: | ---: | --- |
| pear | 51.64 | 15,157,759,118 | 0/65 | identical |
| boat | 46.29 | 15,159,450,234 | 0/65 | identical |
| pitcher | 373.32 | 15,441,594,200 | 1/65 | identical |
| repairs | 373.81 | 15,524,025,479 | 0/65 | identical |

Claude reported prompt adherence for pear, boat and repairs. Of the 260
trajectory distances in these four cases,
only pitcher's `denoiser_00` cosine distance exceeded its proposal,
**7.50093745e-5 against 6.57988219e-5**. The unmultiplied reference
distance is 5.26390576e-5, a ratio of 1.425. RMSE was 0.02059795 against
0.02140692, or 1.203 times the reference distance. With recorded BF16
text the teacher cosine distance to BF16 was 1.31998214e-5. The proposal
stands. Repeatability alone cannot explain this discrepancy.

## Step-zero diagnostic

The [denoiser and precision contract](../specs/qwen-image-2.1.md#denoiser)
at lines 81–105 agrees with the explicit rounding points reviewed in
caption normalization, time features, Q/K normalization, rotary pairs,
activations and residuals. Internal kernel accumulation is unverified.
No avoidable precision loss was identified. The private helpers now take
their rounding dtype from the inputs. The served entry points still
require BF16 and use 512 image queries per chunk.

The opt-in test verifies the corrected manifest and both tensor files.
It encodes the recorded token IDs once, releases the language weights,
and runs six predictions of step 0 only. No Euler update or decoder runs.
It reuses the same denoiser weights across the BF16 passes, drops each
prefix, then widens one weight at a time for the FP32 control. The plan
checked before model loading charges both complete denoiser copies
(42,690,748,416 bytes), the existing fixed reserve and cache, and twice
the normal per-pixel and per-token allowances. The four plans range
from 45,247,700,992 to 50,501,066,752 bytes, at least 1,038,540,800 bytes
below 48 GiB. Native is excluded from this diagnostic.

From the root, run the build once, then each case separately. Keep the
original GPU logs intact. Check the first small case before continuing.

```sh
export CARGO_TARGET_DIR=build/target CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0
. ./tools/native/env.sh
mkdir -p build/q3
unset RESUT_CPU_ONLY RESUT_MEMORY_BUDGET_BYTES
cargo test --locked --release --target aarch64-apple-darwin -p resut-qwen-image --lib --no-run
run_qwen_step_zero() {
  RESUT_GPU_TESTS=1 RESUT_QWEN_CASE="$1" lockf -k "${RESUT_GPU_LOCK:?}" env time -l cargo test --locked --release --target aarch64-apple-darwin -p resut-qwen-image --lib denoiser::diagnostic::step_zero_gpu -- --exact --ignored --nocapture >"build/q3/step-zero-$1.log" 2>&1
}
run_qwen_step_zero pear
run_qwen_step_zero boat
run_qwen_step_zero pitcher
run_qwen_step_zero repairs
```

Read all five metrics against both captures. `reference` gives the raw
BF16-to-FP32 distance. The four BF16 alternatives also report distance to
`served`. The diagnostic applies no thresholds.

1. Reproduce the original trajectory with `served` against FP32 and the
   teacher result with `primary_text` against BF16. Investigate any
   failure to reproduce before attributing the difference.
2. Read `variant=fp32 target=fp32` first for arithmetic parity. It uses
   witness text, sample and time and verified identical positions and
   visibility. A residual comparable to BF16 errors warrants arithmetic
   investigation and targeted intermediate checks. A much smaller one
   supports parity at FP32 precision.
3. Compare `served`, `primary_text` and `rounded_witness_text` to separate
   the effect of text conditioning from the remaining BF16 path. Compare
   `chunk128` and `joint` with `served` at fixed Engine text to measure
   scatter from equivalent attention layouts. Similar variation with a
   small FP32 residual supports BF16 rounding scatter. Identical layouts
   or a persistent unexplained BF16 discrepancy leave attribution open.
   Never select a serving path by its proximity to a capture.

### Diagnostic results

Claude ran `47cc74f`. The first four numeric columns give cosine distance
to the FP32 witness at `denoiser_00`. The first three use BF16 inference
with different text inputs. The fourth and the RMSE column use the
widened Engine control. Seconds are test times from `build/q3/step-zero-*.log`.

| Case | Served | BF16 capture text | Rounded witness text | FP32 | FP32 RMSE | MLX peak bytes | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pear | 1.0081475737344636e-4 | 1.4098288502495393e-4 | 7.094535560836501e-5 | 7.497336085293682e-13 | 2.1639818264273293e-6 | 28566419065 | 10.55 |
| boat | 4.271578929238018e-5 | 4.222219461824661e-5 | 4.1559973746663204e-5 | 1.422528761452213e-12 | 2.885478873394325e-6 | 28587508482 | 10.55 |
| pitcher | 7.50093744664726e-5 | 4.0370335995798534e-5 | 5.3505822376731516e-5 | 3.7091441029701855e-12 | 4.6094728578468955e-6 | 29772909002 | 41.47 |
| repairs | 5.632256468379726e-5 | 6.224513474240023e-5 | 4.712377957849512e-5 | 3.91897625462434e-12 | 5.051333821581461e-6 | 30032318220 | 42.36 |

Both alternate attention layouts matched the served output exactly on all
four cases. All five distances to served were zero. FP32 agreement across
the four controls supports the denoiser arithmetic. Changing only the text
input put pitcher's BF16 result below the original trajectory proposal in
both controls. Claude attributes the excess to BF16 rounding, chiefly
through text conditioning. The user accepted this exceedance under the
[recorded exception](tolerances-qwen.toml). No ceiling, serving precision
or attention layout changed in response. The control remains diagnostic.

### Diagnostic CPU checks

Formatting, diff checks and locked workspace Clippy with warnings denied
passed for default, all targets and all targets without default features.
The focused Qwen and MLX suites passed 22 top-level tests. The widened
miniature kept FP32 in the features, prefix and output, produced identical
results across two query partitions and rejected FP32 at the serving
boundary. The release evidence checks verified all four step-zero input
pairs, 75 recorded updates and 65 reference repeat pairs.

```sh
RESUT_CPU_ONLY=1 cargo test --locked --release -p resut-qwen-image --lib denoiser::diagnostic::step_zero_inputs -- --exact --ignored --nocapture
```

In the first four-thread run of each workspace configuration the daemon's
`offline_mutations_share_the_stopped_endpoint_guard` failed when reacquiring
the shared lock after releasing the exclusive one. Three isolated retries
and a parallel default workspace rerun passed. With `RUST_TEST_THREADS=1`,
both workspace suites passed, 142 default and 140 without default features,
35 ignored each. The cause of the intermittent failure is unconfirmed.
Daemon code and tests were unchanged.

## Corrected reference and CPU findings

The [Q1 solver check](Q1-qwen-image-reference.md#solver-precision-check)
distinguishes the miniature CPU scheduler from the MPS target. The original
Q3 update rounded Δσ prematurely. Use the shared Euler operation with
FP32 Δσ and widened velocity, round the product to BF16, add to the
widened sample in FP32, then round the sum to BF16. At step 39 with
sample 0 and velocity 7, early scalar rounding gives −144/1024. The
specified result is −143/1024. Only the Rust unit test's scalar expectation
encoded the old rule. The input fixtures contain schedules, times, tokens,
coordinates and noise and required no change.

The read-only CPU preflight pinned the [attempt 2 manifest](Q1-qwen-image-reference.md#attempt-2-corrected-reference)
and verified the fixture and proposal files plus 15 tensor files. It
checked the recorded sample and velocity at steps 00, 10, 20, 30 and 39
in all five cases against the saved outputs, including signed-zero bits.
The Engine update matched **25/25 primary and 25/25 repeat** updates.
Independent FP32 multiplication and addition matched **25/25 witness**
updates. All 65 primary and repeat output boundaries were identical.
This tests the solver with recorded inputs, independently of model inference.

Q1 attempt 1 leaked future tokens in BF16 MPS language attention.
The Engine already supplies an explicit per-query boolean mask. The
37-row test shares the encoder's mask construction and chunked attention
call, with 32 query heads, eight KV heads and width 128. It uses zero
queries and keys and fills each value vector with its slot index.
The first four outputs were 0, 0.5, 1 and 1.5. A separate BF16 basis
vector per key confirmed uniform visible weights through the diagonal
and zero weight on every future key, including for all 14 system rows.

**CPU precision finding.** The raw BF16 CPU ramp differs from i/2 at
zero-based rows 12, 14, 25 and 29. For example, rounding 1/13 to BF16
before multiplying by the sum 78 gives 6.03125 at row 12. The CPU test
checks the exact BF16 result from this arithmetic at every row and head.
An FP32 control through the same attention path rounded at output gives
exactly i/2 at every row. The Metal test requires i/2 directly from
BF16 attention and also checks every key's visibility. A mismatch stops
the smoke gate for review. No production attention precision changed.

## Admission calculation

Use the sum below even though language, transformer and decoder weights
are evaluated in separate lifetimes. Private conversions use their store
charge. The table uses the direct cache, one image and no other resident.

| Item | Bytes at 2048² and 8,191 retained tokens |
| --- | ---: |
| Active payload, 822 tensors | 30,379,334,224 |
| Largest embedding copy plus 1 MiB reader | 1,245,708,288 |
| Tokenizer, mapping prefixes and runtime allowance | 536,870,912 |
| Inference at 2,560 bytes per output pixel | 10,737,418,240 |
| Prefix and text workspace at 768 KiB per retained token | 6,441,664,512 |
| MLX cache | 402,653,184 |
| **Planned peak** | **49,743,649,360** |
| **Remaining under 48 GiB** | **1,795,958,192** |

- At maximum area S is 16,384. A 32-head FP32 score matrix across
  (T + S)² would take almost 72 GiB. Separate text and image queries
  and evaluate at most 512 rows against every eligible key. Each FP32
  score buffer now takes at most 1.5 GiB. Three such buffers cost
  4.5 GiB. At 8,205 rendered rows the language equivalent costs at most
  513 MiB per buffer, plus a roughly 64 MiB boolean mask.
- One BF16 image stream is 128 MiB. A joint K or V is at most 192 MiB.
  A triple-width FFN branch takes 384 MiB in BF16 or 768 MiB widened.
  Budget another 2 GiB for streams, projections, concatenation and rotary
  work and 3.5 GiB for FFN intermediates and scratch. This gives 10 GiB
  at 2048². The per-pixel rate also scales with the image key length.
  Text K and V require exactly 32 × 2 × 4,096 × 2 = 524,288 bytes per
  retained row. The additional 256 KiB per row covers text work including
  the text-dependent score columns (three 512 × 32 FP32 rows per key
  cost 192 KiB). Charge the actual T at submission and the maximum at
  discovery. No old target keys survive an update.
- The FP32 decoder runs after both larger components have been released,
  leaving over 27 GiB of charged weight capacity unused. Middle attention
  uses 256 queries and one head, up to 16 MiB per score buffer. At 2048²
  the largest unpartitioned up-path stream is 512² × 1,152 × 4 = 1.125 GiB.
  Even an explicit 3 × 3 expansion there would cost 10.125 GiB plus input,
  output and skips. A full 288-channel stream at 2048² would cost 4.5 GiB
  before its convolution. Start bounded execution after stage 2 residuals.
  Six source rows per side suffice for the last resampler and seven final
  convolutions, six half-resolution convolutions and the preceding resampler,
  giving ceil((8/2 + 6 + 1)/2) = 6. With 16 interior rows the largest
  full-resolution band is 112 × 2,048 × 288 FP32, or 252 MiB (315 MiB at
  width 2,560). All global attention precedes this split. Discard halo
  outputs and preserve the original image boundary padding.

These are planning estimates. Kernel scratch, page residency, allocator
behavior and actual physical footprint need measurement. Do not raise the
budget if a case fails. Capture the last completed stage and the peak.

| Q1 case | Size | T | Planned GiB |
| --- | --- | ---: | ---: |
| pear | 256 × 256 | 23 | 30.501 |
| boat | 320 × 256 | 24 | 30.541 |
| pitcher | 1024 × 1024 | 28 | 32.849 |
| repairs | 1024 × 1024 | 163 | 32.948 |
| native | 2048 × 2048 | 28 | 40.349 |

## Initial Q3 headless checks · 2026-12-21

Rust and Cargo 1.99.1, pinned native inputs, MLX Rust bindings 0.34.0,
`RESUT_CPU_ONLY=1`, no GPU opt-in, empty Hub root. Used
`CARGO_TARGET_DIR=build/target`, `CARGO_PROFILE_DEV_DEBUG=0` and
`CARGO_INCREMENTAL=0`. Total ignored build tree about 5.7 GiB including
Q2. No new third-party dependencies.

- `cargo fmt --all -- --check` and `git diff --check` passed. Workspace
  Clippy with `--locked` and `-D warnings` passed default and no-default
  builds with and without `--all-targets`, plus all targets with defaults
  off and each of `resut/profiling` and `resut/diagnostics`.
- `cargo test --locked --workspace --no-fail-fast` passed 138 tests.
  Adding `--no-default-features` passed 136 on retry. Both ignored 32.
  On one parallel run the existing
  `offline_verification_rehashes_on_identity_change_and_on_demand` test
  got no optional receipt handle at its first reopen. It passed three
  isolated retries and the full rerun. Cause unconfirmed. No change to
  the store's receipt handling or test.
- `cargo test --locked --release -p resut-qwen-image` passed 16 CPU tests
  with the three evidence, tokenizer and GPU checks ignored.
- The small generated weights exercise all 36 language blocks, pre-RMS
  block 35, causality and the prefix drop. A two-feature grouped-attention
  case checks KV head selection and the MLP against hand-computed means
  and scalar arithmetic. Two miniature transformer blocks with one
  128-wide head match full joint masked execution bit for bit at two times
  with different samples. Also compared query partitions with unsplit
  attention, time features, modulation, text gain, three rotary axes and
  all 40 rounded Euler updates with independent CPU calculations.
- The miniature decoder uses all five stages. Checked channel order and
  inverse statistics, scalar pixel norm and spatial attention, shortcut
  indices, full-height versus banded convolutions, clamping and RGB
  independence from alpha. Checked proposal lookup, zero limits, norm
  floor, RGBA axis and percentile interpolation with synthetic values.
- Admission passed at the exact peak and failed one byte below. Public
  daemon tests cover fixed settings, geometry, discovery, licensing and
  missing snapshots. Both schema exports matched the working tree with
  `diff -ru`. Only the optional license message was added to the five
  [revision 1 responses](../../schemas/README.md#model-readiness-and-ownership).
- Minimal, Standard, Observable and Research release builds passed with
  the [documented feature sets](https://github.com/brampf/resut-engine/blob/swift-migration-evidence/README.md#choose-a-build-variant),
  reusing the headless target. All advertised the expected variant and
  four catalog entries. In each build the three earlier empty-store
  inspection JSON replies matched the pre-Q3 bytes with `cmp` and their
  list rows matched in order after compact JSON serialization.

## Follow-up checks · 2026-12-28

The follow-up used the same headless settings, four build jobs and four
test threads. Cargo commands sharing a target ran serially. Formatting,
diff checks, hashing and a separate replay of the built CPU test binary
ran alongside them.

- `cargo fmt --all -- --check` and `git diff --check` passed.
- `cargo clippy --locked --workspace -- -D warnings` passed, also with
  `--all-targets` and with `--all-targets --no-default-features`.
- `cargo test --locked -p resut-qwen-image -p resut-model-mlx --no-fail-fast`
  passed 21 top-level tests, including case selection and the distinction
  between pending teacher measurements and trajectory exceedances.
- `cargo test --locked --workspace --no-fail-fast` passed 141 top-level
  tests with default features and 139 with `--no-default-features`.
  Both ignored 33. Each suite also passed the nested precision subprocess.
- Release CPU checks passed for both Euler tests, the language ramp and
  the read-only evidence preflight below. No model or GPU run was made.

## Frozen replay checks · 2026-12-29

The replay verifies the corrected manifest and proposal SHA-256 values,
model, revision, schema, status, norm floor and pending teacher status.
It checks all 325 ceilings against the pinned proposal, allowing one
unit in the last place only for the difference between the JSON and TOML
parsers. The TOML values govern comparisons directly. The recorded
`{:e}` observation round-trips exactly, with no slack for the exception.

Formatting and seven crate Clippy configurations with warnings denied
passed. The CPU suite passed 23 tests with five ignored. Tests cover
the complete grid, parser precision, ordinary failures, exact exception
scope, the next representable value and separation of teacher distances.
The release replay compiled with `--no-run`. The GPU measurements above
predate enforcement.

The reviewer then ran the enforcing replay for pitcher and pear on the
reference Mac. Both passed with every distance identical to the earlier
runs. Pitcher reported one `EXCEPTION` and no failure, pear neither.
Boat, repairs and native were not repeated. Their recorded values pass
against the frozen file.

## Reviewer commands

Use the prepared native inputs, complete authorized Hub cache and corrected
Q1 output under `artifacts/q1-reference/qwen-image-2.1/`. The CPU preflight
needs only the evidence. Run from the repository root.

```sh
export CARGO_TARGET_DIR=build/target CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0
. ./tools/native/env.sh
mkdir -p build/q3
RESUT_CPU_ONLY=1 cargo test --locked --release -p resut-qwen-image --test model q1_evidence -- --exact --ignored --nocapture
```

Use a separate target triple for the Metal build. Run the weight-free
causality test first and stop if it fails.

```sh
unset RESUT_CPU_ONLY RESUT_MEMORY_BUDGET_BYTES RESUT_QWEN_REPEAT_NATIVE
export RESUT_GPU_TESTS=1
cargo test --locked --release --target aarch64-apple-darwin -p resut-model-mlx --lib --no-run
cargo test --locked --release --target aarch64-apple-darwin -p resut-qwen-image --test model --no-run
lockf -k "${RESUT_GPU_LOCK:?}" cargo test --locked --release --target aarch64-apple-darwin -p resut-model-mlx --lib qwen3::tests::causal_ramp_gpu -- --exact --ignored --nocapture
```

Each call starts a separate process with one required, validated case
and takes the lock for that case only. Review each log even on exit zero.
Follow progress with `tail -f build/q3/pear.log` or the corresponding case log.

```sh
run_qwen_case() {
  RESUT_QWEN_CASE="$1" lockf -k "${RESUT_GPU_LOCK:?}" env time -l cargo test --locked --release --target aarch64-apple-darwin -p resut-qwen-image --test model q1_reference -- --exact --ignored --nocapture >"build/q3/$1.log" 2>&1
}
run_qwen_case pear
```

Compare `build/q3/pear.png` immediately with the corrected BF16 primary
and FP32 witness at `artifacts/q1-reference/qwen-image-2.1/{bf16,fp32}/pear/image.png`.
Check prompt adherence and every stage. Stop on missing subjects, large
drift or structural failures. Apply the same checks to the second smoke case.

```sh
run_qwen_case boat
```

After both smoke cases pass inspection, run each medium case separately.

```sh
run_qwen_case pitcher
run_qwen_case repairs
```

Claude released native after reviewing the four controls. Run it last.

```sh
run_qwen_case native
```

Pear, boat, pitcher and repairs always repeat the full BF16 run. Native
defaults to one run. Only with a reason recorded here under
[verification strategy §11](verification-strategy.md#11-order-of-long-reference-and-model-runs)
use `(export RESUT_QWEN_REPEAT_NATIVE=1 && run_qwen_case native)` instead.
Unset or `0` means the default and other values besides `1` are rejected.
Repeats check SHA-256 equality for the caption, all 40 velocities and
updated samples, raw RGBA, final RGB and PNG bytes. The first run writes
`build/q3/<case>.png`. Inspect the full images for text, clipping, seams
and [scene fidelity](Q1-qwen-image-reference.md#evidence-and-proposed-tolerance-method).

Each measured stage immediately prints five distances. The 13 stages are
text, prediction and update at 00/10/20/30/39, raw decode and final RGB.
The primary comparisons use recorded inputs for the first 12 boundaries
and a whole request from the same noise for final RGB. Teacher-forced
observations print `limit=pending` without verdicts. The 65 free-running
comparisons against the FP32 witness print `observed` and `limit` with
`PASS`, `EXCEPTION` or `FAIL`. An exception requires the exact listed
case, stage and metric and an observation above the unchanged ceiling
but no greater than `accepted_observed`. It counts separately from
failures. The replay prints the case summary before failing on any
other exceedance. Structural errors, nonfinite results, peak overruns
and repeat differences also fail the test.

```text
trajectory pitcher denoiser_00 cosine_distance observed=7.50093744664726e-5 limit=6.579882193311071e-5 accepted_observed=7.50093744664726e-5 EXCEPTION
case=<name> comparisons=130 teacher_pending=65 trajectory_frozen=65 exceptions=<count> failures=<count> free_runs=<1 or 2>
```

Return all five logs, the GPU causality result and visual findings.
The separate [E5 comparison](E5-cache.md) remains the legacy regression
check. Allow roughly 5–25 minutes and 2–5 GiB of disk for warm Metal
builds, and 1–6 hours for the five isolated replays and nine free runs
combined, with under 0.2 GiB for logs and PNGs. The case plans above
range from 30.501 to 40.349 GiB. These are estimates, not measured GPU
peaks or timings. Q4 still needs size and switching qualification.
