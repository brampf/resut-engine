# N4 · FLUX 3 Image Klein inference

**Review candidate `a1f8716`, 2026-12-20. Numerical acceptance failed.**
The initial run and candidate both exceed the [frozen limits](tolerances-flux3.toml).
No fixture, capture or ceiling changed. The test deliberately fails if
any measured value exceeds its limit. Claude reviews the implementation,
measurements and images. Only the user may change a limit or freeze the
[separate replay proposal](#proposed-teacher-forced-limits).

## Implementation and evidence

See the [contract](../specs/flux3-image-klein.md), [N1 procedure](N1-flux3-reference.md),
[N3 conversion](N3-flux3-store.md) and [staging decision](../adr/0027-flux3-inference.md).
The third typed adapter runs the Qwen3-VL language path through block
31. It preserves all eight taps, padding queries and explicit positions.
Five early blocks per stream precede 28 joint blocks. The two time
embeddings condition 16 updates. Attention calls MLX fused SDPA.
The loaded conversion supplies native FP32 decoder weights. Inverse BN
rounds the mean, standard deviation, product and sum in BF16 before
widening. PNG quantization uses ties to even. No prompt expansion,
guidance, packed path, edit mode or size above 1024² is enabled.

Shared changes move the existing sealed mapping boundary into
`resut-model-mapped`, expose component selection and pinned tokenizer
verification in the store, and generalize position inputs, stage
checkpoints, Euler updates, profile validation and output rounding in
`resut-model-mlx`. Previously shipped adapters retain their defaults.
The daemon charges actual padded length on submission, rechecks
residency on dispatch, and checks cancellation and the execution deadline
between evaluated blocks or groups, updates and output stages. A running
Metal command can finish before cancellation takes effect.

Reference Mac, M5 Pro, 64 GB, macOS 27.3, Rust and Cargo 1.99.1,
mlx-rs 0.34.0. Standard release unless specified. The clean baseline
was built from `84268e5` in the same worktree. No external runtime image
was used as numerical evidence. Both model stores and the N1 attempt 2
captures were read without modification. The switch test used private
copy-on-write clones of the existing conversions. No acquisition ran.

## Method and isolation

The native harness verifies both manifest hashes, all eight tensor file
hashes, shapes, dtypes and finite values. It checks tokens, padding,
positions, initial noise, schedule arrays and recorded time pairs.
All 16 predictions and updates run. At the 13 selected stages, Engine
output is compared with the FP32 witness following its own trajectory
from identical BF16 noise. The isolated path instead supplies all the
recorded BF16-run inputs named in the teacher map and measures against
the primary output. The shared G3a comparison code uses host FP64,
the fixture channel axes and the frozen norm floor. RGB is checked
before PNG conversion.

The first differing learned stage is the text encoder. Only repairs
exceeds a text limit, with maximum relative channel L₂ 0.0962245 against
0.0841292. The first denoiser and update are inside all ceilings.
All four step-04 and step-08 predictions exceed at least one ceiling.
On recorded inputs the 20 scheduler updates and four decoder input
unpacks reproduce the reference exactly. Isolated FP32 decode RMSE
ranges from 0.000622 to 0.000977. This rules out the update rule and
unpacking as sources of independent error on the captured examples.

Three bounded diagnostic runs examined the remaining differences.

1. Replacing just the caption with the recorded BF16 tensor while
   integrating from the same noise reduced pear step-08 cosine distance
   to 0.000183963, below 0.000187234. Pitcher step 04 still reached
   0.00370620 against 0.00245421 and repairs step 08 reached 0.00218453
   against 0.000981829. On repairs step 08, velocity RMSE to the primary
   fell from 0.0560066 with that evolving sample to 0.00695209 when
   the sample was also teacher-forced. Caption differences and accumulated
   denoiser differences both contribute.
2. Widening Qwen RMS or SDPA explicitly did not change measured
   distances. Forming rotary frequencies by reciprocal positive powers
   moved the errors in both directions and still missed the repairs
   channel ceiling. Kept the specified negative power.
3. At steps 04 and 08, widening SDPA produced the same velocities.
   Explicit centered layer normalization and device exponential time
   features moved isolated results without consistently closing the gap.
   On repairs step 08, respective RMSEs were 0.006870 and 0.006926.
   No alternate computation was selected to fit individual cases.

The evidence localizes a compounding difference in learned BF16 stages.
It does not identify a unique kernel or prove a particular MPS accumulator
precision. A sanitized per-block trace for repairs, including the eight
language taps and early and joint residuals, would help distinguish
projection, reduction and rotary rounding before considering a limit change.

The initial and optimized runs gave identical values for all 260 trajectory
and 240 isolated comparisons. The candidate still fails the numerical gate.

## Frozen trajectory results

**70 of 260 comparisons exceed their ceilings** across 33 of 52 case and stage pairs. The counts for pear, boat, pitcher and repairs are 16, 15, 12, 27 respectively. Each cell below shows the largest of the five measured-to-limit ratios. Bold means above 1 before rounding. Steps are zero-based.

| Stage | pear | boat | pitcher | repairs |
| --- | ---: | ---: | ---: | ---: |
| text_encoder | 0.80000 | 0.94209 | 0.80000 | **1.14377** |
| denoiser_00 | 0.87378 | 0.83735 | 0.96860 | 0.85604 |
| scheduler_00 | 0.80193 | 0.80000 | 0.80389 | 0.80241 |
| denoiser_04 | **1.10284** | **1.03881** | **1.42580** | **1.12826** |
| scheduler_04 | 0.81444 | 0.84250 | **1.06027** | 0.84101 |
| denoiser_08 | **1.68786** | **1.23495** | **1.04304** | **1.72136** |
| scheduler_08 | 0.94807 | 0.87088 | **1.04517** | **1.13471** |
| denoiser_12 | **1.10917** | 0.99734 | 0.99858 | **1.39708** |
| scheduler_12 | **1.32606** | **1.08971** | **1.01407** | **1.50699** |
| denoiser_15 | **1.03856** | 0.96471 | **1.00595** | **1.24772** |
| scheduler_15 | **1.15216** | **1.11781** | **1.00723** | **1.37325** |
| vae_decode | **1.13830** | **1.34039** | **1.11398** | **1.29250** |
| final_image | **1.12344** | **1.40203** | **1.11363** | **1.28845** |

## Proposed teacher-forced limits

Pending user decision. For each stage and metric take 1.25 times the largest isolated distance to the BF16 run over the four cases. Keep exact zeros. These are separate from the frozen trajectories. The table shows proposals rounded to eight significant digits. The underlying log retains all 240 measurements. The two right columns give the maximum and interpolated 99th percentile of relative channel L₂.

| Stage | Max abs | RMSE | 1 − cosine | Max L₂ | P99 L₂ |
| --- | ---: | ---: | ---: | ---: | ---: |
| text_encoder | 20 | 0.074964507 | 4.1324845e-06 | 0.33807742 | 0.13079543 |
| denoiser_00 | 0.20751953 | 0.018982136 | 5.0093788e-05 | 0.018068164 | 0.016929384 |
| scheduler_00 | 0 | 0 | 0 | 0 | 0 |
| denoiser_04 | 0.14160156 | 0.011448589 | 3.5695559e-05 | 0.014765108 | 0.012971202 |
| scheduler_04 | 0 | 0 | 0 | 0 | 0 |
| denoiser_08 | 0.17578125 | 0.0088959519 | 2.3998418e-05 | 0.01046122 | 0.0096997539 |
| scheduler_08 | 0 | 0 | 0 | 0 | 0 |
| denoiser_12 | 0.20019531 | 0.010871513 | 3.5393228e-05 | 0.014753571 | 0.013854734 |
| scheduler_12 | 0 | 0 | 0 | 0 | 0 |
| denoiser_15 | 0.32226562 | 0.025149887 | 0.00019167364 | 0.029062257 | 0.028015039 |
| scheduler_15 | 0 | 0 | 0 | 0 | 0 |
| vae_decode | 0.036943017 | 0.001221544 | 1.1664323e-06 | 0.0023989652 | 0.0023916601 |

## Admission and speed

Charge 17,192,561,420 conversion bytes and 384 MiB of allocator cache.
Activation bytes are `2 GiB + 10,240 × width × height + 524,288 × T`
for padded length T. The fixed reserve covers host and small-shape
costs. The area term covers the FP32 decoder. The length reserve covers
the stacked caption, projected streams, causal mask and attention work
up to T = 8,192. Discovery reserves that full length for its largest
square. The exact seven pairs are checked separately because the schema
expresses side intervals and area. An available conversion is required
for the tokenizer check. A missing installation returns local import help.

Following [P4](P4-qhd.md#how-the-allowance-was-chosen), the table uses
whole-request high-water marks and a minimum 10% margin. Each smaller
size used R2 and a fresh foreground daemon. The length stress case used
8,184 repetitions of a space followed by `a` plus the eight rendering
tokens. For the ten-image run use the largest MLX peak at each T and
charge the entire daemon lifetime peak footprint against each allowance.
All sizes are in GiB except the pixel dimensions. MLX less DiT subtracts
only the 9,756,494,848 transformer payload bytes known to be simultaneous
during prediction. This increment describes the transformer stage. Decode runs separately. Physical uses the full `time -l` peak without
subtracting even the decoder or process baseline. Margin is allowance
divided by the larger increment minus one. MLX active bytes after each
request were zero. A cache hit reuses the verified handle, while each
stage still incurs mapping, file access or loading costs.

| Size | T | MLX | MLX less DiT | Physical | Allowance | Margin | Plan |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256×256 | 160 | 9.169 | 0.082 | 1.640 | 2.703 | 64.8% | 19.090 |
| 320×256 | 160 | 9.181 | 0.095 | 1.563 | 2.859 | 82.9% | 19.246 |
| 512×512 | 160 | 9.315 | 0.229 | 2.926 | 4.578 | 56.5% | 20.965 |
| 768×768 | 160 | 9.558 | 0.472 | 5.163 | 7.703 | 49.2% | 24.090 |
| 768×1024 | 160 | 9.640 | 0.554 | 6.695 | 9.578 | 43.1% | 25.965 |
| 1024×768 | 160 | 9.640 | 0.554 | 6.698 | 9.578 | 43.0% | 25.965 |
| 1024×1024 | 8192 | 10.837 | 1.750 | 8.870 | 16.000 | 80.4% | 32.387 |
| 1024×1024 | 160 | 9.802 | 0.716 | 8.947 | 12.078 | 35.0% | 28.465 |
| 1024×1024 | 240 | 9.791 | 0.705 | 8.947 | 12.117 | 35.4% | 28.504 |

All times below are seconds. Load includes cold store verification and
handle creation. Text includes the encoder read. The first step includes
transformer preparation, with a warm median of 3.768 s versus 2.090 s
for the pooled remaining steps. VAE includes loading and unpacking.
Run includes work between measured stages. CLI is elapsed generation
time excluding the later export. Cold means a new daemon with no
resident handle. The filesystem cache was not purged.

**All nine warm CLI requests met 41.6 s.** Median 39.01 s, range
38.47–40.40 s. Median daemon run 38.976 s. The separate maximum-length
stress request took 148.76 s cold. The speed result describes the N0
prompts. Longer prompts cost more. The 41.6 s comparison is the
user-supplied local figure. No external runtime ran in N4.

The smaller-size and length probes preceded the extraction of the shared
mapping crate. The optimized arithmetic was the same. The gallery,
public switches and final reference suite used the committed candidate.

The first version took 44.92 s warm on C6. Compiling just the gate
and product gave 45.01 s. Keeping FP32 head normalization and rotation
on the contiguous head dimension before transposing, and compiling
the pointwise rotation, brought the same prompt to 40.27 s. R2 and C6
were byte-identical across those trials and the clean gallery. No
further tuning after the speed and footprint targets were met.

| Prompt | Load | Text | 16 steps | Mean step | VAE | Pixels + PNG | Run | CLI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R1 | 5.401 | 1.281 | 35.356 | 2.210 | 2.477 | 0.065 | 44.634 | 44.75 |
| R2 | 0.000 | 1.307 | 35.994 | 2.250 | 2.322 | 0.066 | 39.720 | 39.75 |
| R3 | 0.000 | 1.491 | 36.554 | 2.285 | 2.233 | 0.069 | 40.374 | 40.40 |
| R4 | 0.000 | 1.351 | 35.298 | 2.206 | 2.240 | 0.060 | 38.976 | 39.01 |
| C1 | 0.000 | 1.325 | 34.853 | 2.178 | 2.231 | 0.157 | 38.594 | 38.61 |
| C2 | 0.000 | 1.308 | 34.864 | 2.179 | 2.240 | 0.086 | 38.527 | 38.53 |
| C3 | 0.000 | 1.347 | 34.750 | 2.172 | 2.253 | 0.061 | 38.438 | 38.47 |
| C4 | 0.000 | 1.674 | 34.953 | 2.185 | 2.261 | 0.075 | 38.996 | 39.02 |
| C5 | 0.000 | 1.318 | 34.677 | 2.167 | 2.277 | 0.150 | 38.450 | 38.48 |
| C6 | 0.000 | 1.288 | 35.376 | 2.211 | 2.250 | 0.068 | 39.012 | 39.02 |

## Visual observations for review

The four Engine replays and corresponding N1 BF16 and FP32 captures
have closely similar layouts at inspection scale. A green pear lies
sideways on a white plate with its stem at the right edge. The red
folded boat has a dark rippled reflection in gray water. No clear sky
or horizon is visible. The speckled blue pitcher is backlit and one of
the three lemon pieces is a cut half. Repairs shows two adults with the
bell and folded umbrella, two stools, clock, bicycle and black cat.
The cat is in front of the left stool. Gold REPAIRS appears in the
opening instead of on the open door. These placement issues are
visible in both N1 precisions too. I saw no blank frame or abrupt
edge of a decoded tile. This inspection does not resolve numeric drift.

The ten public CLI images below use the original N0 captions, 1024²
and seed 42. The repair caption therefore has a different seed than
the N1 capture. Full-resolution PNGs and per-request receipts remain
in the N4 review logs. Claude owns the verdict.

| ID | Observation |
| --- | --- |
| R1 | Cool light from the left window picks out loose gray hair and skin texture. The navy cardigan, blurred cupboards and kettle are visible. |
| R2 | Two wet, clay-streaked hands surround a ridged cup on the wheel. The nearer hand is cropped at the left. Some fingers are hidden. |
| R3 | Both cyclists and bikes are in frame with reflections and the requested jacket colors. They face each other with nearly touching front wheels. The image reads as a meeting head-on. |
| R4 | Spoon, droplets, scratched wood and a curved bright pattern in the left shadow are visible. The glass is seen somewhat from above. The handle shifts slightly at the waterline. |
| C1 | Four separated red discs above three separated blue squares on white. |
| C2 | Yellow cube at left, blue sphere at right and a red cone behind. The sphere occludes the lower center of the cone, leaving part of its base visible on the right. |
| C3 | Glossy blue pitcher with one handle and spout. Three whole lemons to its right, warm window light and long shadows on wood. |
| C4 | The white sign reads “NORTH & SON” over “OPEN 08:30” in the green frame. Small print-like marks remain on the books behind it. |
| C5 | The white ticket has two centered black lines, “BERLIN 27” and “北京南站”, on a dark gray background. |
| C6 | Both adults are head to toe with the requested clothing, bell and blue umbrella. There are two stools, a clock, a black cat at the left stool and a partially occluded white bicycle. Gold REPAIRS appears on the dark brick surface inside the opening. |

## Verification and reproduction

After the documented native setup, use the locked workspace and
`CARGO_TARGET_DIR=build/target`. Build outside the GPU lock. Run compiled
test executables under the lock on the reference Mac with
`RESUT_GPU_TESTS=1` for explicitly selected GPU tests. These commands
show the test selection. Supply the executable paths printed by Cargo
and a private store with all three pins for the switching test.

```sh
cargo fmt --all --check
cargo clippy --locked --workspace -- -D warnings
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo clippy --locked --workspace --no-default-features -- -D warnings
cargo clippy --locked --workspace --no-default-features --all-targets -- -D warnings
RESUT_CPU_ONLY=1 cargo test --locked --workspace --no-fail-fast --target aarch64-apple-darwin
cargo test --locked --workspace --no-run
cargo test --locked --release -p resut-flux3 --test model --no-run
cargo test --locked --release -p resut --test daemon --no-run
cargo test --locked -p resut-flux -p resut-z-image --test model --no-run
lockf -k "$RESUT_GPU_LOCK" env RESUT_GPU_TESTS=1 "$flux3_test" n1_reference_acceptance --exact --ignored --nocapture
lockf -k "$RESUT_GPU_LOCK" env RESUT_GPU_TESTS=1 RESUT_THREE_MODEL_STORE="$store" "$daemon_test" public_three_model_daemon_acceptance --exact --ignored --nocapture
for suite in "$flux_test" "$z_image_test"; do
  lockf -k "$RESUT_GPU_LOCK" env RESUT_GPU_TESTS=1 "$suite" g3a_reference_acceptance --exact --ignored --nocapture
done
```

The N4 harness expects `build/n3-flux3-store` and
`artifacts/n1-attempt2/flux3-image-klein`. It writes four review PNGs
under `build/`. The N0 gallery used a private foreground daemon with
the default budget, one `resut generate --request … --json` per prompt
then `resut artifact export`. A separate guard logged elapsed lock time,
pressure, thermal state, swap and process-tree footprint. Its stop limits
were pressure other than level 1, serious thermal state, swap growth
above 128 MiB over one idle baseline or the lock time cap. The test
harness checks MLX peaks at stage boundaries and the CLI driver checks
each completed result against its admitted plan.

Formatting, the four Clippy invocations with warnings denied, headless
workspace tests (95 passed, 26 ignored), the 22 byte-identical exported
schemas and Minimal, Standard, Observable and Research release builds all
passed. Each CLI reported a clean candidate and the expected features.
The release builds shared the target directory. The private gallery used
the saved default Standard pair. Some test and variant compilation outside
the GPU lock overlapped the first gallery requests. No time correction
has been applied.

The public missing-installation test returned local acquisition guidance.
With the three-model store the overlong rendering (8,193 tokens) and
guidance were refused before queueing. The model remained available and
the job list empty. Four 256² requests succeeded. The two FLUX 3 PNGs
matched byte for byte, and a running 1024² request cancelled. These
are reported bytes including the starting residency in the switch plan.

| Request | MLX peak | Plan | Other retained | Unloaded |
| --- | ---: | ---: | ---: | ---: |
| FLUX 3 | 9,828,184,332 | 20,455,729,932 | 0 | 0 |
| FLUX.2 | 14,571,639,330 | 33,222,538,450 | 17,192,561,420 | 0 |
| Z-Image | 20,735,034,018 | 31,673,791,698 | 0 | 31,271,138,514 |
| FLUX 3 | 20,252,043,398 | 20,654,771,654 | 0 | 20,252,118,470 |

The last peak reflects the outgoing Z-Image model. The admission decision
accounts for the larger of starting residency with cache and the incoming
plan after eviction. A FLUX 3 handle is conservatively charged the full
conversion even when all stage arrays have already dropped.

Both previous frozen BF16 suites passed, including flagged near-limit
values. FLUX.2 passed 135 trajectory and 120 teacher-forced comparisons.
Pear final-image cosine and boat text cosine were borderline. Z-Image
passed 150 trajectory and 150 teacher-forced comparisons. Pitcher text
P99 relative channel L₂ was borderline. All six G3a output rasters
matched the previously generated files in the worktree.

The 27 prebuilt standard workspace test executables ran from their
crate directories under the lock with opt-in tests disabled. 95 passed,
26 ignored and zero failed. Doc tests were included in the headless
workspace run. The public CLI byte comparison used identical requests
and conversions on clean Standard builds `84268e5` and `a1f8716`.
All six exported PNGs compared equal. SHA-256 prefixes follow.

| Model | R2, seed 42 | C4, seed 8675309 | C6, seed 42 |
| --- | --- | --- | --- |
| FLUX.2 | `fec545a0dffbdb53` | `9d81320903f4d807` | `6f5143b4326fc55a` |
| Z-Image | `117ed46705ff66cb` | `86d6565997987743` | `2f8d574e8df6b606` |

With the budget lowered to exactly 20,455,729,932 bytes, 256² pear
(T = 80) succeeded and R2 (T = 160) was refused before queueing.
The second case required 20,497,672,972 bytes, exactly 40 MiB more.
Discovery reported a conservative maximum square of zero at this
budget because no square fits the longest legal rendering. The daemon
peak footprint for the successful request was 1,535,395,304 bytes.

A separate foreground daemon repeated the first three switches, then
loaded FLUX 3 for 1024² C6 after Z-Image. Process lifetime peak physical
footprint was 21,242,478,000 bytes (19.784 GiB) for the entire sequence.
The last job took 46.95 s cold including 5.839 s model load. Its PNG
matched the gallery exactly. None of the switching or speed runs raised
the 48 GiB default.

## GPU accounting

The guard logged 28 acquisitions totaling 2,077.404 s. Charging an
additional 0.1 s per acquisition and rounding up gives **34 min 41 s
of 120 min**. This includes the baseline, initial unregistered-model
attempt, both full N4 runs, diagnostic variants, qualification, the
ten exports, regression tests and harness retries. Three harness
attempts stopped on a driver invocation, request path or directory
name error and were corrected. The two complete N4 runs failed on the
frozen comparisons reported here. Pressure stayed at level 1, thermal
state nominal, with no measured swap growth over the one idle baseline
of 1,431,240,704 bytes. No observed MLX peak exceeded its plan. The
private daemons stopped and the retained lock file was free at handoff.

## Individual exceedances

Distances and ceilings rounded here to nine significant digits. All comparisons use unrounded values. Relative L₂ columns in the proposal use the same definitions as the last two metric names below.

| Case | Stage | Metric | Observed | Frozen | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| pear | denoiser_04 | cosine_distance | 0.000420854944 | 0.000381611237 | 1.102837 |
| pear | denoiser_08 | max_absolute | 0.396122098 | 0.336574763 | 1.176922 |
| pear | denoiser_08 | rmse | 0.0300885027 | 0.0262313971 | 1.147042 |
| pear | denoiser_08 | cosine_distance | 0.000316025564 | 0.000187234145 | 1.687863 |
| pear | denoiser_08 | max_channel_relative_l2 | 0.0436664606 | 0.0316412333 | 1.380049 |
| pear | denoiser_08 | p99_channel_relative_l2 | 0.0409625633 | 0.0306425657 | 1.336786 |
| pear | denoiser_12 | cosine_distance | 0.000546316702 | 0.000492547001 | 1.109167 |
| pear | scheduler_12 | max_absolute | 0.11912322 | 0.0945775211 | 1.259530 |
| pear | scheduler_12 | rmse | 0.0101202692 | 0.0098380901 | 1.028682 |
| pear | scheduler_12 | cosine_distance | 9.37662369e-05 | 7.07102728e-05 | 1.326062 |
| pear | scheduler_12 | max_channel_relative_l2 | 0.0191796119 | 0.0191596574 | 1.001041 |
| pear | scheduler_12 | p99_channel_relative_l2 | 0.0187342573 | 0.0181160337 | 1.034126 |
| pear | denoiser_15 | cosine_distance | 0.00154404235 | 0.00148671017 | 1.038563 |
| pear | scheduler_15 | cosine_distance | 0.000697875786 | 0.000605713427 | 1.152155 |
| pear | vae_decode | cosine_distance | 0.000648956192 | 0.000570109072 | 1.138302 |
| pear | final_image | cosine_distance | 9.56787613e-05 | 8.51656809e-05 | 1.123443 |
| boat | denoiser_04 | max_channel_relative_l2 | 0.0365146275 | 0.035150563 | 1.038806 |
| boat | denoiser_08 | max_absolute | 0.218079805 | 0.176589563 | 1.234953 |
| boat | denoiser_08 | cosine_distance | 0.000119508402 | 0.000107803578 | 1.108575 |
| boat | denoiser_08 | max_channel_relative_l2 | 0.025287604 | 0.0246608403 | 1.025415 |
| boat | scheduler_12 | cosine_distance | 4.35770314e-05 | 3.99893866e-05 | 1.089715 |
| boat | scheduler_12 | max_channel_relative_l2 | 0.0143362051 | 0.0139060039 | 1.030936 |
| boat | scheduler_15 | cosine_distance | 0.000263740182 | 0.000235943906 | 1.117809 |
| boat | vae_decode | rmse | 0.0137834817 | 0.0133738629 | 1.030628 |
| boat | vae_decode | cosine_distance | 0.000339171164 | 0.000253039537 | 1.340388 |
| boat | vae_decode | max_channel_relative_l2 | 0.0269166177 | 0.0258642311 | 1.040689 |
| boat | vae_decode | p99_channel_relative_l2 | 0.0268939455 | 0.0258501086 | 1.040380 |
| boat | final_image | rmse | 0.00689174069 | 0.00668693099 | 1.030628 |
| boat | final_image | cosine_distance | 5.80191152e-05 | 4.13822976e-05 | 1.402027 |
| boat | final_image | max_channel_relative_l2 | 0.0121190881 | 0.0116463002 | 1.040596 |
| boat | final_image | p99_channel_relative_l2 | 0.0121124501 | 0.0116398302 | 1.040604 |
| pitcher | denoiser_04 | rmse | 0.0982546805 | 0.0920245619 | 1.067701 |
| pitcher | denoiser_04 | cosine_distance | 0.00349922094 | 0.00245421045 | 1.425803 |
| pitcher | denoiser_04 | max_channel_relative_l2 | 0.109675662 | 0.106899686 | 1.025968 |
| pitcher | denoiser_04 | p99_channel_relative_l2 | 0.108422534 | 0.103680472 | 1.045737 |
| pitcher | scheduler_04 | max_absolute | 0.0636527538 | 0.0600346923 | 1.060266 |
| pitcher | denoiser_08 | cosine_distance | 0.00443650213 | 0.00425344925 | 1.043036 |
| pitcher | scheduler_08 | cosine_distance | 9.24792121e-05 | 8.8482445e-05 | 1.045170 |
| pitcher | scheduler_12 | cosine_distance | 0.00138251119 | 0.00136333071 | 1.014069 |
| pitcher | denoiser_15 | cosine_distance | 0.016184915 | 0.0160891471 | 1.005952 |
| pitcher | scheduler_15 | cosine_distance | 0.0106129183 | 0.010536717 | 1.007232 |
| pitcher | vae_decode | cosine_distance | 0.00392974572 | 0.00352766787 | 1.113978 |
| pitcher | final_image | cosine_distance | 0.000707325235 | 0.000635155339 | 1.113626 |
| repairs | text_encoder | max_channel_relative_l2 | 0.0962244756 | 0.0841292297 | 1.143770 |
| repairs | denoiser_04 | cosine_distance | 0.000651976827 | 0.000577861824 | 1.128257 |
| repairs | denoiser_08 | max_absolute | 2.50294805 | 2.36138046 | 1.059951 |
| repairs | denoiser_08 | rmse | 0.0695808634 | 0.0593700745 | 1.171985 |
| repairs | denoiser_08 | cosine_distance | 0.00169008451 | 0.000981828654 | 1.721364 |
| repairs | denoiser_08 | max_channel_relative_l2 | 0.0884198763 | 0.0767106066 | 1.152642 |
| repairs | denoiser_08 | p99_channel_relative_l2 | 0.0856159366 | 0.072158152 | 1.186504 |
| repairs | scheduler_08 | max_absolute | 0.185396671 | 0.163386464 | 1.134713 |
| repairs | scheduler_08 | cosine_distance | 3.03496026e-05 | 2.77921276e-05 | 1.092022 |
| repairs | denoiser_12 | rmse | 0.107498012 | 0.101668448 | 1.057339 |
| repairs | denoiser_12 | cosine_distance | 0.00437550077 | 0.00313189889 | 1.397076 |
| repairs | denoiser_12 | p99_channel_relative_l2 | 0.13950704 | 0.138000902 | 1.010914 |
| repairs | scheduler_12 | rmse | 0.0262053159 | 0.023868078 | 1.097923 |
| repairs | scheduler_12 | cosine_distance | 0.000606721669 | 0.000402604885 | 1.506990 |
| repairs | scheduler_12 | max_channel_relative_l2 | 0.0531922423 | 0.0504038504 | 1.055321 |
| repairs | scheduler_12 | p99_channel_relative_l2 | 0.0516201708 | 0.0484247781 | 1.065987 |
| repairs | denoiser_15 | cosine_distance | 0.0120495782 | 0.00965726172 | 1.247722 |
| repairs | denoiser_15 | p99_channel_relative_l2 | 0.204615007 | 0.201397988 | 1.015973 |
| repairs | scheduler_15 | max_absolute | 3.74909759 | 3.67689475 | 1.019637 |
| repairs | scheduler_15 | rmse | 0.107287316 | 0.102364095 | 1.048095 |
| repairs | scheduler_15 | cosine_distance | 0.00562275974 | 0.0040944762 | 1.373255 |
| repairs | vae_decode | rmse | 0.0391627978 | 0.038524146 | 1.016578 |
| repairs | vae_decode | cosine_distance | 0.00214557283 | 0.00166001779 | 1.292500 |
| repairs | final_image | rmse | 0.0195794582 | 0.0192602923 | 1.016571 |
| repairs | final_image | cosine_distance | 0.00178558896 | 0.00138584115 | 1.288451 |
| repairs | final_image | max_channel_relative_l2 | 0.0683636829 | 0.0649097428 | 1.053211 |
| repairs | final_image | p99_channel_relative_l2 | 0.0681587401 | 0.0647643288 | 1.052412 |
