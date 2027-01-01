# T2 · Qwen-Image-2.1-Turbo independent reference

GPU reference captures are complete. The user approved the Turbo-only
acceptance rule on 2026-12-30. The enforced gates passed
in review for all five cases. [Engine qualification](https://github.com/brampf/resut-engine/blob/swift-migration-evidence/docs/validation/T2-qwen-turbo-qualification.md)
The user approved closing
the gap left by [T1](https://github.com/brampf/resut-engine/blob/swift-migration-evidence/docs/validation/T1-qwen-turbo.md) on 2026-12-30. This handoff covers
MOD-004, RUN-007, NFR-002 and AT-02 for the Turbo checkpoint. Use the
[Turbo spec delta](../specs/qwen-image-2.1-turbo.md) and the
[Q1 reference](Q1-qwen-image-reference.md) for shared geometry and methods.

## Schedule and precision findings

The pinned model index supplies `sample_sigmas`. The oracle passes that
configuration to the installed Diffusers 0.43.0 pipeline and lets it run
its own scheduler. It passes no call-time sigmas, step count or guidance
override for captures. The pipeline computes a size-dependent shift
parameter, which the scheduler ignores with dynamic shifting disabled.
The fixed shift of 1 leaves the FP32 grid unchanged. Terminal stretching,
inversion, alternate sigma conversions and stochastic sampling are off.
The scheduler appends FP32 zero as the ninth sigma. It supplies eight
FP32 scheduler timesteps, each rounded from 1000 times the corresponding
FP32 sigma. The denoiser gets the timestep cast to the latent dtype,
divided by 1000 and rounded in that dtype. There is one conditioned
prediction per step with true CFG 1, no guidance embedding and the
default prefix cache. The first step fills the cache and subsequent
steps reuse it. [Diffusers pipeline configuration change](https://github.com/huggingface/diffusers/pull/14950)

**The observed grid, terminal, model times and disabled CFG agree with
the spec delta.** The Engine's fixed-eight acceptance rule is narrower
than the Diffusers API. With the saved grid, even a conflicting
`num_inference_steps` leaves the pipeline at eight. Explicit call-time
`sigmas` can override the saved grid in Diffusers. The oracle checks
the actual schedule against independent FP32 arithmetic and never
substitutes the spec's grid for the publisher's. The spec's BF16 Euler
rounding describes the MPS qualification target. The miniature CPU
scheduler rounds the scalar to BF16 before the product, as in Q1.
All eight Turbo MPS updates matched the Q1 MPS product-rounding
contract in the completed captures. The comparison and summary report
element mismatch counts for that contract at each step.

**The publisher's CUDA example decodes in BF16.** It loads the whole
pipeline in BF16 and the decode path casts the latents to the VAE dtype
before inverse normalization. T2 uses the spec delta's FP32 CPU decode,
with the Turbo VAE's original BF16 coefficients widened exactly.
Both T2 precisions use that decoder. Their decode and image distances
measure the propagation of different trajectories through the same
decoder, and cannot establish parity with the publisher's BF16 decode.
[Pinned publisher card](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/fc13ba1986fcb905854dc8de2f52eee395f49b5b/README.md)

## Pins, inputs and CPU checks

Use `Qwen/Qwen-Image-2.1-Turbo@fc13ba1986fcb905854dc8de2f52eee395f49b5b`
from the normal Hugging Face cache. All 18 required files matched their
recorded sizes and SHA-256 digests, totaling 32,451,624,677 bytes.
All VAE tensors were confirmed BF16 on disk. No model files were
downloaded. The [T1 license inventory](../provenance/license-inventory.md#t1--qwen-image-21-turbo)
covers research and evaluation use. Keep checkpoint weights, trained
outputs and raw evidence private.

Use CPython 3.12.16 on arm64 and the unchanged [Q1 wheel lock](../../tools/oracle/requirements-q1.txt).
The 52 pinned wheels include Diffusers 0.43.0, Transformers 5.27.1,
PyTorch 2.10.0 build 2 (revision `449b1768410104d3ed79d3bcfe4ba1d65c7f22c0`),
torchvision 0.25.0, Accelerate 1.16.0, Tokenizers 0.23.3,
Safetensors 0.8.0 and NumPy 2.5.5. Reused uv 0.14.0 and the Q1 wheel
cache. uv downloaded the matching CPython interpreter into the isolated
worktree environment. Hash-constrained offline sync and the package
consistency check passed.

| Case | Seed | Width × height | Rendered / retained text | Image tokens |
| --- | ---: | ---: | ---: | ---: |
| pear | 42 | 256 × 256 | 37 / 23 | 256 |
| boat | 8675309 | 320 × 256 | 38 / 24 | 320 |
| pitcher | 20261206 | 1024 × 1024 | 42 / 28 | 4096 |
| repairs | 8675309 | 1024 × 1024 | 177 / 163 | 4096 |
| native | 20261206 | 2048 × 2048 | 42 / 28 | 16384 |

The [Turbo input fixture](../../tests/fixtures/reference/qwen-image-2.1-turbo-inputs.json)
records the same literal prompts, IDs, validity, absolute positions,
14-token system drop, joint coordinate digests and BF16 noise digests
as Q1, plus the observed eight-step schedule and model times. Joint
position digests use contiguous little-endian int64 `[T+S,3]`, text
first. Noise digests use contiguous little-endian BF16 `[1,S,64]`.
Reuse the Q1 [pear](../../tests/fixtures/reference/qwen-image-2.1-pear.bf16)
and [boat](../../tests/fixtures/reference/qwen-image-2.1-boat.bf16)
files byte for byte. Draw the other cases from their recorded seeds.
The FP32 witness promotes each saved BF16 draw and uses its own trajectory.

- A zero-velocity CPU pipeline observer confirmed eight calls, a common
  grid at all five sizes, the terminal zero, and actual BF16 model
  times. Independent rendering and tokenization, coordinate-labelled
  rotary tables and direct seeded noise matched the pipeline. The fixture
  regenerated byte for byte.
- The Turbo miniature exercised two cases with BF16, repeat and FP32.
  It compared all eight Euler transitions against independent scalar
  CPU arithmetic, verified exact widening of the miniature VAE, and
  checked staged execution against ordinary pipeline execution. It ran
  the one-case comparison before the other case existed, and completed
  a decode from a saved trajectory. Every repeat distance was zero.
- The original base `verify` and `self-test` passed. Against the
  pre-change self-test, all 18 trajectory, final tensor and PNG files
  and the proposal were byte-identical. Case fixture records and all
  numerical metrics matched. The environment receipt records the new
  script hash. Use the original Q1 oracle commit to read frozen Q1
  evidence under its original receipt.

From the worktree root, provision the isolated environment if needed.
Supply an available uv 0.14.0 and a writable cache seeded with the Q1
wheels. The first command can provision CPython locally if it is absent.
If the interpreter is already cached, `uv --offline venv` also works.

```sh
export UV_CACHE_DIR="${Q1_CACHE:?set a writable research wheel cache}"
export UV_PYTHON_INSTALL_DIR="$PWD/build/oracle-q1/python"
export UV_PYTHON_BIN_DIR="$PWD/build/oracle-q1/bin"
uv venv --python 3.12.16 build/oracle-q1/env
uv --offline pip sync --python build/oracle-q1/env/bin/python --only-binary :all: --require-hashes tools/oracle/requirements-q1.txt
uv --offline pip check --python build/oracle-q1/env/bin/python
```

```sh
P=build/oracle-q1/env/bin/python
Q=tools/oracle/qwen_image_21.py
"$P" "$Q" verify
"$P" "$Q" self-test
"$P" "$Q" --model turbo verify
"$P" "$Q" --model turbo self-test
"$P" "$Q" --model turbo fixture
cmp build/t2-inputs/qwen-image-2.1-turbo-inputs.json tests/fixtures/reference/qwen-image-2.1-turbo-inputs.json
```

The oracle disables Hub network access and token discovery through the
normal token path, and disables MPS fallback. Each capture command
rechecks the local Turbo snapshot and fixture. The FP32 witness requires
a completed primary capture for that case.

## GPU handoff

Use the M5 Pro, 64 GB reference Mac. Keep the same worktree and environment
through all passes. Keep logs in a fresh private research directory.
From the root, set `T2_LOG` and the shared `RESUT_GPU_LOCK`, then use
these commands in one shell. Choose a new `OUT` for another attempt.

```sh
P=build/oracle-q1/env/bin/python
Q=tools/oracle/qwen_image_21.py
OUT=artifacts/t2-run-1
LOG="${T2_LOG:?set a fresh private research log directory}"
test ! -e "$OUT"
mkdir -p "$LOG"
t2_run() {
  lockf -k "${RESUT_GPU_LOCK:?set the shared GPU lock}" /usr/bin/time -l \
    env MallocLargeCache=0 "$P" -u "$Q" --model turbo "$1" --case "$2" --out "$OUT" "${@:3}" \
    >"$LOG/$2-$1${3:+-decode}.log" 2>&1
}
t2_compare() {
  "$P" "$Q" --model turbo compare --case "$1" --out "$OUT" >"$LOG/$1-compare.json"
}
t2_repeat_check() {
  for f in trajectory.safetensors tensors.safetensors image.png; do
    cmp "$OUT/qwen-image-2.1-turbo/bf16/$1/$f" "$OUT/qwen-image-2.1-turbo/repeat/$1/$f" || return 1
  done
}
```

Run the smoke lines one at a time. Review each console log and comparison
before proceeding. Open the BF16 and FP32 PNGs under
`$OUT/qwen-image-2.1-turbo/{bf16,fp32}/<case>/image.png`. For pear,
look for the green pear and plate. For boat, look for the red paper boat
and reflection. Compare all 19 stages with the five §2 metrics and
check the eight Euler mismatch counts. Stop for unexpected rounding,
a missing main subject, unexplained stage drift (for example text cosine
distance above about 0.05), memory pressure, failure or a missing time
report. [Verification strategy §§2 and 11](verification-strategy.md#6-order-of-long-runs)

```sh
t2_run bf16 pear
t2_run fp32 pear
t2_compare pear
t2_run bf16 boat
t2_run fp32 boat
t2_compare boat
```

Generate the Engine pear with the same prompt, seed and geometry before
pitcher. Use an existing Standard release build or prepare it with the
[README native setup](https://github.com/brampf/resut-engine/blob/swift-migration-evidence/README.md#clone-and-build). The diagnostic
driver builds the request from the checked-in fixture. Review the
`pear/result.png` under the printed run directory. The Engine's RNG
is independent, so this is a visual prompt-following check.

```sh
unset RESUT_CPU_ONLY RESUT_MEMORY_BUDGET_BYTES
. ./tools/native/env.sh
cargo build --locked --release --target aarch64-apple-darwin -p resut --bins
cp "$MLX_RS_METAL_PATH/mlx.metallib" build/target/aarch64-apple-darwin/release/
export RESUT_CANDIDATE_CLI="$PWD/build/target/aarch64-apple-darwin/release/resut"
export RESUT_GPU_TESTS=1
lockf -k "${RESUT_GPU_LOCK:?}" ruby -r ./tools/q4-support -e '
  pear = JSON.parse(File.read("tests/fixtures/reference/qwen-image-2.1-turbo-inputs.json")).fetch("cases").fetch("pear").fetch("inputs")
  request = Q4.request("256x256", turbo: true, prompt: pear.fetch("prompt"))
  request["seed"] = "%016x" % pear.fetch("seed")
  Q4::Run.new.serve { |run| run.generate("pear", request) }
'
```

Review each case before advancing. Check the first two repeats before
pitcher. For pitcher, look for the blue pitcher, three lemons and window
light. For repairs, check the two adults, apron, bell, coat, umbrella,
stools, clock, bicycle, cat and exact sign. Record scene omissions
separately from numerical drift, clipping, alpha behavior and seams.

```sh
t2_run repeat pear
t2_repeat_check pear
t2_run repeat boat
t2_repeat_check boat
t2_run bf16 pitcher
t2_run fp32 pitcher
t2_compare pitcher
t2_run repeat pitcher
t2_repeat_check pitcher
t2_run bf16 repairs
t2_run fp32 repairs
t2_compare repairs
t2_run repeat repairs
t2_repeat_check repairs
```

Run native after all smaller cases pass. Review the same pitcher subject
at 2048². Skip the native repeat because the four smaller repeats
cover determinism and Q1 observed two native decode stops at the 44 GiB
RSS guard. Record a reason if a native-specific anomaly warrants a repeat.

```sh
t2_run bf16 native
t2_run fp32 native
t2_compare native
```

If a native trajectory succeeded and only decode failed, inspect the
guard report and confirm `trajectory.json` and `trajectory.safetensors`
are present with no `run.json`. After investigating memory pressure,
retry only the failed pass with its own lock and log. The helper sets
`MallocLargeCache=0` before starting the process so its decoder inherits
it. Use the same setting for fresh captures. It rechecks the
environment and trajectory hash, then starts a fresh CPU decode using
the saved final sample. Keep the original failure log and leave the
guards as configured. If the trajectory failed, preserve that attempt
and use a new evidence root.

```sh
t2_run bf16 native --decode-only   # only if the BF16 decode failed
t2_run fp32 native --decode-only   # only if the FP32 decode failed
```

After the visual and numerical checks pass, summarize all finished cases.

```sh
/usr/bin/time -l "$P" "$Q" --model turbo summarize --out "$OUT" >"$LOG/summary.log" 2>&1
```

Each case has separate trajectory and decoder workers. The trajectory
stages the language blocks, uses Q1 attempt 2's explicit causal mask
and ramp control for MPS BF16, and keeps only one widened denoiser block
resident at a time in FP32. Both precisions use CPU rotary arithmetic
and query strips on MPS. CPU decode uses Q1's bounded convolution bands,
full spatial context and single-frame memory policy. Expect a 32 GiB
MPS allocator cap, a 44 GiB worker peak RSS stop and 48 GiB stage sample
caps. Audit each worker's measured peak physical footprint with
`/usr/bin/time -l`. Require every reported peak to be below 48 GiB.
A sampled RSS guard is distinct from a physical footprint measurement.

These are planning estimates extrapolated from corrected Q1 40-step
timings, eight updates, and comparable tensor shapes. Startup hash
checks, model staging and CPU decode do not scale with the step count.
Reserve 2 GiB for the isolated environment and wheel cache, and at
least 2 GiB for capture evidence and logs beyond the existing weights
and any Engine build. Disk estimates below combine both precisions and,
where used, a repeat. Native decode retains substantial full-resolution
feature maps even with bounded convolutions.

| Case | Wall allowance per BF16 or repeat | Per FP32 | Estimated peak per worker | Extra evidence allowance |
| --- | ---: | ---: | ---: | ---: |
| pear | 0.5–2 min | 0.5–3 min | 15–35 GiB | 25 MiB |
| boat | 0.5–2 min | 0.5–3 min | 15–35 GiB | 25 MiB |
| pitcher | 2–6 min | 3–10 min | 20–40 GiB | 200 MiB |
| repairs | 2–6 min | 3–10 min | 20–40 GiB | 200 MiB |
| native | 18–30 min | 25–55 min | 25–46 GiB | 600 MiB |
| native decode recovery, if needed | 1–3 min | 1–3 min | 35–46 GiB | within native allowance |
| comparison and summary | seconds to 2 min | | < 5 GiB | 20 MiB |

## Evidence and proposal

Per case, capture all 19 numerical boundaries: full retained text
conditioning, the eight per-step denoisers and eight scheduler outputs,
FP32 raw RGBA decode and normalized FP32 RGB. Preserve fixed inputs for
isolated replay, including the actual latent, conditioning, model time
and velocity at each step. The scheduler records the FP32 schedule and
time. Report maximum absolute error, RMSE, cosine distance, maximum
channel-relative L₂ and its 99th percentile as in Q1. Use RGB without
alpha compositing for the whole-request comparison.

Single-case `compare` prints metrics and the host Euler replay's
difference counts. It reads no other case and writes no proposal.
The final summary writes `fixtures.json`, `measurements.json`,
`proposal.json` and a relative-path SHA-256 `manifest.json` under
`$OUT/qwen-image-2.1-turbo/`. The proposal applies **1.25 ×** each
case, stage and metric's measured BF16-to-FP32 distance, following the
Q1 method. Repeat measurements are separate. If the native repeat was
skipped, its measurement has no repeat entry. Teacher-forced limits
and any Turbo tolerance freeze require a separate decision.

## GPU results

Claude ran the pinned oracle on the reference Mac. The smoke gate passed.
Pear and boat followed their prompts in both precisions. The early Engine
pear also followed the prompt. Its measured run took 5.12 s and the
daemon's reported peak physical footprint was 14.3 GiB. Its PNG SHA-256
was `d42cf1eec8b30c1f752a3dc17be3d59febe6cc3c37ee4c490f87bd6e65f0e483`.

Both 1024² pitcher images show the blue pitcher and three lemons, with
small background differences. Repairs reproduced the requested scene
except that the cat lies beside the left stool instead of beneath it.
At native 2048², both precisions show two lemons instead of three.

### Timing, footprint and native recovery

Wall times and peak physical footprints are from the trajectory and
decode workers' `time -l` reports. The timings exclude driver startup,
hash checks and time waiting for the lock. Each cell gives
trajectory / decode.

| Case | BF16 time (s) | BF16 peak (GiB) | FP32 time (s) | FP32 peak (GiB) | Repeat time (s) | Repeat peak (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pear | 18.25 / 5.98 | 18.67 / 2.49 | 33.65 / 5.94 | 7.75 / 2.49 | 17.47 / 6.29 | 18.67 / 2.49 |
| boat | 20.41 / 6.16 | 18.71 / 2.73 | 36.28 / 6.25 | 7.75 / 2.73 | 20.15 / 6.27 | 18.71 / 2.73 |
| pitcher | 154.86 / 24.28 | 20.22 / 14.20 | 242.53 / 23.43 | 8.29 / 14.20 | 155.38 / 24.45 | 20.21 / 14.20 |
| repairs | 157.92 / 24.82 | 20.21 / 14.20 | 245.91 / 23.59 | 8.26 / 14.20 | 157.25 / 25.12 | 20.22 / 14.20 |
| native | 1053.94 / 93.08 | 24.29 / 34.83 | 1427.16 / 132.41 | 15.09 / 26.39 | | |

The native FP32 trajectory ran once. Its first decode and the first
decode-only retry exited at the 44 GiB RSS guard after 57.00 s and
57.34 s. Their measured peak physical footprints were 44.04 and 44.52
GiB, distinct from the RSS used by the guard. With macOS
`MallocLargeCache=0`, a control decode of the saved native BF16
trajectory took 121.42 s and peaked at 26.39 GiB. The completed tensor
file and PNG were byte-identical to the original BF16 decode. The
subsequent attempt decoded the saved FP32 trajectory in 132.41 s at
26.39 GiB, as shown in the table. The script, precision and memory
guards were identical across attempts. Native repeat was skipped for
the reason in the runbook.

### Determinism and distances

All four smaller repeat trajectories, completed tensor files and PNGs
matched the primary bytes. All 380 repeat distances were zero.
Independent host replay found zero Euler element mismatches at every
step of every completed case and precision, including the four repeats.

The tables report BF16-to-FP32 distances before applying the 1.25
proposal multiplier. The evidence records all five metrics for every
one of the 19 stages in each case.

| Case | Text cosine distance | Denoiser 00 | Denoiser 07 | Euler 07 | RGBA decode | Final RGB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pear | 0.00369865 | 4.43268e-5 | 0.000224971 | 0.000122564 | 0.000147379 | 4.19151e-5 |
| boat | 0.00362533 | 3.12931e-5 | 0.00100706 | 0.000901138 | 0.00113701 | 0.000367978 |
| pitcher | 0.00327986 | 5.66471e-5 | 0.0103576 | 0.0119709 | 0.00580262 | 0.00263994 |
| repairs | 0.000793662 | 4.95101e-5 | 0.0043769 | 0.00336452 | 0.00582852 | 0.00447460 |
| native | 0.00327986 | 0.000143995 | 0.00140774 | 0.00134264 | 0.00217400 | 0.00124431 |

| Case | RGB max absolute | RGB RMSE | RGB max channel-relative L₂ | RGB P99 channel-relative L₂ |
| --- | ---: | ---: | ---: | ---: |
| pear | 0.393455 | 0.00773061 | 0.0119166 | 0.0118597 |
| boat | 0.534707 | 0.0166046 | 0.0332473 | 0.0332030 |
| pitcher | 0.778686 | 0.0429096 | 0.0942807 | 0.0937657 |
| repairs | 0.885977 | 0.0471976 | 0.0990677 | 0.0990190 |
| native | 0.742365 | 0.0266013 | 0.0631745 | 0.0628728 |

### Evidence identity

The read-only evidence is under `artifacts/t2-run-1/qwen-image-2.1-turbo/`.
All 76 manifest entries were rehashed and all 475 proposal values
matched exactly 1.25 times their corresponding measured distances.

| File | SHA-256 |
| --- | --- |
| `manifest.json` | `92bffa2e6117df9a6538494624a3fe600516a96237c26f9f6ff96bfd057b9730` |
| `measurements.json` | `325fafd73586a36756296214a68ac19bc6d12d2132ed890bad6efbc598071bc4` |
| `proposal.json` | `438ac66991a4e7c06d42b58ecca1d73ad2eb8c709f3dbf1613cdc6686616a54a` |
| `fixtures.json` | `951253bd0d79bf45bc3310836ee06e136aaaa78c280ae61e7ab15f6a1a7e5360` |
| `bf16/native/trajectory.safetensors` | `34e178b28d973fef509bf6e50604d42e2bb6adde9be7398217f9167b72f590ff` |
| `bf16/native/tensors.safetensors` | `6cd68f58a3aed424d833f770f118cb398411646bf8be9afad49c04c5a8d791fb` |
| `bf16/native/image.png` | `e51a488de6a83268d3d0065c084262325624eabc60e753bc51cf807a881cf447` |

## Initial-noise sensitivity diagnostic

Claude reported that the Engine's isolated denoiser cosine distances
to BF16 were about 4e-6 to 5e-5, isolated Euler updates were bit-exact,
and the isolated decoder cosine distance was about 1e-12. Against the
FP32 witness, Claude reported 98 of 380 free-run metric exceedances
(pear 42, boat 8, pitcher 3, repairs 45). In the Engine repairs image
the bicycle in the doorway faces the opposite direction from both
reference precisions. These Engine measurements are review findings.
The reference artifacts independently establish the BF16 and FP32
baselines.

Use the [separate diagnostic](../../tools/oracle/qwen_turbo_sensitivity.py)
with the pinned oracle from `a312e9f`. It keeps the original BF16
pipeline, schedule, dtype and latent layout. After the ordinary seeded
draw, a CPU generator selects an independent shift of −1, 0 or +1 for
each element. A shift moves to the adjacent representable BF16 value
in the chosen numerical direction. Seed zero leaves the entire draw
intact. The diagnostic validates the reference hashes, uses the original
worker guards, and sets `MallocLargeCache=0` for its decode workers.
It checks the captured draw against the intended one and independently
verifies its maximum ULP distance using the BF16 bit patterns.
The locked CPU miniature reproduced the original trajectory, completed
tensors and PNG byte for byte at seed zero. It also checked a nonzero
variant through decode and all 95 comparisons. A separate input check
confirmed that all eight planned draws regenerate within the one-ULP bound.

Each finished variant writes a PNG, tensor captures and `result.json`
under `artifacts/t2-sensitivity/<case>/seed-<seed>/`. The report includes
noise RMSE and cosine distance to the original draw, both distances for
each of the 95 stage metrics, their ratios to the unperturbed BF16-to-FP32
distance, and the number of variant-to-FP32 distances strictly above the
original proposal. A zero denominator yields a JSON null ratio. The
summary prints completed rows and creates no limits.

Run from the root using the prepared Q1 environment. Use a fresh
private log directory and run each variant separately. Pear comes
first. Inspect the first perturbed images and the stage reports before
running repairs.

```sh
P=build/oracle-q1/env/bin/python
S=tools/oracle/qwen_turbo_sensitivity.py
LOG="${T2_SENSITIVITY_LOG:?set a private research log directory}"
mkdir -p "$LOG"
lockf -k "${RESUT_GPU_LOCK:?}" "$P" "$S" self-test
t2_variant() {
  lockf -k "${RESUT_GPU_LOCK:?}" "$P" -u "$S" run --case "$1" --seed "$2" >"$LOG/$1-$2.log" 2>&1
}
t2_variant pear 1
t2_variant pear 2
t2_variant pear 3
t2_variant pear 4
t2_variant repairs 1
t2_variant repairs 2
t2_variant repairs 3
t2_variant repairs 4
"$P" "$S" summarize
```

The measured original BF16 driver commands took 41.43 s for pear and
198.55 s for repairs. Allow 45–75 s per pear variant and 3.5–5 min per
repairs variant, roughly 17–25 minutes total excluding lock waits.
These are estimates including the extra evidence checks. Reserve 0.5 GiB
for variants and logs. Review the separate worker footprint reports.

### Measured sensitivity results

All eight variants completed. The maximum initial-noise displacement
was one BF16 ULP in every variant. Each count was recomputed from
the individual FP32 distances and the original proposal. The PNG and
tensor hashes match each variant receipt.

| Case | Seed | Noise cosine distance | Noise RMSE | RGB cosine to BF16 | RGB cosine to FP32 | Above proposal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pear | 1 | 1.09430e-5 | 0.00463632 | 1.90296e-5 | 6.12853e-5 | 47/95 |
| pear | 2 | 1.07820e-5 | 0.00460205 | 3.26102e-5 | 4.82952e-5 | 36/95 |
| pear | 3 | 1.10635e-5 | 0.00466280 | 1.43447e-5 | 4.72190e-5 | 34/95 |
| pear | 4 | 1.10390e-5 | 0.00465654 | 1.79711e-5 | 8.40255e-5 | 62/95 |
| repairs | 1 | 1.10194e-5 | 0.00466690 | 0.00223775 | 0.00302820 | 13/95 |
| repairs | 2 | 1.10411e-5 | 0.00467170 | 0.00159662 | 0.00269642 | 9/95 |
| repairs | 3 | 1.10656e-5 | 0.00467674 | 0.00306508 | 0.00222658 | 11/95 |
| repairs | 4 | 1.10873e-5 | 0.00468137 | 0.00261942 | 0.00239137 | 10/95 |

The pinned reference exceeded its own proposed 1.25× free-run
ceilings after a one-ULP initial-noise change in every tested variant.
These ceilings were derived for identical input noise. Claude inspected
all four repairs variants and found that the bicycle kept its reference
direction. None reproduced the flip or the extent of the Engine's
repairs deviation, which exceeded 45 of 95 metrics. The cause of the
Engine difference remains open.

## Native denoiser step replay

Claude reported that the Engine's isolated native prediction at step
index 1 differs from the BF16 reference by cosine distance
`1.534e-3` and maximum absolute error `3.21`. Claude reported cosine
distances of about `5e-6` to `2e-5` at other native steps and
`3e-5` to `5e-5` at step 1 in the smaller cases. These are review
findings. The archived free-run native BF16-to-FP32 denoiser cosine
distance is `1.160913e-3` at step 1 and `8.660835e-4` at step 2.
In the free runs the denoiser inputs can already differ. The replay
compares evaluations of one recorded input and its nearest BF16 variants.

The [step replay](../../tools/oracle/qwen_turbo_step.py) reads the pinned
BF16 native trajectory under its verified manifest. It rebuilds the
conditioned prefix cache with the recorded step-zero input at the
chosen precision, using the original transformer's extract path.
It then runs the requested step in cached mode, with the original
query slicing and CPU rotary arithmetic. It does not encode the
prompt again, advance Euler or decode an image. Each run starts with
a fresh prefix cache. For the zero-based steps 1 and 2, run:

- **BF16 control.** The saved velocity must match the recorded BF16
  velocity bit for bit. If this fails, investigate replay fidelity
  before interpreting the other variants.
- **BF16 seeds 1–3.** Move only the selected step's recorded latent by
  one BF16 ULP at most per element. The prefix prefill, conditioning,
  time, slot mask and geometry use the original recorded values.
- **FP32 on the BF16 input.** Widen the original weights and each
  recorded BF16 floating-point input exactly, including the rounded
  model time and conditioning. Rebuild the prefix in FP32 and retain
  FP32 output. This supplies a higher-precision target for the fixed
  BF16 inputs.

The locked CPU miniature reproduced recorded velocity bytes at
indices 0, 1 and 2. It also checked the perturbed and FP32 replay paths
and verified the ranking and elimination on a synthetic localized
error. A native-shape synthetic Engine export exercised all 15 pair
comparisons and located the injected token at row 1, column 1.
Native MPS equality remains to be demonstrated.

Each variant writes `velocity.safetensors` and a receipt under
`artifacts/t2-step/step-<index>/<variant>/`. The output file has
one tensor named `velocity`. The compare command covers all pairs.
Optionally pass an external safetensors file with exactly one finite
BF16 tensor named `velocity`, shape `[1,16384,64]`. Each comparison
gives the five metrics with the denominator taken from the named
target. It ranks image tokens by their sum of squared channel errors
and reports the shares in the top 1, 10, 100 and 1000 tokens. The
ordered list gives their zero-based 128×128 latent rows and columns.
The five metrics are recomputed after removing each listed prefix
of ranked tokens from both tensors.

### Native replay commands

Run from the root with the prepared Q1 environment. Use the same
reference stack and a fresh private log directory. Review the
unperturbed replay and worker footprints before continuing per step.

```sh
P=build/oracle-q1/env/bin/python
S=tools/oracle/qwen_turbo_step.py
LOG="${T2_STEP_LOG:?set a private research log directory}"
mkdir -p "$LOG"
lockf -k "${RESUT_GPU_LOCK:?}" "$P" "$S" self-test
t2_step() {
  lockf -k "${RESUT_GPU_LOCK:?}" /usr/bin/time -l "$P" -u "$S" replay \
    --step "$1" --variant "$2" >"$LOG/step-$1-$2.log" 2>&1
}
t2_step 1 bf16
t2_step 1 seed-1
t2_step 1 seed-2
t2_step 1 seed-3
t2_step 1 fp32
t2_step 2 bf16
t2_step 2 seed-1
t2_step 2 seed-2
t2_step 2 seed-3
t2_step 2 fp32
lockf -k "${RESUT_GPU_LOCK:?}" "$P" "$S" compare --step 1 >"$LOG/step-1-compare.json"
lockf -k "${RESUT_GPU_LOCK:?}" "$P" "$S" compare --step 2 >"$LOG/step-2-compare.json"
```

With matching Engine exports, include them in separate reports:

```sh
lockf -k "${RESUT_GPU_LOCK:?}" "$P" "$S" compare --step 1 --engine "${T2_ENGINE_STEP1:?}" >"$LOG/step-1-engine.json"
lockf -k "${RESUT_GPU_LOCK:?}" "$P" "$S" compare --step 2 --engine "${T2_ENGINE_STEP2:?}" >"$LOG/step-2-engine.json"
```

The original native logs took 271.23 s in BF16 and 364.57 s in FP32
through their first two forwards, including text and model setup.
Each replay runs two forwards and rechecks the snapshot. Allow
4.5–6.5 minutes per BF16 variant and 6–8 minutes per FP32 variant,
roughly **50–70 minutes** total, excluding lock waits. Allow up to
a minute per comparison and 40 MiB for all velocities and receipts.
The original native trajectory footprints were 24.29 GiB BF16 and
15.09 GiB FP32. Audit the replay footprint separately with the
original 32 GiB allocator cap, 44 GiB peak RSS guard and 48 GiB stage
sample cap. Require the measured worker physical footprint below
48 GiB.

### Native step 1 results

Pending.

### Native step 2 control results

Pending.

### Engine velocity comparison

Pending. Compare the selected step with the step 2 control, then
check whether the Engine's distance and spatial error concentration
fall within the tested reference variation. These trials test one
perturbation family. Their outcome alone cannot establish or rule
out an Engine defect.
