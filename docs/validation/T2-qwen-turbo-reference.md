# T2 · Qwen-Image-2.1-Turbo independent reference

GPU captures and numerical qualification are pending. The user approved closing
the gap left by [T1](T1-qwen-turbo.md) on 2026-12-30. This handoff covers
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
Whether the eight Turbo MPS updates follow Q1's MPS product rounding
remains to be checked on the actual captures. The comparison and summary
report element mismatch counts for that contract at each step.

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
    "$P" -u "$Q" --model turbo "$1" --case "$2" --out "$OUT" "${@:3}" \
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
report. [Verification strategy §§2 and 11](verification-strategy.md#11-order-of-long-reference-and-model-runs)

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
[README native setup](../../README.md#clone-and-build). The diagnostic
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
retry only the failed pass with its own lock and log. It rechecks the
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

Pending.

### Smoke and Engine visual cross-check

### Per-case timings, footprint and restart

### Repeat determinism and Euler replay

### Numerical distances and evidence hashes

Trained-weight execution, MPS causal control and rounding, visual
quality, native memory feasibility and the resulting Turbo ceilings
remain unverified. Any Engine trajectory qualification follows
independent review and the user decision on tolerances.
