# T2 · Qwen-Image-2.1-Turbo qualification replay

Requirements MOD-004, RUN-007, NFR-002 and AT-02. The
[independent reference handoff](T2-qwen-turbo-reference.md) records the
model pin, capture stack, five inputs and reference procedure.

## Method

The Turbo replay uses the completed summary at
`artifacts/t2-reference/qwen-image-2.1-turbo/`. Obtain the expected SHA-256
of `manifest.json` from the reviewed reference handoff and export it as
`RESUT_T2_MANIFEST_SHA256`. The tests require the expected digest and all
four summary files. Keep the captures private.

The weight-free CPU test checks each manifest entry's size and digest.
It verifies the prompt inputs, token IDs, validity, positions, packed
noise, schedule and model times. The BF16 primary, FP32 witness and each
available repeat must match their Euler updates bit for bit at all eight
steps. BF16 rounds the FP32 product before the sum and rounds the sum
to BF16. FP32 uses separate FP32 multiply and add. Repeat trajectory
tensors, completed tensors and PNGs must be byte-identical to the
primary. The native reference repeat is optional.

Each model-tier process runs one case with the authorized pinned
Turbo checkpoint. It first replays recorded primary inputs for
diagnostic comparisons. It then runs the full Engine pipeline from
the realized BF16 noise and compares to the FP32 witness at all 19 stages.
The five metrics from the [verification strategy](verification-strategy.md#2-metrics-per-channel-each-relative-to-its-own-norm)
give 95 proposed comparisons per case. The four smaller cases repeat the
Engine run and require identical tensors and PNG bytes. Each run checks
the measured MLX allocator peak against the Turbo memory plan. Record the
external peak physical footprint from `time -l` alongside it.

Each trajectory line reports `PASS` or `EXCEEDS` against `proposal.json`.
The final line counts both outcomes and prints `qualification=pending`.
A successful test exit confirms that the comparisons ran and the
structural checks passed. Review every exceedance under
[§§4–5](verification-strategy.md#4-release-blockers) before any freeze.
Qualification requires a separate user decision on the limits and the
manifest pin.

## CPU evidence

From the checkout root with [native inputs prepared](engine-development.md#development-checks)
and the completed reference summary in place:

```sh
: "${RESUT_T2_MANIFEST_SHA256:?set the reviewed Turbo manifest digest}"
export RESUT_T2_MANIFEST_SHA256
export RESUT_CPU_ONLY=1 CARGO_TARGET_DIR="$PWD/build/target-cpu"
mkdir -p build/empty-hub
export HF_HUB_CACHE="$PWD/build/empty-hub"
. ./tools/native/env.sh
lockf -k "${RESUT_GPU_LOCK:?set the shared GPU lock}" \
  cargo test --locked -p resut-qwen-image --test model t2_evidence -- --exact --ignored --nocapture
```

## Model tier on the reference Mac

Use a fresh shell with the completed summary, its expected digest, the
authorized full Turbo snapshot in the configured Hugging Face cache and
the shared GPU lock. Prepare the separate Metal build under the shared lock. Run each case on its own and check its log and image before
starting the next one.

```sh
: "${RESUT_T2_MANIFEST_SHA256:?set the reviewed Turbo manifest digest}"
export RESUT_T2_MANIFEST_SHA256
: "${RESUT_GPU_LOCK:?set the shared GPU lock}"
unset RESUT_CPU_ONLY RESUT_MEMORY_BUDGET_BYTES
export RESUT_GPU_TESTS=1 CARGO_TARGET_DIR="$PWD/build/target"
. ./tools/native/env.sh
mkdir -p build/t2
lockf -k "${RESUT_GPU_LOCK:?}" \
  cargo test --locked --release --target aarch64-apple-darwin -p resut-qwen-image --test model --no-run

run_turbo_case() {
  RESUT_QWEN_CASE="$1" lockf -k "${RESUT_GPU_LOCK:?}" /usr/bin/time -l \
    cargo test --locked --release --target aarch64-apple-darwin \
    -p resut-qwen-image --test model t2_reference -- --exact --ignored --nocapture \
    >"build/t2/$1.log" 2>&1
}

run_turbo_case pear
run_turbo_case boat
run_turbo_case pitcher
run_turbo_case repairs
run_turbo_case native
```

Start with pear and boat and compare each `build/t2/<case>.png` with
both captured PNGs in `{bf16,fp32}/<case>/image.png` under the evidence
root. Check the subjects and scene details in the
[reference review instructions](T2-qwen-turbo-reference.md#gpu-handoff).
Investigate structural failures, missing subjects or unexpected drift
before advancing. Run native after reviewing all four smaller cases.
Retain each log and record the Engine commit, manifest digest, platform
versions, numerical counts, visual observations and memory usage.

## Reference replay results

The first four Engine cases ran for candidate `87d59ab`. The follow-up
review of `362c405` supplies the native and sensitivity results. The
runs used manifest SHA-256
`92bffa2e6117df9a6538494624a3fe600516a96237c26f9f6ff96bfd057b9730`.
The CPU evidence check passed. All 112 recorded Euler updates had zero
bit mismatches across primary, witness and available repeat passes.
The native reference has two passes.

Each Engine case produced all 95 proposed comparisons. The four smaller
cases matched their repeats bit for bit at every tensor boundary and in
the PNG. Native ran once. The table shows the largest recorded allocator
peak and wall time for the test invocation, including diagnostic replay.

| Case | Within proposal | Above proposal | MLX peak bytes | Plan bytes | Wall seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| pear | 53 | 42 | 15,154,431,007 | 33,256,567,672 | 25.41 |
| boat | 87 | 8 | 15,156,431,624 | 33,299,297,144 | 15.46 |
| pitcher | 92 | 3 | 15,252,080,796 | 35,777,082,232 | 117.18 |
| repairs | 50 | 45 | 15,337,854,411 | 35,883,250,552 | 104.24 |
| native | 65 | 30 | 17,207,497,890 | 43,830,145,912 | 358.28 |
| **Total** | **347** | **128** | | | |

Across the five cases, 347 of 475 comparisons were within the proposal.
For the four smaller cases, isolated denoiser cosine distances to BF16
ranged from 6.36e-6 to 4.91e-5.
The isolated Euler updates had zero distance, and decoder cosine
distances ranged from 2.54e-13 to 1.37e-12. For repairs, the largest
distance relative to the reference baseline was cosine at
`denoiser_04`. The free run measured 8.94e-3 to the FP32 witness, or
8.26 times the BF16-to-FP32 baseline of 1.08e-3, against a proposed
limit of 1.35e-3. Claude observed that the bicycle in the Engine
image faces the opposite direction from both reference images.
At native size, isolated step index 1 had cosine distance 1.534e-3
and maximum absolute error 3.2109375 against the BF16 primary. The
other native steps had cosine distances from 5.28e-6 to 2.04e-5 and
maximum absolute errors at most 0.28125. The single-step probe below
addresses this anomaly.

### Workspace test review

Claude reran the CPU workspace suite outside the sandbox. The first
run stopped at
`flux3_buffered_decoder_survives_chmod_and_deletion_after_isolation`
with `shared file changed while loading`. Claude reported five passes
in five isolated reruns. The next full suite recorded 165 passed,
zero failed and 38 ignored. The model-store code and test match main.

## Sensitivity diagnostics

Each test process runs one case and one control selected by
`RESUT_T2_VARIANT`. Run the weight-free evidence check first.

- `text` uses the recorded primary BF16 text and noise with the served
  BF16 denoiser, scheduler and decoder.
- `noise1` through `noise4` use the Engine's own text and the served
  pipeline. SplitMix64 seeds 1 through 4 choose a move of −1, 0 or +1
  BF16 ULP per packed element of the recorded noise.
- `fp32` starts with the witness text and FP32 noise. It reuses Q3's
  widened denoiser path with the Engine's prefix cache and 512-query
  strips, evaluates eight FP32 Euler updates and unpacks the final
  sample directly in FP32 before using the served FP32 decoder. Its
  plan charges both denoiser weight copies and twice the per-pixel
  and text allowances, using the larger of that plan and the
  served plan. The FP32 plans are 42.14 GiB for pear and 47.03 GiB
  for repairs. A plan above 48 GiB stops the control. This excludes
  the native case from FP32. Since the text is supplied by the
  witness, the FP32 control does not exercise the Engine text encoder.

Each run reports five metrics at all 19 stages against both captures.
The ratios use the stage and metric's measured BF16-to-FP32 distance
as their denominator. A zero denominator yields `undefined` for zero
distance and `inf` for positive distance. The exceedance count uses
the FP32-target comparisons and the existing proposal. Each image
goes to `build/t2/sensitivity/<case>-<variant>.png`.

Compare the text control with the original free run to assess the
effect of text conditioning. The four noise controls sample how
single-ULP input changes propagate. Compare the FP32 control with the
witness across all stages and inspect the first large discrepancy.
The controls help distinguish sensitivity to perturbations from a
systematic Engine discrepancy.

From the checkout root on the reference Mac, use the authorized
Turbo cache and completed summary. Review the pear runs before starting repairs.

```sh
export RESUT_T2_MANIFEST_SHA256=92bffa2e6117df9a6538494624a3fe600516a96237c26f9f6ff96bfd057b9730
unset RESUT_CPU_ONLY RESUT_MEMORY_BUDGET_BYTES
export RESUT_GPU_TESTS=1 CARGO_TARGET_DIR="$PWD/build/target"
. ./tools/native/env.sh
mkdir -p build/t2/sensitivity
lockf -k ../../logs/gpu.lock cargo test --locked --release --target aarch64-apple-darwin \
  -p resut-qwen-image --lib --no-run

run_t2_control() {
  RESUT_QWEN_CASE="$1" RESUT_T2_VARIANT="$2" lockf -k ../../logs/gpu.lock /usr/bin/time -l \
    cargo test --locked --release --target aarch64-apple-darwin -p resut-qwen-image --lib \
    denoiser::sensitivity::t2_sensitivity -- --exact --ignored --nocapture \
    >"build/t2/sensitivity/$1-$2.log" 2>&1
}

for control in text noise1 noise2 noise3 noise4 fp32; do
  run_t2_control pear "$control" || break
done
# Review the pear logs and images before starting repairs.
for control in text noise1 noise2 noise3 noise4 fp32; do
  run_t2_control repairs "$control" || break
done
```

### Sensitivity results

Counts above the proposal out of 95 FP32-target comparisons per run.
Cosine maxima are taken over all 19 stages of the FP32 control.

| Case | FP32 | Text | Noise 1 | Noise 2 | Noise 3 | Noise 4 | FP32 max cosine to witness |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pear | 0 | 0 | 65 | 76 | 60 | 70 | 3.92e-12 |
| boat | 0 | — | — | — | — | — | 5.24e-9 |
| pitcher | 0 | — | — | — | — | — | 2.08e-11 |
| repairs | 0 | 0 | 25 | 13 | 11 | 11 | 5.75e-9 |

Claude inspected the repairs crops. The bicycle faces the reference
direction in all six control images. Only the original Engine free
run flips it. The controls show that replacing the text or perturbing
the initial latent can change the outcome. The near-witness FP32
results cover denoising through final RGB with witness conditioning.
The cause of the native BF16 step anomaly remains open.

## Single-step BF16 probe

Set `RESUT_T2_VARIANT=step` and `RESUT_T2_STEP` to a zero-based index
from 0 to 7. The test reuses the recorded primary caption, model time
and latent for that step. It runs the served BF16 prediction, three
predictions after the one-ULP latent perturbation with seeds 1–3,
and one unperturbed prediction with 128-query strips (served size
512). Every prediction is compared to the primary velocity and to
each earlier prediction using the five metrics. The alternate strip
size tests whether the difference depends on image query chunking.

For each prediction versus the primary, the probe sums squared error
over the 64 features of each packed image token. It reports the
cumulative share for the top 1, 10, 100 and 1000 tokens, or all available
tokens if fewer, with zero-based row and column of the cutoff token.
The unperturbed prediction writes one BF16 tensor named `velocity` to
`build/t2/step/<case>-step-<index>.safetensors`. The adjacent
`-errors.tsv` lists up to 1000 ranked coordinates and their squared
errors.

Use the same native setup, digest, cache and locked Metal build as for
the sensitivity runs. Run each step in its own process under the
shared lock.

```sh
mkdir -p build/t2/step
run_t2_step() {
  RESUT_QWEN_CASE=native RESUT_T2_VARIANT=step RESUT_T2_STEP="$1" \
    lockf -k ../../logs/gpu.lock /usr/bin/time -l \
    cargo test --locked --release --target aarch64-apple-darwin -p resut-qwen-image --lib \
    denoiser::sensitivity::t2_sensitivity -- --exact --ignored --nocapture \
    >"build/t2/step/native-step-0$1.log" 2>&1
}

run_t2_step 1
run_t2_step 2
```

### Native BF16 probe results

Native step 1 used the same recorded BF16 inputs for the Engine and
original controls. The Engine logs give these cosine distances.

| Engine prediction | To original BF16 | To Engine served |
| --- | ---: | ---: |
| Served | 1.534e-3 | 0 |
| Seed 1 | 9.394e-4 | 1.268e-4 |
| Seed 2 | 1.354e-3 | 4.294e-5 |
| Seed 3 | 4.175e-3 | 7.572e-4 |
| 128-query strips | 1.534e-3 | 0 |

All five metrics were zero between the two strip sizes. The top 1000
of 16,384 tokens carried 94.57% of the served squared error. The main
concentration was around rows 82–110 and columns 24–52. The control
at native step 2 gave a served cosine distance of 8.762e-6 to the
original BF16.

The original-side follow-up reported cosine distances of 4.9e-5,
8.7e-5 and 3.0e-4 for its seeds 1–3 against its unperturbed BF16
prediction, and 7.8e-5 for its FP32 prediction against BF16. It also
reported 1.48e-3 between the served Engine BF16 and original FP32
predictions. The original perturbations concentrated in the same
region. Each Engine BF16 prediction was farther from the original
BF16 than any of the original variants. A systematic Engine
difference remains possible.

### Native FP32 step control

Set `RESUT_T2_VARIANT=step-fp32`. The control rebuilds the step-0
prefix using the exactly promoted primary BF16 caption and verifies
that the selected step recorded the same caption. It predicts one
step with the exactly promoted BF16 latent and model time. It keeps
the 512-query strips and uses the Engine's FP32 kernel path.

The estimate at native size is 39,880,516,608 bytes (37.14 GiB). It
includes the full BF16 transformer (14,230,249,472 bytes) and one
widened group (at most 872,416,256 bytes), released before the next
group. The remainder covers twice the regular activation and text
allowances, the fixed reserve and cache, and 1 GiB for captured
inputs and host reporting. The 48 GiB ceiling and peak check apply.
Both native runs on candidate `00de51d` peaked at 20,249,866,400 bytes
against that plan.

| Native step | Cosine distance to original FP32 | RMSE | Maximum absolute error | Wall seconds |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1.99e-11 | 1.03e-5 | 7.76e-4 | 81.94 |
| 2 | 3.12e-12 | 3.78e-6 | 5.12e-4 | 80.87 |

The Engine calculation agrees with the original in FP32 on the same
recorded inputs at native steps 1 and 2. That agreement identifies
the step-1 BF16 discrepancy as a precision effect. At step 2 the
served Engine BF16 cosine distance to original BF16 is 8.76e-6,
while the original-side report gives 1.47e-5 to 1.60e-5 for its
one-ULP variants.

At step 1 the served Engine BF16 result is about 19 times farther
from the original FP32 result than the original BF16 result is
(1.48e-3 versus 7.8e-5 in cosine distance). The squared error is
concentrated in one image region. All four Engine BF16 samples lie
outside the cosine-distance range of the three original variants
relative to the original BF16 result. The arithmetic source of
that BF16 offset remains open.

The output `build/t2/step/native-step-01-fp32.safetensors` contains
one F32 tensor named `velocity`. The test reports the five metrics
and ranked token error against the BF16 primary. To also compare
against an original FP32 prediction on the same promoted inputs,
export `RESUT_T2_ORIGINAL_FP32_VELOCITY` to a private safetensors file
containing one F32 `velocity` tensor of shape `[1, 16384, 64]`.
Use a file for the selected step.

```sh
export RESUT_T2_MANIFEST_SHA256=92bffa2e6117df9a6538494624a3fe600516a96237c26f9f6ff96bfd057b9730
unset RESUT_CPU_ONLY RESUT_MEMORY_BUDGET_BYTES
export RESUT_GPU_TESTS=1 CARGO_TARGET_DIR="$PWD/build/target"
. ./tools/native/env.sh
mkdir -p build/t2/step
RESUT_QWEN_CASE=native RESUT_T2_VARIANT=step-fp32 RESUT_T2_STEP=1 \
  lockf -k ../../logs/gpu.lock /usr/bin/time -l \
  cargo test --locked --release --target aarch64-apple-darwin -p resut-qwen-image --lib \
  denoiser::sensitivity::t2_sensitivity -- --exact --ignored --nocapture \
  >build/t2/step/native-step-01-fp32.log 2>&1
```


### Full native FP32 trajectory control

Set `RESUT_T2_VARIANT=fp32-blockwise` for the witness text and initial
noise, eight FP32 denoiser and Euler updates, and FP32 decode. The
control prepares the FP32 text prefix once and reuses it across the
eight steps. The transformer keeps BF16 weights and widens one group
at a time. The transformer and prefix are released before decoder
loading. The existing sensitivity report compares all 19 stages to
the witness, records the existing proposal comparisons, and writes
`build/t2/sensitivity/native-fp32-blockwise.png`.

The native plan is 45,977,629,560 bytes (42.82 GiB) under the 48 GiB
ceiling. It takes the larger of the blockwise transformer plan and
the conservative served decode allowance, with 2 GiB total reserved
in each phase for captures and host reporting. The FP32 prefix fits
within the doubled text allowance. Allow roughly 8–14 minutes on the
reference host. This estimate uses the roughly 81-second native
single-step invocations, with one shared prefix and transformer load
for the trajectory and one final decode. Runtime and peak memory are
pending for the full native run.

```sh
export RESUT_T2_MANIFEST_SHA256=92bffa2e6117df9a6538494624a3fe600516a96237c26f9f6ff96bfd057b9730
unset RESUT_CPU_ONLY RESUT_MEMORY_BUDGET_BYTES
export RESUT_GPU_TESTS=1 CARGO_TARGET_DIR="$PWD/build/target"
. ./tools/native/env.sh
mkdir -p build/t2/sensitivity
RESUT_QWEN_CASE=native RESUT_T2_VARIANT=fp32-blockwise \
  lockf -k ../../logs/gpu.lock /usr/bin/time -l \
  cargo test --locked --release --target aarch64-apple-darwin -p resut-qwen-image --lib \
  denoiser::sensitivity::t2_sensitivity -- --exact --ignored --nocapture \
  >build/t2/sensitivity/native-fp32-blockwise.log 2>&1
```
