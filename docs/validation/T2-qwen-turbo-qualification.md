# T2 · Qwen-Image-2.1-Turbo qualification replay

Requirements MOD-004, RUN-007, NFR-002 and AT-02. The
[independent reference handoff](T2-qwen-turbo-reference.md) records the
model pin, capture stack, five inputs and reference procedure.

## Method

The Turbo tests pin the reviewed manifest SHA-256 and read the complete
summary at `artifacts/t2-reference/qwen-image-2.1-turbo/`. The tracked
[tolerance fixture](tolerances-qwen-turbo.toml) binds the decision to that
manifest. Keep the captures private.

The weight-free CPU test checks each manifest entry's size and digest.
It verifies the prompt inputs, token IDs, validity, positions, packed
noise, schedule and model times. The BF16 primary, FP32 witness and each
available repeat must match their Euler updates bit for bit at all eight
steps. BF16 rounds the FP32 product before the sum and rounds the sum
to BF16. FP32 uses separate FP32 multiply and add. Repeat trajectory
tensors, completed tensors and PNGs must be byte-identical to the
primary. The native reference repeat is optional.

### Acceptance decision

The user set this Turbo-only rule on 2026-12-30 after seeing the results.
The five metrics are defined in the [verification strategy](verification-strategy.md#2-metrics-per-channel-each-relative-to-its-own-norm).
Each model-tier process runs one selected case.

- **A · FP32 trajectory.** Start from the witness text and noise. The
  Engine's FP32 trajectory must stay within 0.05 times the recorded
  BF16-to-FP32 distance at every stage and metric. A zero baseline
  requires zero distance. The gate checks 95 values per case.
- **B · Isolated BF16 stages.** Replay each stage from recorded primary
  inputs. The text encoder, eight denoisers, eight scheduler updates and
  decoder must stay within 1.25 times the recorded BF16-to-FP32 distance.
  This gate checks 90 values per case. The four capped exceptions below
  apply only to native `denoiser_01`. Anything above those caps fails
  and requires a new decision.
- **C · BF16 free trajectory.** Measure and report the full BF16 run
  against the witness and review the images visually. The `teacher`
  comparison at `final_image` reports the free-run image against BF16.
  These distances carry no pass/fail verdict. Repeat determinism remains
  a hard check. The four smaller cases repeat and require identical
  tensors and PNG bytes. Each run checks the measured MLX allocator
  peak against the memory plan.

| Native `denoiser_01` metric | Accepted observed cap | Ratio to BF16-to-FP32 baseline |
| --- | ---: | ---: |
| `max_absolute` | 3.2109375 | 2.66 |
| `cosine_distance` | 1.534378108815737e-3 | 1.32 |
| `max_channel_relative_l2` | 0.10677959610270629 | 1.47 |
| `p99_channel_relative_l2` | 0.10523451920295386 | 1.53 |

The decision removes the BF16 free-run pass/fail check under which
Turbo exceeded 128 of 475 historical proposed limits. The original
also exceeded those same ceilings in all eight one-ULP initial-noise
runs. Free-run distances remain recorded against the historical
proposal. [Original sensitivity results](T2-qwen-turbo-reference.md#measured-sensitivity-results)

The arithmetic source of the native step-1 BF16 offset remains open.
The FP32 trajectory and same-input step control cover that step in
FP32. Gate A takes its text from the witness, so only gate B exercises
and gates the Engine's text encoder.

## CPU evidence

From the checkout root with [native inputs prepared](engine-development.md#development-checks)
and the completed reference summary in place:

```sh
export RESUT_CPU_ONLY=1 CARGO_TARGET_DIR="$PWD/build/target-cpu"
mkdir -p build/empty-hub
export HF_HUB_CACHE="$PWD/build/empty-hub"
. ./tools/native/env.sh
lockf -k "${RESUT_GPU_LOCK:?set the shared GPU lock}" \
  cargo test --locked -p resut-qwen-image --test model t2_evidence -- --exact --ignored --nocapture
```

## Model tier on the reference Mac

Use the completed summary and the authorized Turbo snapshot in the
configured Hugging Face cache. Run each case under its own lock. Inspect
the logs and images before moving to the next case.

```sh
unset RESUT_CPU_ONLY RESUT_MEMORY_BUDGET_BYTES
export RESUT_GPU_TESTS=1 CARGO_TARGET_DIR="$PWD/build/target"
. ./tools/native/env.sh
mkdir -p build/t2
run_turbo_gates() {
  RESUT_QWEN_CASE="$1" lockf -k "${RESUT_GPU_LOCK:?}" /usr/bin/time -l \
    cargo test --locked --release --target aarch64-apple-darwin \
    -p resut-qwen-image --lib denoiser::sensitivity::t2_fp32_gate \
    -- --exact --ignored --nocapture >"build/t2/$1-gate-a.log" 2>&1 || return
  RESUT_QWEN_CASE="$1" lockf -k "${RESUT_GPU_LOCK:?}" /usr/bin/time -l \
    cargo test --locked --release --target aarch64-apple-darwin \
    -p resut-qwen-image --test model t2_reference \
    -- --exact --ignored --nocapture >"build/t2/$1-gate-b.log" 2>&1
}
run_turbo_gates pear
run_turbo_gates boat
run_turbo_gates pitcher
run_turbo_gates repairs
run_turbo_gates native
```

The final verdicts are `fp32_gate=PASS` and `isolated_bf16_gate=PASS`
when the respective checks pass. Both tests also check structural
invariants and allocator peaks. Record the external peak physical
footprint from `time -l` when available.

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

Run the weight-free evidence check first. Select one case with
`RESUT_QWEN_CASE` and one of `noise1` through `noise4` with
`RESUT_T2_VARIANT` for `denoiser::sensitivity::t2_sensitivity`.
SplitMix64 seeds 1 through 4 choose a move of −1, 0 or +1 BF16 ULP
per packed latent element. Each run uses the Engine's text and served
pipeline. It reports five metrics at all 19 stages against both
captures and writes `build/t2/sensitivity/<case>-<variant>.png`.

The table also preserves the historical text substitution and
full-weight FP32 controls. Gate A now provides the FP32 trajectory
replay for all five cases.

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
    lockf -k "${RESUT_GPU_LOCK:?}" /usr/bin/time -l \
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
unset RESUT_CPU_ONLY RESUT_MEMORY_BUDGET_BYTES
export RESUT_GPU_TESTS=1 CARGO_TARGET_DIR="$PWD/build/target"
. ./tools/native/env.sh
mkdir -p build/t2/step
RESUT_QWEN_CASE=native RESUT_T2_VARIANT=step-fp32 RESUT_T2_STEP=1 \
  lockf -k "${RESUT_GPU_LOCK:?}" /usr/bin/time -l \
  cargo test --locked --release --target aarch64-apple-darwin -p resut-qwen-image --lib \
  denoiser::sensitivity::t2_sensitivity -- --exact --ignored --nocapture \
  >build/t2/step/native-step-01-fp32.log 2>&1
```


### Full native FP32 trajectory result

The native blockwise FP32 run on `f578604` recorded 0 of 95 above the
historical proposal. The worst ratio to the recorded BF16-to-FP32
distance was 0.0029. The MLX allocator peaked at 20,338,845,016 bytes
against a 45,977,629,560-byte plan. Wall time was 643.79 seconds.

| Case | Worst FP32 ratio to recorded BF16-to-FP32 distance |
| --- | ---: |
| pear | 0.0003 |
| boat | 0.0025 |
| pitcher | 0.0009 |
| repairs | 0.0104 |
| native | 0.0029 |

The first GPU runs and the review replay gave the same ratios. Gate A uses the blockwise
path for all five cases, including native. The CPU miniature matches
the full-weight FP32 path bit for bit through the eight denoiser and
Euler boundaries. The FP32 prefix fits within the doubled text
allowance and is released with the transformer before decoder loading.
The native plan is 42.82 GiB under the 48 GiB ceiling.

### Review replay of the enforced gates

Claude replayed both gates on candidate `728cc89` on the reference Mac.

| Case | Gate A | Gate B | Capped exceptions | BF16 free run above historical proposal |
| --- | --- | --- | ---: | ---: |
| pear | 95 of 95 | 90 of 90 | 0 | 42 of 95 |
| boat | 95 of 95 | 90 of 90 | 0 | 8 of 95 |
| pitcher | 95 of 95 | 90 of 90 | 0 | 3 of 95 |
| repairs | 95 of 95 | 90 of 90 | 0 | 45 of 95 |
| native | 95 of 95 | 90 of 90 | 4 | 30 of 95 |

The exceptions are the four native `denoiser_01` values listed in the
decision, at exactly their caps. The four smaller cases repeated bit
for bit. In the visual review all five BF16 images match the original's
content and composition, except that the bicycle in repairs faces the
other way. Both show two lemons at native size where the prompt asks
for three. The CPU tier passed formatting, Clippy and 178 workspace
tests with no failures.
