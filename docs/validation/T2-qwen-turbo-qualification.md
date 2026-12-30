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

Candidate `87d59ab` ran against manifest SHA-256
`92bffa2e6117df9a6538494624a3fe600516a96237c26f9f6ff96bfd057b9730`.
The CPU evidence check passed. All 112 recorded Euler updates had zero
bit mismatches across primary, witness and available repeat passes.
The native reference has two passes.

Each finished Engine case produced all 95 proposed comparisons and
matched its own repeat bit for bit at every tensor boundary and in the
PNG. The table shows the larger allocator peak across the two runs.
Wall time includes both runs and the diagnostic replays.

| Case | Within proposal | Above proposal | MLX peak bytes | Plan bytes | Wall seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| pear | 53 | 42 | 15,154,431,007 | 33,256,567,672 | 25.41 |
| boat | 87 | 8 | 15,156,431,624 | 33,299,297,144 | 15.46 |
| pitcher | 92 | 3 | 15,252,080,796 | 35,777,082,232 | 117.18 |
| repairs | 50 | 45 | 15,337,854,411 | 35,883,250,552 | 104.24 |

The four logs contain 98 exceedances in 380 comparisons. Isolated
denoiser cosine distances to BF16 ranged from 6.36e-6 to 4.91e-5.
The isolated Euler updates had zero distance, and decoder cosine
distances ranged from 2.54e-13 to 1.37e-12. For repairs, the largest
distance relative to the reference baseline was cosine at
`denoiser_04`. The free run measured 8.94e-3 to the FP32 witness, or
8.26 times the BF16-to-FP32 baseline of 1.08e-3, against a proposed
limit of 1.35e-3. Claude observed that the bicycle in the Engine
image faces the opposite direction from both reference images.
The diagnosis and native Engine replay are pending.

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
  the native case from FP32.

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
systematic Engine discrepancy. The diagnosis remains pending.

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
