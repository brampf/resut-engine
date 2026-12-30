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
cargo test --locked -p resut-qwen-image --test model t2_evidence -- --exact --ignored --nocapture
```

## Model tier on the reference Mac

Use a fresh shell with the completed summary, its expected digest, the
authorized full Turbo snapshot in the configured Hugging Face cache and
the shared GPU lock. Prepare the separate Metal build before taking the
lock. Run each case on its own and check its log and image before
starting the next one.

```sh
: "${RESUT_T2_MANIFEST_SHA256:?set the reviewed Turbo manifest digest}"
export RESUT_T2_MANIFEST_SHA256
: "${RESUT_GPU_LOCK:?set the shared GPU lock}"
unset RESUT_CPU_ONLY RESUT_MEMORY_BUDGET_BYTES
export RESUT_GPU_TESTS=1 CARGO_TARGET_DIR="$PWD/build/target"
. ./tools/native/env.sh
mkdir -p build/t2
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

## Results

Pending reviewed reference evidence and model-tier runs.
