# P6 · Accelerated FLUX 3 products

[ADR 0034](../adr/0034-flux3-accelerated-products.md) records the
decision on 2026-12-29. The base is `90b6360`. Relevant requirements
are MOD-004, RUN-007, OPT-002, OBS-006 and REL-005.

## Decision evidence

At 1024×1024 and 16 steps the diagnostic setting took approximately 3.4 s
per step and 60 s per image, compared with 8.2 s and 136 s for exact
products. Both paths peaked at 19.4 GiB in MLX. The earlier
[N4 product path comparison](N4-flux3-inference.md#product-path-comparison)
passed all 260 frozen trajectory limits with acceleration enabled. Its worst
ratio was 0.32988795. The diagnostic build kept FLUX.2 Klein and Z-Image PNGs
byte-identical for two prompts each at 1024×1024. Qwen-Image-2.1 changed by
up to 8 of 255 per channel without a speed gain. These observations preceded P6.

## Evaluation and job ownership

`crates/daemon/src/runtime/mod.rs` spawns one generation worker. It owns
residents and calls `Resident::generate` synchronously, then finalizes the
job before dispatching another. IPC threads handle admission, status and
cancellation. Prompt admission reads a tokenizer. Packed conversion is a
separate CLI invocation.

`crates/flux3/src/service.rs` enters the guard after CPU tokenization and
the first checkpoint. The guard creates the same kind of fresh Metal
stream as the previous `with_device` scope. In `crates/flux3/src/lib.rs`,
caption features, each denoiser prediction and sampler update, and the raw
decoder output are evaluated before their corresponding boundary callbacks.
`crates/model-mlx/src/qwen3.rs`, `crates/flux3/src/denoiser.rs` and
`crates/model-mlx/src/vae.rs` also evaluate intermediate stages.
`crates/model-mlx/src/service.rs` makes the final pixels contiguous and
evaluates them before encoding PNG bytes. No tensor leaves the service scope.

MLX's synchronous evaluation waits for its result. On a native evaluation
error, the pinned MLX evaluator flushes touched streams before propagating
the exception. On success, errors, cancelled or expired checkpoints, and
panic, the FLUX 3 closure drops any remaining lazy graphs and the guard in
`crates/model-mlx/src/precision.rs` synchronizes its stream before
restoring exact products. If synchronization reports failure, the process
aborts because it cannot confirm the handoff is safe.

## Implementer checks

- Locked native setup fetched and verified the archives and applied the
  pinned patch. The CMake caches selected that MLX input with Metal off for
  the CPU target and on for the release target.
- Formatting and six all-target Clippy checks passed with warnings
  denied. These covered both workspace configurations and the Minimal,
  Standard, Observable and Research package configurations.
- Headless workspace tests passed with default features (148 passed)
  and without default features (146 passed). Each suite skipped 40 opt-in
  tests. The guard test also passed with an inherited `MLX_ENABLE_TF32=1`.
- Both schema exports matched all 22 checked-in JSON documents.
- A fresh Metal target built the Standard release of `resut` and
  `resutd` using `cargo build --locked --release -p resut --bins`.
  The release CLI identified the uncommitted candidate as dirty.
- Metal `--no-run` builds linked the product probe, FLUX 3 replay,
  daemon integration tests and both Qwen test targets. The matching
  `mlx.metallib` is staged alongside the release and test binaries.
- GPU verification is independent. The implementer did not execute Metal
  tests. The N1 replay captures were absent from the implementation worktree.

## Claude GPU results

29 December 2026, reference M5 Pro with 64 GB. Independent review of code
and tests found no blocking defect. All checks below passed.

| Check | Result |
| --- | --- |
| FP32 product probe | Bits change only in the accelerated scope, return afterwards. BF16 unchanged. |
| Qwen, FLUX 3, Qwen in one daemon, 256² | First and last Qwen PNG byte-identical |
| Frozen FLUX 3 replay, accelerated | 260 of 260 within limits, worst ratio 0.32988795 (repairs, final image) |
| Frozen FLUX 3 replay, exact | 260 of 260 within limits, worst ratio 0.00113667 |
| Public multi-model daemon acceptance | Passed |
| Qwen step-zero controls and Q1 replay, pear | Passed |

The replay covers sizes through 1024². Larger sizes have no numerical
reference. They were compared by eye with exact images from the same
request. These pairs, and the eight at 1024², used the diagnostic build
with acceleration enabled for the whole process, before the scoped candidate.

| Size and scene | Accelerated run | Mean difference of 255 | Observation |
| --- | ---: | ---: | --- |
| 1920×1088 repairs | 144 s | 0.34 | Same composition and text |
| 2048×2048 pitcher | 373 s | 0.55 | No visible quality difference |
| 2560×1440 cyclists, seed 42 | 305 s | 2.70 | Left chainring clear in exact, small and muddled in accelerated |
| 2560×1440 cyclists, second seed | 295 s, exact 674 s | 0.34 | No visible quality difference |
| 2560×1440 repairs | 313 s, exact 691 s | 0.58 | Small changes to the bicycle, neither better |

One of three pairs at 2560×1440 therefore lost a fine detail. This sample
is too small to exclude a systematic effect at large sizes.

## Area limit follow-up

The decision owner selected accelerated FP32 products through 2,088,960
pixels (1920×1088) at any aspect ratio. Larger images use exact products
because one of three pairs at 2560×1440 lost a fine detail with acceleration.

Claude's GPU check on 29 December 2026 used the release build of this
change and one daemon for all four jobs, in this order.

| Size | Run | Effective optimizations | PNG |
| --- | ---: | --- | --- |
| 1024×1024 | 61 s | `accelerated_fp32_products` | Identical to the accelerated comparison image |
| 1920×1088 | 146 s | `accelerated_fp32_products` | Identical to the accelerated comparison image |
| 2560×1440 | 670 s | none | Identical to the exact N5 image |
| 1920×1088 again | 148 s | `accelerated_fp32_products` | Identical to the second job |

The CPU suites passed again (149 default, 147 without default features),
with formatting and Clippy. An intermittent lease error seen once by the
implementer did not recur in four runs. Telemetry above the limit was not
inspected separately. The frozen replay was not repeated after `945a76f`,
because the products at its sizes are unchanged.

## Reproducing the GPU checks

Use the Metal build and the shared GPU lock. The compiled binaries use the
matching `mlx.metallib`. Run the synthetic and 256² daemon checks first.
For replay, the first case is 256², the second is 320×256 and the last two
are 1024². Visually inspect both replay PNGs from the smallest case
before proceeding. The frozen replay requires the approved captures under
`artifacts/n1-attempt2/` and complete authorized cached weights.
The default replay uses each case's area. The explicit test names are
`n1_reference_acceptance_accelerated` and `n1_reference_acceptance_exact`.

```sh
. ./tools/native/env.sh
unset RESUT_CPU_ONLY
export CARGO_TARGET_DIR="$PWD/build/p6-metal"
export CARGO_BUILD_JOBS=6 CMAKE_BUILD_PARALLEL_LEVEL=6 RESUT_GPU_TESTS=1
: "${RESUT_GPU_LOCK:?set to the shared GPU lock file}"

lockf -n -k "$RESUT_GPU_LOCK" env MLX_ENABLE_TF32=1 \
  cargo test --locked --release -p resut-model-mlx --test fp32_products \
  fp32_products_switch_and_restore_on_metal -- --exact --ignored --nocapture

lockf -n -k "$RESUT_GPU_LOCK" cargo test --locked --release -p resut --test daemon \
  public_flux3_preserves_qwen_products_in_one_daemon -- --exact --ignored --nocapture

replay_case() {
  for replay in n1_reference_acceptance n1_reference_acceptance_exact; do
    lockf -n -k "$RESUT_GPU_LOCK" env RESUT_FLUX3_CASE="$1" \
      cargo test --locked --release -p resut-flux3 --test model "$replay" \
      -- --exact --ignored --nocapture || return
  done
}
replay_case pear
```

Inspect `build/p6-flux3-accelerated-pear.png` and
`build/p6-flux3-exact-pear.png` before proceeding.

```sh
for scene in boat pitcher repairs; do
  replay_case "$scene" || break
done

lockf -n -k "$RESUT_GPU_LOCK" cargo test --locked --release -p resut --test daemon \
  public_three_model_daemon_acceptance -- --exact --ignored --nocapture
```

The two Qwen GPU checks now verify the exact path with an identity product
before running their original Q1 checks. See
[Q3 validation](Q3-qwen-image-inference.md) for the approved Q1 evidence
and store preparation. The following commands use the smallest Q1 case.

```sh
lockf -n -k "$RESUT_GPU_LOCK" env RESUT_QWEN_CASE=pear \
  cargo test --locked --release -p resut-qwen-image --lib step_zero_gpu \
  -- --ignored --nocapture

lockf -n -k "$RESUT_GPU_LOCK" env RESUT_QWEN_CASE=pear \
  cargo test --locked --release -p resut-qwen-image --test model q1_reference \
  -- --exact --ignored --nocapture
```

## Additional image pairs at 1920×1088, 2026-12-30

Six prompts with seed 42 compared accelerated products (0.5.0 build)
with exact products (0.4.0 build). Pixel differences use 8-bit channels.
The reviewer viewed both full images for five pairs and enlarged crops
of the largest differences. The glass pair was judged from its pixel
differences alone.

| Scene | Accelerated s | Exact s | Mean | Maximum | Finding |
| --- | ---: | ---: | ---: | ---: | --- |
| Cyclists side by side | 133.3 | 311.6 | 0.653 | 208 | One wheel moves by one or two pixels |
| Shop sign | 130.9 | 309.2 | 0.262 | 34 | Same lettering |
| Cyclists on a wet street | 145.6 | 319.7 | 0.350 | 124 | Small edge shifts |
| Potter's hands | 136.3 | 308.9 | 0.614 | 217 | One thumb tip extends about 13 pixels further |
| Spoon in a water glass | 142.4 | 304.8 | 0.143 | 17 | No difference above 17 |
| Ticket, Latin and Chinese text | 133.3 | 307.7 | 0.271 | 244 | Same characters, one stroke slightly wider |

No reviewed pair lost a detail or gained a defect. The limit of
2,088,960 pixels stays. Times are single runs with other work active.
