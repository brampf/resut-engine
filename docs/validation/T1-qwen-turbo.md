# T1 · Qwen-Image-2.1-Turbo review

[ADR 0036](../adr/0036-qwen-image-turbo.md) records the decision and
[the spec delta](../specs/qwen-image-2.1-turbo.md) records the profile.
The implementation used headless MLX. All Metal checks below are open.
Independent Turbo reference captures and quality tolerances are pending.
The base tolerances apply only to the base checkpoint.

## Publisher verification

Compared the two pinned trees via the Hugging Face API, fetched small
files, and read safetensors length fields and JSON headers by HTTP 206
range requests. Both repositories are ungated and their license files
are byte-identical. The Turbo file list has 18 required files
(32,451,624,677 bytes) and 14 extra `assets/*` preview images.
The language encoder is one 17,534,340,584-byte file, the transformer has
two shards and its index, and the 675,508,656-byte VAE stores BF16.

The headers have identical names and shapes across pins for all 750
text encoder, 297 transformer and 238 VAE tensors. Text encoder and
transformer headers report BF16 for both pins. All Turbo VAE entries
report BF16. Base stores the VAE in FP32. Every shared transformer and
VAE filename has a distinct weight checksum across pins. The Turbo
transformer index has the same tensor assignments and byte total as
base. Transformer and VAE config changes are version and provenance
metadata. The text config adds a null padding ID and a library version
difference. The bundled chat template is identical.

The tokenizer JSON comparison found changes to ByteLevel offset
trimming and decoder flags. Rust tokenization of all five Q1 prompts
matched every recorded rendered ID and the 14-token system prefix.
Every added token gave the same ID when inserted into the rendering.
The test exercised both downloaded JSONs directly. The publisher's
model index and scheduler config confirm the fixed eight-point grid,
shift 1, dynamic shifting off, null terminal shift and 1,000 training
timesteps. No weight payload was acquired.

## CPU tier

From the repository root with native inputs prepared, set
`RESUT_CPU_ONLY=1`, set `HF_HUB_CACHE` to an empty directory, unset
`RESUT_GPU_TESTS`, and source `tools/native/env.sh`.

Rust and Cargo 1.99.1 with headless MLX passed the following checks.

- `cargo fmt --check` and `git diff --check`.
- `cargo clippy --locked --workspace --all-targets -- -D warnings`,
  repeated with `--no-default-features`, no defaults plus each of
  `resut/telemetry`, `resut/profiling`, and `resut/diagnostics`, and
  `--all-features`.
- `cargo test --locked --workspace` passed 151 tests. The same command
  with `--no-default-features` passed 149. Both compiled and ignored
  35 opt-in tests, including the Turbo GPU smoke test.
- The separate metadata-only Rust tokenizer test passed using
  `RESUT_T1_METADATA` with the two downloaded processor tokenizers.
  The exact command was
  `cargo test --locked -p resut-qwen-image --lib turbo_tokenizer_matches_base_metadata -- --ignored`.
- Both schema exports matched all 22 checked-in schema documents and the
  `v0.4.0` schema directories byte for byte. The public tests validate
  both Qwen rows and Turbo's capabilities, refusals and acquisition help
  against revision 1. Studio 0.4.0 was assessed from the schemas alone.
- Ruby syntax passed on all three review drivers. The existing base
  schedule fixture, reference data and frozen tolerances are unchanged.

The CPU cache regression serves synthetic base and Turbo snapshots from
one Hub, reads Turbo's singular text shard without an index, and rejects
a missing or same-size swapped shard while base remains available.
A native CPU test checks the exact bit pattern of widened coefficients.
The admission tests account for the original load scratch, full prompt
allowance, widened decoder and its BF16 source copy.

## Estimate from Q4

Subtract 32 mean step times from each Q4 cold base run, carrying forward
the observed non-step overhead. At 1024², 171.984 s minus 32 × 4.0653 s
is about 42 s. At native 2048², 853.033 s minus 32 × 20.7761 s is about
188 s. Rounded forecasts are **about 40 s** and **about 3 min**.
Turbo cold load and widening overhead are unmeasured.

## Reviewer GPU commands

Obtain all five authorized pins for the switch test. Keep the shared
cache and use the standard build and default budget on the reference Mac.
After reviewing the terms, use this command for the 18 Turbo files.

```sh
hf download Qwen/Qwen-Image-2.1-Turbo --revision fc13ba1986fcb905854dc8de2f52eee395f49b5b --exclude 'assets/*'
```

From the project root, use one shell.

```sh
unset RESUT_CPU_ONLY RESUT_MEMORY_BUDGET_BYTES
export CARGO_TARGET_DIR=build/target CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=6
. ./tools/native/env.sh
cargo build --locked --release --target aarch64-apple-darwin -p resut --bins
cp "$MLX_RS_METAL_PATH/mlx.metallib" build/target/aarch64-apple-darwin/release/
export RESUT_CANDIDATE_CLI="$PWD/build/target/aarch64-apple-darwin/release/resut"
export RESUT_GPU_TESTS=1
```

Run each line separately and inspect the first PNG before continuing.
The smoke test checks the actual GPU Euler outputs against scalar
rounding at each of the eight transitions, compares a pinned decoder
coefficient to the exact FP32 widening of the source bits, and checks
finite image output. It rechecks fixture and added-token IDs against
the base tokenizer. The public cases record the PNG, admission estimate,
stored and arithmetic VAE types, timings, footprint and allocator peaks.
The switch case checks cold loads, eviction charges and repeated PNGs
for all five models, including Turbo cancellation and recovery.

```sh
lockf -n -k "${RESUT_GPU_LOCK:?}" ruby tools/q4-size 256x256 turbo
lockf -n -k "${RESUT_GPU_LOCK:?}" cargo test --locked --release --target aarch64-apple-darwin -p resut-qwen-image --lib turbo_checkpoint_and_trajectory_smoke -- --ignored --nocapture
lockf -n -k "${RESUT_GPU_LOCK:?}" ruby tools/q4-switch turbo
lockf -n -k "${RESUT_GPU_LOCK:?}" ruby tools/q4-size 1280x736 turbo
lockf -n -k "${RESUT_GPU_LOCK:?}" ruby tools/q4-size 1024x1024 turbo
lockf -n -k "${RESUT_GPU_LOCK:?}" ruby tools/q4-size 1536x1024 turbo
lockf -n -k "${RESUT_GPU_LOCK:?}" ruby tools/q4-size 1920x1088 turbo
lockf -n -k "${RESUT_GPU_LOCK:?}" ruby tools/q4-size 1440x2560 turbo
lockf -n -k "${RESUT_GPU_LOCK:?}" ruby tools/q4-size 2560x1440 turbo
lockf -n -k "${RESUT_GPU_LOCK:?}" ruby tools/q4-size 2048x2048 turbo
```

| Case | GPU status | Cold time, peak, visual review |
| --- | --- | --- |
| 256² public smoke | Open | Pending |
| 256² solver and VAE invariants | Open | Pending |
| Five-model switching and cancellation | Open | Pending |
| 1280×736 | Open | Pending |
| 1024×1024 | Open | Pending |
| 1536×1024 | Open | Pending |
| 1920×1088 | Open | Pending |
| 1440×2560 | Open | Pending |
| 2560×1440 | Open | Pending |
| 2048×2048 native | Open | Pending |

The optional max-prompt case uses the same native size. If needed, run
`lockf -n -k "$RESUT_GPU_LOCK" ruby tools/q4-size long turbo` in the
native phase and assess capacity. The predicted all-in plan for that
case is 50,249,790,328 bytes, including both VAE representations during
widening. Model memory and image quality still require GPU evidence.
