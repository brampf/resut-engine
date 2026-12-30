# T1 · Qwen-Image-2.1-Turbo review

Claude accepted candidate `0d7154a` on 2026-12-29 with no blocking
findings. The GPU review covered the Turbo smoke test, five-model
switching and the public sizes through native 2048². T2 later captured
the independent Turbo reference and records the Turbo-only numerical
acceptance rule. [T2 qualification](T2-qwen-turbo-qualification.md)

[ADR 0036](../adr/0036-qwen-image-turbo.md) records the decision and the
[spec delta](../specs/qwen-image-2.1-turbo.md) records the profile.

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
timesteps. The implementation session used metadata only. During the
review, Claude checked the 18-file snapshot on the reference Mac. The
five large files (four weight shards and the tokenizer) matched the
publisher's SHA-256 prefixes.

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

Claude repeated `cargo fmt --check` and the default locked workspace
suite on the candidate. Formatting was clean and all 151 tests passed.

## Measured GPU results

Claude ran the Standard build on the reference M5 Pro with 64 GB under
the default budget. The Turbo trajectory smoke passed, including the
eight Euler transitions, the exact BF16-to-FP32 coefficient check and
the finite FP32 decode. The five-model switch check passed. Every repeat
PNG matched, and Turbo cancelled and recovered in the same daemon.

Cold times are daemon run intervals from the Q4 metrics. Peak is the
MLX allocator high-water mark. The two 1024² first jobs came from
comparison cases C6 and R3. Visual observations use seed `2a`.

| Size | Cold run (s) | Plan (GiB) | MLX peak (GiB) | Visual result |
| --- | ---: | ---: | ---: | --- |
| 256×256 | 10.0 | 30.98 | 14.11 | Pear follows the prompt |
| 1280×736 | 37.0 | 33.11 | 14.12 | Cyclists follow the prompt |
| 1024×1024, C6 | 39.9 | 33.42 | 14.18 | Scored in the prompt comparison |
| 1024×1024, R3 | 40.3 | 33.39 | 14.16 | Scored in the prompt comparison |
| 1536×1024 | 60.4 | 34.61 | 14.19 | Cyclists follow the prompt |
| 1920×1088 | 79.8 | 35.84 | 14.49 | Fails because the blue rider heads left |
| 1440×2560 | 159.9 | 39.64 | 15.39 | Fails despite having one violin. The violin is held in front of the body and the bow is lowered. |
| 2560×1440 | 154.0 | 39.65 | 15.40 | Cyclists follow the prompt |
| 2048×2048 | 183.1 | 40.85 | 15.68 | Follows the prompt, with the bowl cropped at the left edge |

### Prompt comparison

Claude alone assessed the ten prompts (C1–C6 and R1–R4), each at
1024² with seeds 42 and 8675309. The review was unblinded and counted
any missed detail as a failure. Turbo passed **9 of 20**. In an earlier
MFLUX comparison, the same prompts and seeds gave **9 of 20** for base
and **13 of 20** for FLUX 3. Initial noise differs across programs.

Turbo did well on lettering, portraits and hands. Direction and object
arrangement were weaker. At magnification, one gray wall showed a faint
woven texture. Three MFLUX 0.24 Turbo images with different initial noise
looked comparable and shared the cyclist direction error. This was a
qualitative cross-check. The independent captures and numerical
follow-up are recorded in [T2](T2-qwen-turbo-qualification.md).

### Later jobs in the same daemon

Of the 20 comparison jobs, 18 reused the resident Turbo pipeline. Their
median was **52.6 s** (51.8–52.9 s), versus cold runs of **39.9 s and
40.3 s**. In the C6 pair, text encoding rose from **3.53 s to 9.72 s**
and the mean for steps 2–8 rose from **3.40 s to 4.02 s**. Across the 18
reused jobs, the medians were **9.43 s** for text encoding and **4.05 s**
per step over steps 2–8.

At 640² each model used the same request for its two jobs. Both pairs
produced identical PNGs. The table averages denoising steps after the first.

| Model | First run (s) | Second run (s) | Text encoder, first → second (s) | Later step mean, first → second (s) |
| --- | ---: | ---: | ---: | ---: |
| Turbo | 18.47 | 29.07 | 3.38 → 8.71 | 1.21 → 1.69 |
| Base | 61.18 | 77.55 | 3.41 → 2.52 | 1.30 → 1.69 |

The base also shows the denoising slowdown. Its fourth step, for example,
rose from 1.21 s to 1.67 s. The step slowdown predates Turbo. Only Turbo
showed a text encoder slowdown in these 640² pairs. Claude accepted T1
with this issue recorded. P7 identified mapped-page refaulting as the
main startup cost and selected staged direct reads. The cause of the
smaller later-step drift remains open.
[P7 comparison](P7-repeat-jobs.md#phase-1-reference-measurements)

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

The optional max-prompt case has no T1 measurement. To check capacity,
run `lockf -n -k "$RESUT_GPU_LOCK" ruby tools/q4-size long turbo` in the
native phase. Its predicted all-in plan is 50,249,790,328 bytes, including
both VAE representations during widening.
