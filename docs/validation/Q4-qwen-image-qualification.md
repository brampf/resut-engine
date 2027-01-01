# Q4 · Qwen sizes, switching and 0.4.0 qualification

**0.4.0 candidate, 2026-12-29.** Claude completed all eight public sizes
and the maximum-prompt run on the reference M5 Pro with 64 GB. Switching
and regression passed. Both QHD images failed a prompt requirement at
the qualification seed. Controls at other seeds and sizes are below.
The [Q3 native comparison](Q3-qwen-image-inference.md#native-2048-and-overall-result)
included work outside a public CLI job.

The measurements used the Standard build from `b25f8f7`, before the
version bump. The download correction was committed as `16b4517`.
The long-prompt retry used the corrected driver from `13ffc8c`.
On 2026-12-29 the user froze the [Qwen trajectory tolerances](tolerances-qwen.toml)
as proposed. In Q3, 1 of 325 comparisons exceeded its ceiling. The
user accepted the pitcher step-zero cosine distance as a documented
exception up to the recorded value. The ceiling is unchanged. Merge
and publication remain the user's decisions.

## Reviewer setup

Use the reference Mac with one GPU lock per invocation.
Use the normal authorized cache with all four complete pins and the
default 48 GiB budget. For [E5](E5-cache.md#reviewer-run-gpu-comparison)
set `RESUT_BASELINE_CLI` to the clean 0.3.0 Standard executable with its
matching daemon and Metal library, and `RESUT_BASELINE_STORE` to the
three private legacy BF16 conversions. Use a single shell from the root.

```sh
export CARGO_TARGET_DIR=build/target CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=6
unset RESUT_CPU_ONLY RESUT_MEMORY_BUDGET_BYTES
. ./tools/native/env.sh
cargo build --locked --release --target aarch64-apple-darwin -p resut --bins
cp "$MLX_RS_METAL_PATH/mlx.metallib" build/target/aarch64-apple-darwin/release/
export RESUT_CANDIDATE_CLI="$PWD/build/target/aarch64-apple-darwin/release/resut"
export RESUT_GPU_TESTS=1
mkdir -p build/q4
run_qwen_size() {
  lockf -k "${RESUT_GPU_LOCK:?}" ruby tools/q4-size "$1"
}
run_qwen_size 256x256
```

Look at the first exported image before continuing. Each size takes a
separate lock, starts a new private foreground daemon, checks the BF16
cache source, generates once and exports through the public CLI. It
prints a fresh private directory under `build/q4/`. The case subdirectory
contains the request, inspection, result, export receipt, `result.png`,
`footprint.txt` and `metrics.json`. The output PNG is checked against the
artifact SHA-256 and requested dimensions. Leave system caches intact.

## Regression and switching

```sh
lockf -k "${RESUT_GPU_LOCK:?}" sh tools/e5-compare
lockf -k "${RESUT_GPU_LOCK:?}" ruby tools/q4-switch
```

Claude reran the unchanged [E5 driver](https://github.com/brampf/resut-engine/blob/swift-migration-evidence/tools/e5-compare) after the
shared language attention refactor in `05ce1db`. The three cold 256²
pairs compared 0.3.0 conversions with the new direct cache path.
**Passed, exit 0.** All three exported PNG pairs were byte-identical
for FLUX.2, Z-Image and FLUX 3 (`build/q4/legacy.log`).

The [switch driver](https://github.com/brampf/resut-engine/blob/swift-migration-evidence/tools/q4-switch) keeps one Standard daemon and
one lock for the entire sequence. At seed 42, run FLUX.2 → Z-Image →
FLUX 3 → Qwen twice, then return to FLUX.2. These adjacent plans plus
prior weights exceed the default retention ceiling on the reference
Mac. Submit only after the previous job has finished. Check cold loads,
the exact previous weight charge unloaded, no retained charge, the
unload interval, and only the requested resident in the public inventory.
Check that post-job MLX active bytes do not exceed the load peak, with
zero active model bytes for the two staged adapters. The allocator
cache is separate. Record process footprint after each job. Its lifetime
peak need not decrease on eviction. Compare every repeated PNG byte for
byte with the first output from its model.

After the first 256² Qwen job, cancel a 1024² Qwen request after observing
a completed denoising step in JSONL. Require the cancelling reply, final
cancelled outcome without outputs and exit 6. Immediately regenerate the
256² Qwen image in the same daemon and compare its PNG. Keep the event
log and cancel reply. **Passed.** Claude's `build/q4/switch.log` confirms
the switches, memory release checks, identical repeats, cancellation
and successful recovery in the same daemon.

## Size order and measurements

Run these calls individually after the 256² smoke check, retaining each
printed output directory. Inspect each image before advancing to the next
larger workload. Both orientations at 1440 × 2560 and all other requested
pairs meet the 32-pixel multiple and 4,194,304-pixel cap.

```sh
run_qwen_size 1280x736
run_qwen_size 1024x1024
run_qwen_size 1536x1024
run_qwen_size 1920x1088
run_qwen_size 1440x2560
run_qwen_size 2560x1440
run_qwen_size 2048x2048
run_qwen_size long
```

Forecasts were based on the four smaller Q3 cases and step-zero controls.
They include startup. Measured run times are the daemon's cold intervals.
All nine jobs finished within the unchanged **30-minute job deadline**.

| Case | Forecast | Plan GiB | MLX peak GiB | Physical peak | Mean step s | Run s | Visual review |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 256×256 | 30–90 s | 30.509 | 14.113 | 1.9G | 0.3016 | 16.172 | Acceptable, very fine cloth checks |
| 1280×736 | 2–4 min | 32.637 | 14.172 | 4.2G | 3.7948 | 159.868 | Acceptable |
| 1024×1024 | 2–4 min | 32.879 | 14.321 | 4.2G | 4.0653 | 171.984 | Acceptable, potter's head cropped |
| 1536×1024 | 4–7 min | 34.141 | 14.574 | 5.6G | 6.2913 | 262.221 | Acceptable |
| 1920×1088 | 6–10 min | 35.372 | 14.861 | 6.8G | 8.6425 | 358.629 | Acceptable |
| 1440×2560 | 12–20 min | 39.167 | 16.047 | 10.5G | 17.5067 | 720.841 | Failed, two violins |
| 2560×1440 | 12–20 min | 39.180 | 16.056 | 10.5G | 17.5684 | 723.367 | Failed, blue cyclist riding left |
| 2048×2048 | 14–24 min | 40.379 | 16.428 | 11.8G | 20.7761 | 853.033 | Follows prompt, head and bowl cropped |
| 2048×2048 long | 20–35 min | 46.327 | 20.518 | 11.9G | 24.3260 | 1002.176 | Capacity only, abstract pattern |

The following stage times in seconds come from the corresponding
`metrics.json` files. The preceding table preserves the physical footprint
units printed by `vmmap`. The MLX and admission columns use binary GiB.

| Case | Retained tokens | Load | Text | VAE | Pixels | PNG |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 256×256 | 33 | 0.098 | 3.364 | 0.582 | 0.003 | 0.004 |
| 1280×736 | 86 | 0.100 | 3.306 | 4.535 | 0.009 | 0.056 |
| 1024×1024 | 70 | 0.100 | 3.279 | 5.808 | 0.011 | 0.117 |
| 1536×1024 | 86 | 0.100 | 3.278 | 7.012 | 0.010 | 0.100 |
| 1920×1088 | 86 | 0.095 | 3.291 | 9.331 | 0.012 | 0.135 |
| 1440×2560 | 68 | 0.097 | 3.399 | 16.731 | 0.015 | 0.269 |
| 2560×1440 | 86 | 0.109 | 3.953 | 16.274 | 0.011 | 0.208 |
| 2048×2048 | 70 | 0.100 | 3.306 | 18.082 | 0.009 | 0.415 |
| 2048×2048 long | 8191 | 0.098 | 10.638 | 18.077 | 0.012 | 0.236 |

The [driver](https://github.com/brampf/resut-engine/blob/swift-migration-evidence/tools/q4-size) records the daemon plan and MLX high
water in bytes, current and peak physical footprint as reported by
`vmmap -summary`, process peak RSS, each stage and all 40 step intervals.
Mean step is their arithmetic mean, including the first denoiser load
and prefix setup. Run is the daemon's cold `run` interval. CLI elapsed
time is recorded separately. Model inspection and export are separate
from both. A successful response must contain the complete telemetry,
stay within the plan and fit the default budget.

### Prompt capacity

The Engine refused 8,192 retained tokens with `invalid_input` before
generation. The first attempt stopped there because the measurement
script expected different wording. No image was generated. Only the
script's expected text changed for the retry.

The completed run used 8,183 repetitions of `" a"` plus eight retained
wrapper tokens. The activation charge confirmed 8,191 retained tokens.
MLX peaked at 22,030,515,666 bytes against the 49,743,649,360-byte plan.
The image was an abstract pattern. This establishes capacity for the
measured request and provides no evidence of image quality.

## Visual review and controls

Claude found no visible seams, broken anatomy or distorted straight
structures in the qualification scenes. **Qwen did not always follow
the prompt.** At seed `2a`, the 1440×2560 image contained two violins
when the prompt asked for one. At 2560×1440 the blue cyclist rode left
when both cyclists should have ridden right. Both are prompt failures.

The first five sizes were acceptable. The 256² cloth checks were very
fine. At 2048² the potter scene followed the prompt, with the head
outside the frame as at 1024² and the bowl cut by the edge.

Claude used the same prompts across the following controls. Seeds are
hexadecimal. The cyclist prompt asks for both riders to head right.
The violinist should hold one violin under her chin.

| Scene | Size | Seed | Observation |
| --- | --- | --- | --- |
| Cyclists | 1920×1088 | `2a`, `1f` | Both rode right |
| Cyclists | 1920×1088 | `7` | Blue cyclist rode left |
| Cyclists | 2560×1440 | `2a` | Blue cyclist rode left |
| Cyclists | 2560×1440 | `7` | Both rode left |
| Cyclists | 2560×1440 | `1f` | Both rode right |
| Violinist | 832×1472 | `2a`, `63` | One violin under the chin |
| Violinist | 832×1472 | `7`, `1f` | One violin held in front of the body |
| Violinist | 1088×1920 | `2a` | One violin held in front of the body |
| Violinist | 1088×1920 | `7` | One violin under the chin |
| Violinist | 1440×2560 | `2a` | Two violins |
| Violinist | 1440×2560 | `7`, `1f` | One violin under the chin |

Direction and posture varied with seed, and errors also appeared at
smaller sizes. The sample is too small to estimate failure rates, assign
a cause or compare reliability between sizes.

### Realistic prompts

At 1024², a detailed scene with 409 retained tokens took 173 seconds.
Claude found nearly every requested object, count and position correct.
The sign text was correct. The scale hung almost level even though the
side holding the apple should have hung lower.

A longer version with 4,167 retained tokens took 191 seconds. It repeated
the same scene with many small, largely repetitive surface descriptions.
The loaves, jars, baskets, scale, apple and sign text were present. The
requested cat was missing, an extra shelf appeared and the scale again
hung almost level. One pair of images cannot show that length caused this.

## Download correction

Claude's Hugging Face CLI 2.8.0 dry run showed that the previous command
treated all but the first include pattern as positional filenames. It
omitted `.gitattributes` from the 27 required files. Use the plain command
after reviewing the [license and access instructions](../../README.md#qwen-image-21).

```sh
hf download Qwen/Qwen-Image-2.1 --revision d26bb61231c349cf6b7896fa83353113880e1ba3
```

The full revision contains the required files plus `assets/qr.png`.
The synthetic cache test confirms that the extra file leaves availability,
source and byte counts unchanged on rehash. A missing required file still
prevents readiness. FLUX 3 instructions contain no grouped include patterns.

## Headless checks

### 0.4.0 candidate over `13ffc8c`

All 11 workspace packages and the Standard debug CLI report 0.4.0.
With six build jobs, serialized tests and CPU-only native inputs,
formatting and six locked Clippy runs with warnings denied passed.
Clippy covered the workspace with and without default features and all
targets for Standard, Minimal, Observable and Research. The focused
Qwen, store, daemon, CLI and contracts suites passed 114 tests with
20 ignored. The workspace passed 144 with default features and 142
without, 35 ignored in each. Both schema exports matched the checked-in
files exactly. The version update had no new release build or GPU run.

### Download correction at `16b4517`

The download correction passed formatting, six locked Clippy configurations
with warnings denied, 79 focused tests and both workspace suites
(144 default, 142 without default features, 35 ignored each).

### Final build at `62eb088`

Claude built the clean Standard release, which reports 0.4.0 and
`dirty: false`. On that build the FLUX.2, Z-Image and FLUX 3 regression
PNGs were byte-identical to 0.3.0. Four-model switching, repeated PNGs,
cancellation and recovery passed again. Studio 0.4.0 generated and
exported one verified image with each of the four models. The size
measurements above were not repeated.

### Initial preparation at `b25f8f7`

With six Cargo build jobs, an isolated empty Hub root and CPU-only native
inputs, formatting and locked Clippy with warnings denied passed for
default and no-default builds and all targets across Standard, Minimal,
Observable and Research. Focused suites passed 99 tests. Workspace tests
passed 142 default and 140 without default features, 35 ignored in each
configuration. Test threads were serialized after the earlier intermittent
daemon guard failure. Both schema exports matched the checked-in JSON.
Ruby syntax, argument and opt-in guards, geometry and the metrics parser
were checked locally. Separate test doubles exercised size, long-prompt,
switch, cancellation and recovery control flow. They provide no model
or memory evidence.
