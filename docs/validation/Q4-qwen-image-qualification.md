# Q4 · Qwen sizes, switching and 0.4.0 qualification

**Preparation only, 2026-12-28.** Candidate over `47cc74f`. All Q4 GPU
measurements and visual judgments are pending. The separate [Q3 native
comparison](Q3-qwen-image-inference.md) is pending one free run. Do not
substitute reference-test timing for public CLI timing. No version bump
or tolerance decision is included.

## Reviewer setup

Use the reference Mac after the running Q3 job has released the GPU.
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

The existing [E5 driver](../../tools/e5-compare) needs no changes. Its
three cold 256² pairs still exercise the public CLI, old conversions and
new direct cache path. Rerun after the shared language attention
refactor in `05ce1db`. Require byte equality of each exported PNG pair.
Allow 3–15 minutes. **Result pending.**

The [switch driver](../../tools/q4-switch) keeps one Standard daemon and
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
log and cancel reply. Allow 2–6 minutes. **Result pending.**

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

Forecasts extrapolate the four Q3 cases and step-zero controls, allowing
for attention growth, cold verification and decode. Wall allowances
include startup. The last row may approach or exceed the daemon's
**30-minute job deadline**. Keep the normal deadline. A timeout is a
qualification finding. Preserve the result and footprint and report
any unavailable terminal measurements.

| Case | Forecast | Plan GiB | MLX peak GiB | Physical peak | Mean step s | Run s | Visual review |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 256×256 | 30–90 s | pending | pending | pending | pending | pending | pending |
| 1280×736 | 2–4 min | pending | pending | pending | pending | pending | pending |
| 1024×1024 | 2–4 min | pending | pending | pending | pending | pending | pending |
| 1536×1024 | 4–7 min | pending | pending | pending | pending | pending | pending |
| 1920×1088 | 6–10 min | pending | pending | pending | pending | pending | pending |
| 1440×2560 | 12–20 min | pending | pending | pending | pending | pending | pending |
| 2560×1440 | 12–20 min | pending | pending | pending | pending | pending | pending |
| 2048×2048 | 14–24 min | pending | pending | pending | pending | pending | pending |
| 2048×2048 long | 20–35 min | 46.327 calculated | pending | pending | pending | pending | memory only |

The [driver](../../tools/q4-size) records the daemon plan and MLX high
water in bytes, current and peak physical footprint as reported by
`vmmap -summary`, process peak RSS, each stage and all 40 step intervals.
Mean step is their arithmetic mean, including the first denoiser load
and prefix setup. Run is the daemon's cold `run` interval. CLI elapsed
time is recorded separately. Model inspection and export are separate
from both. A successful response must contain the complete telemetry,
stay within the plan and fit the default budget.

The long case uses the pinned tokenizer test's 8,183 repetitions of
`" a"` plus eight retained wrapper tokens. First verify the 8,192-token
refusal, then require 8,191 tokens from the activation charge and the
exact 49,743,649,360-byte plan. This synthetic prompt tests memory and
admission only.

Inspect at full resolution. Count the single pear and plate at 256².
In square scenes check the potter's hands, vase, bowl and straight tile
grid. In wide scenes check both riders, four wheels, limb placement and
the continuous railing and windows. In portrait check the violinist,
instrument, hands, shoes, columns and floor. Look for clipped or repeated
subjects, stretched structures, abrupt texture changes and seams across
the frame and near borders. One seed per scene cannot establish a
success rate.

## Headless checks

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
