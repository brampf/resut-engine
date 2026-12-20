# Q3 · Qwen-Image-2.1 inference

**Review pending GPU, 2026-12-21.** Branch `m/q2-qwen-image`, base
`67abaeb`. Git denied creation of the worktree index lock. The uncommitted
code, tests and exported schemas have candidate SHA-256
`4f62b66dcdda5652301b15b17a99f8d809febb21a592879fc76ebe3abdd97d47`.
Reproduce the candidate identifier against the base before merging.

```sh
{
  git diff --name-only 67abaeb -- Cargo.lock crates schemas/v1 tests/support
  git ls-files --others --exclude-standard -- crates schemas/v1 tests/support
} | LC_ALL=C sort | xargs shasum -a 256 | shasum -a 256
```

[ADR 0033](../adr/0033-qwen-image-inference.md) covers the adapter,
discovery and memory policy. [Q1](Q1-qwen-image-reference.md) defines the
measurements for MOD-004, RUN-007, NFR-002 and AT-02. Claude verified the
[Q2 snapshot](Q2-qwen-image-store.md) before Q3. The implementation session
used no trained weights or GPU. No numerical or image-quality result is
claimed. No tolerance file changed.

## Admission calculation

Use the sum below even though language, transformer and decoder weights
are evaluated in separate lifetimes. Private conversions use their store
charge. The table uses the direct cache, one image and no other resident.

| Item | Bytes at 2048² and 8,191 retained tokens |
| --- | ---: |
| Active payload, 822 tensors | 30,379,334,224 |
| Largest embedding copy plus 1 MiB reader | 1,245,708,288 |
| Tokenizer, mapping prefixes and runtime allowance | 536,870,912 |
| Inference at 2,560 bytes per output pixel | 10,737,418,240 |
| Prefix and text workspace at 768 KiB per retained token | 6,441,664,512 |
| MLX cache | 402,653,184 |
| **Planned peak** | **49,743,649,360** |
| **Remaining under 48 GiB** | **1,795,958,192** |

- At maximum area S is 16,384. A 32-head FP32 score matrix across
  (T + S)² would take almost 72 GiB. Separate text and image queries
  and evaluate at most 512 rows against every eligible key. Each FP32
  score buffer now takes at most 1.5 GiB. Three such buffers cost
  4.5 GiB. At 8,205 rendered rows the language equivalent costs at most
  513 MiB per buffer, plus a roughly 64 MiB boolean mask.
- One BF16 image stream is 128 MiB. A joint K or V is at most 192 MiB.
  A triple-width FFN branch takes 384 MiB in BF16 or 768 MiB widened.
  Budget another 2 GiB for streams, projections, concatenation and rotary
  work and 3.5 GiB for FFN intermediates and scratch. This gives 10 GiB
  at 2048². The per-pixel rate also scales with the image key length.
  Text K and V require exactly 32 × 2 × 4,096 × 2 = 524,288 bytes per
  retained row. The additional 256 KiB per row covers text work including
  the text-dependent score columns (three 512 × 32 FP32 rows per key
  cost 192 KiB). Charge the actual T at submission and the maximum at
  discovery. No old target keys survive an update.
- The FP32 decoder runs after both larger components have been released,
  leaving over 27 GiB of charged weight capacity unused. Middle attention
  uses 256 queries and one head, up to 16 MiB per score buffer. At 2048²
  the largest unpartitioned up-path stream is 512² × 1,152 × 4 = 1.125 GiB.
  Even an explicit 3 × 3 expansion there would cost 10.125 GiB plus input,
  output and skips. A full 288-channel stream at 2048² would cost 4.5 GiB
  before its convolution. Start bounded execution after stage 2 residuals.
  Six source rows per side suffice for the last resampler and seven final
  convolutions, six half-resolution convolutions and the preceding resampler,
  giving ceil((8/2 + 6 + 1)/2) = 6. With 16 interior rows the largest
  full-resolution band is 112 × 2,048 × 288 FP32, or 252 MiB (315 MiB at
  width 2,560). All global attention precedes this split. Discard halo
  outputs and preserve the original image boundary padding.

These are planning estimates. Kernel scratch, page residency, allocator
behavior and actual physical footprint need measurement. Do not raise the
budget if a case fails. Capture the last completed stage and the peak.

| Q1 case | Size | T | Planned GiB |
| --- | --- | ---: | ---: |
| pear | 256 × 256 | 23 | 30.501 |
| boat | 320 × 256 | 24 | 30.541 |
| pitcher | 1024 × 1024 | 28 | 32.849 |
| repairs | 1024 × 1024 | 163 | 32.948 |
| native | 2048 × 2048 | 28 | 40.349 |

## Headless checks

Rust and Cargo 1.99.1, pinned native inputs, MLX Rust bindings 0.34.0,
`RESUT_CPU_ONLY=1`, no GPU opt-in, empty Hub root. Used
`CARGO_TARGET_DIR=build/target`, `CARGO_PROFILE_DEV_DEBUG=0` and
`CARGO_INCREMENTAL=0`. Total ignored build tree about 5.7 GiB including
Q2. No new third-party dependencies.

- `cargo fmt --all -- --check` and `git diff --check` passed. Workspace
  Clippy with `--locked` and `-D warnings` passed default and no-default
  builds with and without `--all-targets`, plus all targets with defaults
  off and each of `resut/profiling` and `resut/diagnostics`.
- `cargo test --locked --workspace --no-fail-fast` passed 138 tests.
  Adding `--no-default-features` passed 136 on retry. Both ignored 32.
  On one parallel run the existing
  `offline_verification_rehashes_on_identity_change_and_on_demand` test
  got no optional receipt handle at its first reopen. It passed three
  isolated retries and the full rerun. Cause unconfirmed. No change to
  the store's receipt handling or test.
- `cargo test --locked --release -p resut-qwen-image` passed 16 CPU tests
  with the three evidence, tokenizer and GPU checks ignored.
- The small generated weights exercise all 36 language blocks, pre-RMS
  block 35, causality and the prefix drop. A two-feature grouped-attention
  case checks KV head selection and the MLP against hand-computed means
  and scalar arithmetic. Two miniature transformer blocks with one
  128-wide head match full joint masked execution bit for bit at two times
  with different samples. Also compared query partitions with unsplit
  attention, time features, modulation, text gain, three rotary axes and
  all 40 rounded Euler updates with independent CPU calculations.
- The miniature decoder uses all five stages. Checked channel order and
  inverse statistics, scalar pixel norm and spatial attention, shortcut
  indices, full-height versus banded convolutions, clamping and RGB
  independence from alpha. Checked proposal lookup, zero limits, norm
  floor, RGBA axis and percentile interpolation with synthetic values.
- Admission passed at the exact peak and failed one byte below. Public
  daemon tests cover fixed settings, geometry, discovery, licensing and
  missing snapshots. Both schema exports matched the working tree with
  `diff -ru`. Only the optional license message was added to the five
  [revision 1 responses](../../schemas/README.md#model-readiness-and-ownership).
- Minimal, Standard, Observable and Research release builds passed with
  the [documented feature sets](../../README.md#choose-a-build-variant),
  reusing the headless target. All advertised the expected variant and
  four catalog entries. In each build the three earlier empty-store
  inspection JSON replies matched the pre-Q3 bytes with `cmp` and their
  list rows matched in order after compact JSON serialization.

## Reviewer commands

Use the prepared native inputs on the 64 GiB reference Mac. Keep the
authorized model in the normal Hub cache. Put the complete Q1 output
under `artifacts/q1-reference/qwen-image-2.1/` including all three passes,
fixtures, manifest and proposal. This evidence was absent during
implementation. The reader follows the Q1 description and G3a/N1 naming
conventions. First check the actual summary layout and capture keys on CPU.
The preflight prints the manifest digest, verifies the fixture, proposal and
15 tensor file sizes and digests, checks primary inputs and reports
reference repeat differences. Compare the manifest digest independently
with the research handoff. Return any mismatch before spending GPU time.

```sh
export CARGO_TARGET_DIR=build/target CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0
. ./tools/native/env.sh
mkdir -p build/q3
RESUT_CPU_ONLY=1 cargo test --locked -p resut-qwen-image --test model q1_evidence -- --exact --ignored --nocapture
```

Use a separate target triple inside the target directory to avoid reusing
the CPU-only native build. Run the following in the same shell after a
successful preflight. Keep the logs under ignored `build/q3/`.

```sh
unset RESUT_CPU_ONLY RESUT_MEMORY_BUDGET_BYTES
export RESUT_GPU_TESTS=1
cargo test --locked --release --target aarch64-apple-darwin -p resut-qwen-image --test model --no-run
lockf -k "${RESUT_GPU_LOCK:?}" env time -l cargo test --locked --release --target aarch64-apple-darwin -p resut-qwen-image --test model q1_reference -- --exact --ignored --nocapture >build/q3/reference.log 2>&1
```

The test holds a cache lease and uses the real pipeline. For each of the
five cases it verifies tokens, masks, positions, noise, times, schedules,
primary inputs and the FP32 decode latent. It forces the primary text
boundary, five predictions and five updates at 00/10/20/30/39, and
decode. The thirteenth primary comparison is the whole request from the
same noise. The first free run also compares all 13 outputs to the
independent FP32 trajectory. All 650 metric lines print the observation,
corresponding proposal and PASS or FAIL. Isolated comparisons use the
same proposal for context only. Above-proposal results are counted and
reported without treating the proposal as a frozen gate. Check the log
even on exit zero. Structural errors, nonfinite values, plan overruns
and repeat mismatches fail the test.

The second free run compares all 40 velocities, all 40 updated samples,
the caption, raw RGBA, final pixels and PNG bytes by SHA-256. Inspect
`build/q3/{pear,boat,pitcher,repairs,native}.png` at full size for the
[Q1 scene criteria](Q1-qwen-image-reference.md#evidence-and-proposed-tolerance-method),
especially text, clipping, seams and the native image. Return
`reference.log`, the evidence manifest hash and visual findings to the
implementation session. Investigate deviations before a tolerance decision.

For the legacy regression, set `RESUT_BASELINE_CLI` to the clean 0.3.0
Standard CLI with matching sibling daemon and Metal library, and
`RESUT_BASELINE_STORE` to the three existing private BF16 conversions.
Use the same shell and [E5 comparison](E5-cache.md) with the three
authorized cache pins. Each of six cold jobs must succeed and each PNG
pair must match byte for byte.

```sh
cargo build --locked --release --target aarch64-apple-darwin -p resut --bins
cp "$MLX_RS_METAL_PATH/mlx.metallib" build/target/aarch64-apple-darwin/release/
export RESUT_CANDIDATE_CLI="$PWD/build/target/aarch64-apple-darwin/release/resut"
lockf -k "${RESUT_GPU_LOCK:?}" sh tools/e5-compare >build/q3/legacy.log 2>&1
```

| Operation | Wall allowance | Memory allowance | Additional disk |
| --- | --- | --- | --- |
| Evidence preflight | 1–5 min | 2–5 GiB | Under 0.1 GiB with warm CPU build |
| Metal test and Standard builds together | 5–25 min | 4–12 GiB | 2–5 GiB |
| Five isolated replays and ten complete Qwen runs | 1–6 h | 20–41 GiB estimated, 48 GiB budget | Under 0.2 GiB |
| Six legacy jobs | 3–15 min | 15–36 GiB per process | Under 0.2 GiB |

Estimates assume existing caches and conversions. Allow another 2 GiB
for the Q1 evidence. The time range extrapolates from N4 and E5 with
40 steps, the much larger native grid and repeated decoder work.
Throughput and peak memory are unmeasured. Q4 still needs size and
switching qualification. No release or tolerance approval is implied.

## Proposed commits

1. **Implement and register staged Qwen-Image-2.1 inference** — `Cargo.lock`,
   `crates/qwen-image/{Cargo.toml,src/}`, the changed files under
   `crates/{contracts,daemon,model-mlx,model-store,resut}/`,
   `crates/flux/tests/domain_purity.rs`, `schemas/README.md`, the five
   generated `schemas/v1/` responses, `README.md`, `CHANGELOG.md` and
   `docs/adr/0033-qwen-image-inference.md`.
2. **Compare Qwen inference with Q1 captures and document GPU review** —
   `crates/qwen-image/tests/model.rs`, `tests/support/reference.rs`,
   `docs/validation/Q3-qwen-image-inference.md`,
   `docs/provenance/sessions.md` and `PLAN.md`.
