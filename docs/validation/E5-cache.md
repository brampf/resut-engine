# E5 direct cache validation

CPU candidate `53ab280` on `m/e5-cache-models`, based on `e4d2d71`.
The [decision](../adr/0031-hugging-face-cache.md) covers verification,
model ownership and the buffered fallback.

## CPU tier

Rust 1.99.1, headless MLX. From the repository root with native inputs
prepared, use a separate CPU target and an empty cache for the suite.

```sh
(
  set -e
  export RESUT_CPU_ONLY=1 CARGO_TARGET_DIR="$PWD/build/target"
  export HF_HUB_CACHE="$PWD/build/empty-hub"
  unset RESUT_GPU_TESTS
  . ./tools/native/env.sh
  cargo fmt --check
  cargo clippy --locked --workspace --all-targets -- -D warnings
  cargo clippy --locked --workspace --all-targets --no-default-features -- -D warnings
  for feature in profiling diagnostics; do
    cargo clippy --locked --workspace --all-targets --no-default-features --features "resut/$feature" -- -D warnings
  done
  cargo test --locked --workspace --no-fail-fast
  cargo run --locked -p resut-contracts --features schema --example export_schemas -- build/e5-schema-v1
  cargo run --locked -p resut-contracts --features schema --example export_schemas -- build/e5-schema-v2 2
  diff -ru schemas/v1 build/e5-schema-v1
  diff -ru schemas/v2 build/e5-schema-v2
)
```

Formatting and all four Clippy variants passed. The workspace passed
110 tests with 27 ignored. All 22 regenerated schemas matched. Tests
used synthetic weights, isolated roots and stub transfers. They exercise
the three runtime dtypes and recipes, file changes during buffered and
clone-backed loads, live inventory and admission, packed derivation,
concurrent publication, interrupted retries and no-replace conflicts.
The cross-volume copy routine was exercised directly in a temporary
directory. Actual storage on separate volumes remains unmeasured.

A release CPU CLI with private roots in the build directory ran
`model list --store-root "$RESUT_MODEL_STORE_ROOT" --rehash --events jsonl`
against the real cache read-only. It emitted 117 progress records and
finished in 23.58 seconds across all three pins. A repeated list with
`--json` matched the initial inventory. A separate pair of ordinary lists
took 24.618 and 0.009 seconds. Filesystem cache state was uncontrolled.
Each individual inspection reported `available` and zero Engine-owned
model bytes.

| Model | Verified shared bytes | Active runtime payload bytes |
| --- | ---: | ---: |
| FLUX.2 Klein | 15,980,131,745 | 14,078,506,566 |
| Z-Image | 32,848,305,533 | 20,251,977,862 |
| FLUX 3 Klein | 20,321,000,992 | 17,192,461,452 |

The payload column is calculated from pinned tensor roles. It is an
admission input, independent of RSS or physical footprint.

## Open real-cache CPU comparison

Run separately with authorized snapshots and enough temporary space
for one converted shard. The ignored test compares every active tensor
against the existing converter and discards each temporary shard.

```sh
(
  set -e
  export RESUT_CPU_ONLY=1 CARGO_TARGET_DIR="$PWD/build/target"
  unset RESUT_GPU_TESTS
  . ./tools/native/env.sh
  cargo test --locked --release -p resut-model-store real_cache_active_tensors -- --ignored --nocapture
)
```

## Open GPU comparison

Only after owner confirmation on the reference Mac, supply absolute
paths in `RESUT_BASELINE_CLI` for the current 0.3.0 Standard executable
and `RESUT_BASELINE_STORE` for a legacy store with all three BF16
conversions. Each CLI needs its matching sibling daemon and Metal
library. Use the same native inputs, default budget and configured Hub
cache. Keep the system otherwise idle. Build E5 in a separate Metal
target and run all three comparisons under the shared lock.

```sh
(
  set -e
  unset RESUT_CPU_ONLY
  . ./tools/native/env.sh
  cargo build --locked --release -p resut --bins --target-dir build/e5-metal
  cp "$MLX_RS_METAL_PATH/mlx.metallib" build/e5-metal/release/
  export RESUT_CANDIDATE_CLI="$PWD/build/e5-metal/release/resut"
  export RESUT_GPU_TESTS=1
  lockf -k "${RESUT_GPU_LOCK:?}" sh tools/e5-compare
)
```

[The comparison script](../../tools/e5-compare) starts a fresh daemon for
each old and new run. Each E5 run has an empty private store. It checks
the selected source, measures inspection separately and requires a cache
miss for the first job. It compares exported PNGs byte for byte with
`cmp` for the three checked-in 256×256 pear requests. Any mismatch fails
the run. Keep the printed results directory under ignored `build/`.

Compare `metrics.txt` for host model-load nanoseconds, daemon peak RSS,
post-job resident bytes from `ps` and MLX counters. Inspect
`footprint.txt` for current and peak physical footprint if `vmmap` is
permitted. Compare `inspect.time` and `generate.time` for wall times.
FLUX 3 widens weights during the generation stages, so its load metric
alone omits that work. Cold means a fresh daemon with no resident model.
No system file caches are purged. Repeat the command for additional
samples before drawing performance conclusions.
