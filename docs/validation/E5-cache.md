# E5 direct cache validation

Reviewed candidate `c67cf4d` on `m/e5-cache-models`, based on `e4d2d71`.
The follow-up below covers the working-tree corrections.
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

## Independent review and CPU follow-up

Claude accepted the architecture of `c67cf4d` and identified a blocking
late decoder read from the shared FLUX 3 VAE. The implementation now
isolates all active shards where supported. The reviewer also reported
that cloning, unlinking, mapping and unmapping 64 MiB and 1 GiB files
left the source ctime unchanged.

After the corrections, formatting, four Clippy variants and all 22
schema comparisons passed. The headless workspace passed 117 tests
with 27 ignored. Temporary-cache tests covered the following cases.

- A buffered FP32 decoder retains its bytes after chmod and deletion.
  A forced no-clone read rejects identity changes and truncation.
- Sweeping unlocked Hub partials leaves private staging resumable.
  The retry waits for the blob lock and reclaims only its own copy.
  Stray partials beside a complete blob leave inventory unchanged.
- A failed file open produces one error row. Another verified pin stays
  available. Live and offline list and capabilities retain the catalog.
- Missing snapshots, missing required files, reusable loose blobs and
  partially populated plans have distinct documented signals and limits.

No real cache access, real-weight daemon or GPU work was performed in
this follow-up. The cross-volume routine and no-clone fallback were
tested locally without a second physical volume.

## Reviewer-run real-cache CPU comparison

On `c67cf4d`, the independent reviewer ran `real_cache_active_tensors`
against the authorized cache in **72 seconds**. Every active tensor was
byte-identical to the existing conversion.

| Model | Identical active tensors |
| --- | ---: |
| FLUX.2 Klein | 609 / 609 |
| Z-Image | 1,045 / 1,045 |
| FLUX 3 Klein | 811 / 811 |

This evidence predates the isolation changes. The implementation
session reran synthetic comparisons only.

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

[The comparison script](https://github.com/brampf/resut-engine/blob/swift-migration-evidence/tools/e5-compare) starts a fresh daemon for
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

## Reviewer-run GPU comparison

On 2026-12-20, after owner approval, the reviewer ran `tools/e5-compare`
once under the shared GPU lock on the reference Mac. The baseline was the
clean Standard build of 0.3.0 at `c32c932` with all three BF16
conversions. The candidate was the clean Standard build at `bb9fe9f` with
an empty private store. Each trial used a fresh daemon and its pear
fixture. Both inputs had been read before loading, so filesystem cache
state was warm. All three PNG pairs are byte-identical.

| Model | PNG SHA-256 prefix | Load, old → new | First verification, new | Request, old → new |
| --- | --- | ---: | ---: | ---: |
| FLUX.2 Klein | `03355bb3` | 11.50 → 1.14 s | 5.33 s | 13.33 → 4.16 s |
| Z-Image | `288d8b89` | 18.87 → 4.38 s | 10.90 s | 21.34 → 7.35 s |
| FLUX 3 Klein | `120bedf9` | 5.74 → 0.08 s | 6.75 s | 19.49 → 15.30 s |

The old path verified its private conversion on every cold load. The new
path checks file identity against its receipt and hashes only on a miss.
FLUX 3 loads its components in stages during the request, so its load
figure covers verification and setup only.

| Model | Physical footprint after the job, old → new | Peak, old → new |
| --- | ---: | ---: |
| FLUX.2 Klein | 7.8 → 8.2 GB | 8.1 → 8.6 GB |
| Z-Image | 19.4 → 20.2 GB | 19.7 → 20.6 GB |
| FLUX 3 Klein | 0.60 → 0.59 GB | 18.8 → 18.8 GB |

Figures are as printed by `vmmap`. MLX peak counters differ by less than
5 MB. The footprint of the two retained models is 0.4–0.9 GB higher. The
cause was not investigated. These are single runs, without a timing or
memory distribution. Private stores stayed empty.

## Delayed APFS ctime during weight loading

The instrumented `97fccd1` baseline failed in 4 of 60 model-store
library runs at default parallelism. Two failures were in the FLUX 3
decoder test and two in the snapshot layout test. Only ctime changed.
Device, inode, size, mode and mtime were equal. A controlled clone
release with unchanged shard bytes reproduced the same error at load
and at the late shared direct read. A subprocess probe observed
ctime-only updates 309–554 ms after release in five of six trials.
All six held-clone controls stayed stable for 600 ms.

A cold cache load can race with a previous load releasing a sibling
clone, including when separate processes share the Hub. The buffered
fallback can also race after the header has been parsed, including
during a late decoder read. Mapped and buffered private clones are
independent after isolation. Store conversions write their active
shards into new inodes and retain their strict identity checks.

The loader retains all receipt fields. On a ctime-only mismatch it
hashes the replacement clone or the shared descriptor once against the
catalog, under the existing deadline. A shared read restarts under the
verified identity before publishing any data. Unchanged identities
require no additional hash or copy.

The candidate passed all 60 model-store library runs (48 tests per
run, five opt-ins ignored). The headless workspace passed 160 tests
with defaults and 158 without defaults, with 35 opt-ins ignored in
each. Formatting and all four Clippy configurations above passed.
Both regenerated schema sets matched. The tests used synthetic shards
and an empty Hub.
