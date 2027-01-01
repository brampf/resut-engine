# Q2 · Qwen-Image-2.1 store and CPU inputs

**Review pending.** Branch `m/q2-qwen-image`, base `6c9d62c`. Git denied
the index lock. The uncommitted code and test candidate has SHA-256
`0845e48f189f52d33dabdf5a52bb96ddc0796797d610580fab0d78448a673e26`.
Reproduce it before committing with the following command.

```sh
{
  git diff --name-only 6c9d62c -- Cargo.toml Cargo.lock crates
  git ls-files --others --exclude-standard -- crates
} | LC_ALL=C sort | xargs shasum -a 256 | shasum -a 256
```

[ADR 0032](../adr/0032-qwen-image-inputs.md) covers MOD-001–007 and
GOV-001–004/006. The [Q1 contract](../specs/qwen-image-2.1.md) defines the
inputs. No adapter, public catalog entry, schema change, new third-party
dependency or reference tolerance was added.

## Store

The [catalog receipt](../../swift/Sources/ResutEngine/Assets/qwen-image-assets.json)
binds the [27 Q1 assets](../specs/qwen-image-2.1-assets.json) to their
roles and includes eight shared Xet backing names observed on the pinned
cache links. The 33,131,616,761 bytes include all inactive payloads.
Both weight indexes and all seven headers matched the
[role table](../specs/qwen-image-2.1-tensor-roles.tsv). All 20 non-weight
files passed their SHA-256 checks. The full weight hashes await Claude.

| Component | All tensors | Active tensors | Active bytes |
| --- | ---: | ---: | ---: |
| Language BF16 | 750 | 397 | 15,136,802,816 |
| Denoiser BF16 | 297 | 297 | 14,230,249,472 |
| Decoder FP32 | 238 | 128 | 1,012,281,936 |
| Total | 1,285 | 822 | 30,379,334,224 |

The cache path rechecks the tokenizer and configuration bytes from verified
descriptors. Explicit imports keep the mixed-dtype recipe. Removing private
originals retains 17 runtime files totaling 15,903,645 bytes. Synthetic
tests exercised flat and cache input paths, the portable private name for
`.gitattributes`, missing files, config mutation after verification, active
byte equality against conversion, runtime retention, refusal of network
transfer and packed precision, and the missing-model notice.

## Loading budget

`CacheInfo::weight_bytes` matches the Q1 active payload exactly.
`QWEN_LOAD_TEMPORARY_BYTES` adds a separate floor for the fallback path.
The existing buffered loader preallocates one typed input vector, checks
the shared identity and copies into MLX before moving to the next tensor.
The largest vector is the 151,936 × 4,096 BF16 embedding, 1,244,659,712
bytes. Allow another 1,048,576 bytes for the chunk reader. Together with
the payload this gives **31,625,042,512 bytes** before mapping prefixes,
runtime assets, tokenizer allocations, allocator cache, other residency
and inference workspace. This is a calculation. No peak was measured.
Q3 must include the scratch allowance when it introduces admission.

## CPU checks

Rust and Cargo 1.99.1, Xcode 27.3. Source `tools/native/env.sh` after native
setup. Set `CARGO_TARGET_DIR=build/target`, `CARGO_PROFILE_DEV_DEBUG=0`,
`CARGO_INCREMENTAL=0` and `RESUT_CPU_ONLY=1`. Leave `RESUT_GPU_TESTS`
unset. The workspace checks used an isolated empty Hub cache.

- `cargo fmt --check` passed. Workspace Clippy passed with `-D warnings`
  for default and no-default features, each with and without `--all-targets`,
  plus all targets with no defaults and each of `resut/profiling` and
  `resut/diagnostics`.
- `cargo test --locked --workspace --no-fail-fast` passed 125 tests.
  Adding `--no-default-features` passed 123. Each ignored 30.
- Both [schema exports](E5-cache.md#cpu-tier) matched all 22 documents.
  All four [release feature sets](https://github.com/brampf/resut-engine/blob/swift-migration-evidence/README.md#choose-a-build-variant)
  built sequentially with the shared target and headless MLX. Version
  reports identified each variant. Empty-store model lists had identical
  bytes and only the three existing models.
- Separate CPU checks against the authorized tokenizer and headers passed.
  All five requests matched rendered IDs, validity, absolute and joint
  positions, retained counts, packed noise digests, all 41 FP32 sigmas,
  40 FP32 times and 40 BF16 model times. Tests checked the compact mask
  against the specified grouping. Both serialized draws replayed exactly.
  The input suite passed in debug and release. Boundary cases include
  8,191 and 8,192 retained tokens, literal special tokens, NFC, empty and
  whitespace inputs, placeholder rejection and misaligned dimensions.

For the bounded checks, restore the normal Hub lookup and set
`RESUT_QWEN_TOKENIZER` to the authorized pin's `processor/tokenizer.json`.

```sh
cargo test --locked -p resut-model-store --lib download::qwen_tests::snapshot_headers -- --exact --ignored
cargo test --locked -p resut-qwen-image -- --include-ignored
cargo test --locked --release -p resut-qwen-image -- --include-ignored
```

The seeded CPU draw uses the low 32 seed bits and eight low bits per
MT19937 word. In groups of 16, round the Box–Muller log, radius, phase,
sine, cosine and samples to BF16. Preserve positive zero. Pack the
channel-major draw into 64 features per image token. Seeds differing
only above bit 31 share a stream. Use realized samples for stage replay.

## Claude's full snapshot check

Run with the normal authorized cache. The test forces a fresh hash of
every file and rechecks the namespace. It lists all active names, roles,
shapes, dtypes and byte lengths from the verified shards. Only a temporary
private receipt is written. No import, conversion, weight arrays or GPU
are needed. The implementer built and listed this test without running it.

```sh
CARGO_TARGET_DIR=build/target CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 \
  cargo test --locked --release -p resut-model-store --lib \
  download::qwen_tests::real_snapshot -- --exact --ignored --nocapture
```

## Q3 handoff

Connect the real adapter and build features before extending
`pinned_models!`. Wire the local acquisition notice and retained-token
admission into the daemon. Encode all language rows before dropping 14,
use the final pre-norm state and keep the decoder in FP32. Validate the
BF16 Euler boundaries and first-three-channel RGB against independent
trained captures. Claude owns technical review, full-cache and GPU runs.
No trained inference, image parity, peak-memory or quality claim follows
from this CPU evidence. Reference tolerances and public release clearance
remain open.
