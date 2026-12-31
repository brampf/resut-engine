# N3 · FLUX 3 Image Klein store and exact CPU inputs

**Reviewed and accepted, 2026-12-19.** [Review](#independent-review). Built on
`m/n3-flux3-store` from `84268e5`. Implementation patch SHA-256
`33028759c87836546e79d70bbaea4fa8bed9e6e74e5ffd0cc063589f1a5ec922`
covers the workspace manifests and crates. Claude owns independent review
and the real conversion. The public catalog still contains only the two
existing models. No FLUX 3 inference or public acquisition is available in N3.

## Store and acquisition

MOD-001–007 and GOV-001–004/006. [ADR 0026](../adr/0026-flux3-local-store.md)
records the local-only policy and conversion revision. The
[receipt](../../swift/Sources/ResutEngine/Assets/flux3-assets.json) matches all 26
[N1 files](../specs/flux3-image-klein-assets.json) and adds the verified
snapshot link names. Both indexes, the sizes and SHA-256 values of the
21 small files, and the five weight headers passed. Deliberately changing
either index's total or shard mapping failed validation. The header test
never streams weight payloads. Its projection uses the actual input
offsets and production output header serializer.

| Component | Original / active tensors | Payload bytes | Header bytes | Converted bytes |
| --- | ---: | ---: | ---: | ---: |
| Language BF16 | 713 / 353 | 7,237,484,544 | 45,952 | 7,237,530,496 |
| Transformer BF16 | 359 / 316 | 9,756,494,848 | 38,272 | 9,756,533,120 |
| VAE FP32 | 251 / 142 | 198,482,060 | 15,744 | 198,497,804 |
| Total | 1,323 / 811 | 17,192,461,452 | 99,968 | 17,192,561,420 |

All five shards have active tensors. The projection matches N1 including
the length prefixes, compact JSON and alignment spaces. The preflight
estimate of 17,198,752,908 bytes reserves one MiB per shard plus one MiB
for the manifest. The 26 originals occupy 20,321,000,992 logical bytes.
Removing originals keeps 7,100,068 bytes in 11 runtime files, for
17,199,661,488 asset bytes with the conversion. These counts exclude
Engine manifests, locks, temporary files and filesystem allocation.

The [FLUX Kommunity License v1.0](https://huggingface.co/black-forest-labs/flux-3-image-klein/blob/3b767ff9b5261d71645e2ec49d87d298d955238d/LICENSE.md)
limits non-commercial use and permits commercial output generation only
for qualifying users below USD 5 million gross annualized revenue including
affiliates, subject to §2(e) filtering or review and disclosure conditions.
The text encoder and tokenizer carry Apache-2.0 terms. Review the
[gate](https://huggingface.co/black-forest-labs/flux-3-image-klein) and
[N1 inventory](../provenance/license-inventory.md#n1--flux-3-image-klein)
before acquisition. Authorization belongs to the user. Release clearance
remains separate from the Engine's MIT license.

## CPU checks

Rust and Cargo 1.99.1, Xcode 27.3. Source `tools/native/env.sh`, set
`CARGO_TARGET_DIR=build/target`, `CARGO_PROFILE_DEV_DEBUG=0` and
`CARGO_INCREMENTAL=0`, and leave `RESUT_GPU_TESTS` unset.

- Formatting and workspace Clippy with warnings denied passed for default
  and no-default features, each with and without `--all-targets`.
  Both schema exports matched all 22 checked-in documents byte for byte.
- `RESUT_CPU_ONLY=1 cargo test --locked --workspace --no-fail-fast --target aarch64-apple-darwin`
  passed 91 tests with 24 ignored. The explicit target kept the headless
  MLX build in its own subtree. Metal was disabled for that suite.
  Synthetic tests include wrong or absent cache files, online and packed
  refusal before mutation, local import, an unused shard, exact FP32 bytes,
  originals removal and rejection of altered retained configuration and tokenizer.
- All four README release feature sets built with the shared target.
  Cargo's emitted executables, CLI variant, features and binary digest
  matched each build. Each empty-store list and both inspections matched
  the pre-change CLI byte for byte. The FLUX 3 plan remains outside the
  public registry. No existing model store was converted or modified.
- The [input fixtures](../../tests/fixtures/reference/flux3-image-klein-inputs.json)
  passed in debug and release, including the authorized tokenizer opt-in.
  All four cases matched token IDs, masks, Qwen positions, both FP32
  coordinate digests and packed BF16 noise digests. Both small noise
  binaries replayed exactly. All 17 FP32 sigmas, 16 FP32 times and 16 BF16
  source/destination pairs matched. Tests cover literal padding tokens,
  padded-query causality, 80-slot boundaries and refusal at 8,193 tokens.

For the two extra CPU checks, set `RESUT_FLUX3_SNAPSHOT` to the authorized
pinned snapshot directory. No inference runs.

```sh
cargo test --locked -p resut-model-store safetensors::flux3_snapshot_headers -- --exact --ignored --nocapture
RESUT_FLUX3_TOKENIZER="$RESUT_FLUX3_SNAPSHOT/text_encoder/tokenizer.json" \
  cargo test --locked -p resut-flux3 -- --include-ignored
```

## Coordinator conversion

**Pending.** Use a fresh, nonexistent store path outside the cache. The test
reads the normal Hugging Face hub cache using the Engine's existing lookup
order. It verifies the local sources before publishing, converts, prints the
five hashes, checks tensor and byte totals, then performs an uncached
inspection with full rehashing. It removes only the new store's originals
and repeats the inspection against the same conversion manifest. Keep the
resulting private store for N4.

```sh
. ./tools/native/env.sh
export CARGO_TARGET_DIR=build/target CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0
RESUT_FLUX3_STORE_ROOT="$PWD/build/n3-flux3-store" \
  cargo test --locked --release -p resut-model-store --lib \
  download::flux3_tests::flux3_real_conversion -- --exact --ignored --nocapture
```

Allow roughly 1–3 minutes after compilation on a local SSD, extrapolated
from [G6a](G6a-model-store.md) and the repeated digest passes. This is an
estimate. Budget 36 GiB free for a byte-copy import including temporary
overlap, or about 17 GiB if all eligible sources clone on APFS. The existing
cache and compilation space are additional. Record elapsed time, store
sizes and the five actual SHA-256 values at review. No GPU or model run
was performed by the implementer.

## N4 handoff

Connect the real adapter and its feature wiring before adding
`Flux3 => FLUX3, resut_flux3;` to `pinned_models!`. Use the verified
`runtime_paths` tokenizer and its sibling configuration, including after
original removal. Use the actual padded text length for admission. Encode
the entire literal prompt before generation, reject over-limit inputs and
guidance, and retain every padded query in the denoiser. The reference
uses 16 steps. Compute Euler differences from FP32 sigmas.

The host draw uses MT19937 with the low 32 seed bits, Box–Muller groups
of 16, FP32 normals and one BF16 rounding in feature-major grid order
before packing. The phase rounds after multiplication by 2π. Sine and
cosine are evaluated widened and rounded to FP32 before scaling. Fixture
parity covers the four recorded cases on this platform. Seeds differing
only in the high word share a stream. Use realized noise for stage replay.
The adapter still needs measured admission and the separate teacher-forced
decision in the frozen N1 record. No tolerance changed.

## Independent review

Claude reviewed code, tests and records at `2309c3a` and found no blocking defect. On the M5 Pro,
64 GB, macOS 27.3, 91 workspace tests passed with 24 ignored, and the tokenizer check against the
authorized file passed for all four prompts. The real import and conversion passed in 43.4 s,
including both full rehashes and the removal of the originals. Free space fell by about 17.2 GB.

```text
2cbeecce06dd0465755fe65862cd9758845cd94ce97f1e53bcc69a0999bf91bf  converted/text_encoder/model-00001-of-00002.safetensors
4ded68c1240209e7837b94a04d5ec5fe80170a3a383d2acff71c567cce1eeda4  converted/text_encoder/model-00002-of-00002.safetensors
18a03f0d2a2c7e0863fe0edce50fdc57d968680a073fc4251e86b42320e6717b  converted/transformer/diffusion_pytorch_model-00001-of-00002.safetensors
356b3b3af1e36617101c0d8e8f9a5687d05b070b954cff98726cf6b19541fc55  converted/transformer/diffusion_pytorch_model-00002-of-00002.safetensors
3713302a385ca14153d02bfe40f21cff741d78f71f4b1803b3bb0738298d8129  converted/vae/diffusion_pytorch_model.safetensors
```

Open point for N4, not blocking: the contract accepts 64-bit seeds, while the reference draw uses the
low 32 bits. Document this for users, since two seeds that differ only above bit 31 give the same image.
