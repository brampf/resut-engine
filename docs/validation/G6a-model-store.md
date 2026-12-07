# G6a model store acceptance

The offline model tier ran on the reference Mac mini with Apple M5 Pro
and 64 GB, arm64 macOS 27.2.1 (26B131), Rust 1.99.1, and the workspace-write
sandbox. The implementation is commit `3ad79970848331aa6850e045a822d8b3d8cd05ba`.
The release CLI was built with `. ./tools/native/env.sh` and
`cargo build --locked --release -p resut` using the pinned local native inputs.

| Check | Observed result |
| --- | --- |
| Snapshot preflight | The 19-file snapshot at the pinned revision matched the cached Hub tree. All seven weight SHA-256 digests matched the approved handoff. Of the 12 ancillary files, 11 matched their Git blob IDs and one matched its LFS SHA-256. |
| Real import and conversion | The release CLI imported all 19 originals in 17.33 s and converted six shards with 1,045 active BF16 tensors in 19.74 s. Conversion recorded 521 FP32-to-BF16 casts. A separate inspect rehashed the store and returned the same conversion manifest. |
| AT-06 interruption | SIGKILL stopped conversion with 71,323,200 bytes in the first staged shard. It produced no success output or committed conversion. List reported the verified originals with state `absent` and 32,848,305,533 store bytes. Retrying reclaimed the stage and published the conversion. |
| AT-06 shard faults | The real Z-Image catalog rejected a missing shard, a same-size shard with a modified tensor shape, and a shard with a flipped payload bit. All three returned `integrity_failed` with the first text-encoder shard as the error field. The failure sources used an isolated flat copy with size-only stand-ins for later weight files, which the CLI never reached. No revision or import stage was left in that store. |
| Catalog and G5a compatibility | Both models were absent in a new root. After conversion Z-Image was available and FLUX was absent. The final root includes an independent copy of the previously converted FLUX entry, made with `cp -cRp`. List rehashed both entries and reported both available, also across two one-item pages. The FLUX inspect document matched the retained G5a conversion receipt byte for byte. |
| Machine contract | The independent JSON Schema validator and strict Rust decoding accepted the real G6a receipts and shard errors and the retained G5a receipts with the unchanged G4 schemas. |
| Pure checks | `cargo fmt --check` and `cargo clippy --workspace --all-targets -- -D warnings` passed. The nine `resut-model-store` tests passed independently, including original FLUX cases, exact cast bits, conversion reinspection and removal. The CLI, local daemon transport, contracts and domain-purity tests passed before the workspace run reached FLUX exact tests. |
| Workspace suite | `cargo test --workspace` failed in the existing `packed_positions_and_schedules_match_all_three_cases` and `serialized_small_case_noise_preserves_the_original_bf16_bits` tests. MLX array initialization reported `[metal::load_device] No Metal device available`. The workspace run stopped at that test binary. |
| G5c model acceptance | Pending. The reviewer must run the full workspace suite and the opt-in public FLUX daemon acceptance with Metal access on the reference Mac. |

## Storage

| Z-Image output | Logical bytes | Allocated KiB |
| --- | ---: | ---: |
| Originals | 32,848,305,533 | 32,120,096 |
| Conversion | 20,252,118,470 | 19,824,988 |
| Total | 53,100,424,003 | 51,945,084 |

Logical bytes sum the manifest assets. Allocated sizes are from
`du -sk` on the two directories and include the converted manifest.
The total is about 49.5 GiB. Free space was about 80.1 GiB after acceptance.

| Converted shard | Bytes | SHA-256 |
| --- | ---: | --- |
| Text encoder 1 | 3,957,900,864 | `1d21417f7b4a61de9ae48739f634a6c97c3100321c73ee32913852c1c3c5ad57` |
| Text encoder 2 | 3,885,213,056 | `87b8381cd6fc6a500ae0f9f66be1bcf16ae48f7359d4fdb6a17a93a09aafbb09` |
| Transformer 1 | 4,986,868,416 | `cf438731c52f76454fba63e52394891ac56dae0476e78a056e2377b10b80f39f` |
| Transformer 2 | 4,986,878,528 | `592b9a4b7b99c8d4c6bbd21cd5082afc94448b20282c9f39d21cb4accda9f900` |
| Transformer 3 | 2,336,151,296 | `6b1b2ae86ddb9eccf2bc524cbfd88abfce4ec5b101b86262aa5f9007cac7c0dc` |
| VAE | 99,106,310 | `bdc797d83083a16bffb22d88484b9aa330e27739e4014d853939c073fd2512f3` |

## Replay

The verified entries are retained in `build/g6a-model-store`. The local
drivers `build/g6a-acceptance.sh` and `build/g6a-negative.sh` capture
receipts under `build/g6a-evidence`. Use a fresh store root for another
interruption trial. Validate the retained machine replies with:

```sh
. ./tools/native/env.sh
RESUT_G6A_EVIDENCE="$PWD/build/g6a-evidence" \
  cargo test --locked -p resut --test model_cli z_image_bundle_outputs -- --ignored
RESUT_G5A_EVIDENCE="$PWD/build/g5a-evidence" \
  cargo test --locked -p resut --test model_cli real_bundle_outputs -- --ignored
```

## Milestone record

Moved verbatim from `PLAN.md` on 2026-12-07 (last full version at commit
`c5b8643`); only heading levels and relative links were adjusted. Requirement
IDs, decisions, candidates and review wording are unchanged.

### G6a — Model store and conversion for Z-Image-Turbo

- **Status:** done (Claude review 2026-12-06: approved; merged to `main`) · **Role:** Codex implementation session · **Branch:** `m/g6a-zimage-store`
- **Outcome:** `resut model list|inspect|import|convert|remove` handles the pinned
  Z-Image-Turbo snapshot from the local Hugging Face cache, offline, next to the FLUX
  bundle in the same central store.
- **Do:** turn the single hard-coded FLUX catalog into a catalog of pinned bundles
  (per-model manifest per MOD-002: revision, SHA-256, roles, shapes/dtypes, license);
  Rust-native ingestion of the Z-Image files; conversion to the documented MLX
  representation with the G3a precision decision (transformer stored FP32 in the
  checkpoint, converted to BF16 for the reference profile; record source dtype and
  cast per tensor, MOD-004); immutable originals, atomic publication, locking and
  checksum verification reused from G5a (MOD-006/007); FLUX store layout and
  conversion revision unchanged, so `build/g5a-model-store` stays valid.
- **Acceptance:** real import + convert of the pinned snapshot on the reference Mac
  into an isolated store root (disk: ~23 GiB cache now; record originals + conversion
  size, 130 GiB free at planning time); AT-06 negative cases (corrupt, missing,
  mismatched shard) for the Z-Image bundle; interrupted conversion never listed;
  both models listed with correct states; existing FLUX store tests and G5c
  acceptance still pass; machine output matches the G4 schemas.
- **Stop:** if the snapshot in the cache does not match the pinned revision or a file
  hash, report and stop (no download, no substitution). If the model license or a
  file role is unclear, stop for the user.
- **Candidate:** `3ad79970848331aa6850e045a822d8b3d8cd05ba`.
  [G6a verification](G6a-model-store.md) records the offline
  model tier, AT-06 faults and SIGKILL recovery, machine schema checks, and
  G5a compatibility. Formatting, all-target Clippy and the focused store
  suite passed. The full workspace run reached two existing FLUX exact
  tests that could not initialize MLX in the sandbox. The reviewer must
  run `cargo test --workspace` and the G5c public daemon GPU acceptance on
  the reference Mac with Metal access before closing the gate.
- **Review:** approved by Claude on `3ad7997` (+ record `d0ed3bc`), no blocking
  findings. The sandbox blocker is resolved: the reviewer ran, on the reference Mac
  with Metal, `cargo fmt --check`, all-target Clippy, `cargo test --workspace` (all
  pass, incl. the two FLUX exact tests), the GPU BF16 check, `verified_store_smoke`,
  `public_flux_daemon_acceptance` (release) and the `z_image_bundle_outputs` schema
  replay; `resut model list` on `build/g6a-model-store` lists FLUX and Z-Image
  `available` after a full rehash (29 s). Source checks: one bundle catalog in
  `resut-model-store` (no second store), tensor roles read from `docs/specs/`,
  FP32→BF16 round-to-nearest-even with NaN quieting, casts recorded per tensor,
  FLUX revision 1 layout untouched. Follow-ups: (1) keep `build/g6a-model-store`
  (Z-Image 49.5 GiB, plus an APFS clone of the FLUX entry) for G6b/G6c, and
  `build/g5a-model-store` until G6c decides which store acceptance uses; (2) disk is
  down to ~81 GiB free; (3) offline list/inspect still rehash every entry (now 29 s
  for both models); the daemon caches, so this matters only for the CLI's offline path.
