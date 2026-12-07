# G5a model store acceptance

The pure tier and offline model check ran on the reference Mac mini
(M5 Pro, 64 GB), arm64 macOS 27.2.1, with Rust 1.99.1. The session used the
workspace-write sandbox. The default macOS store layout was exercised through
an isolated test home. The real store used `build/g5a-model-store`. Live
MLX loading and Metal dispatch remain G5b checks.

## Checks

| Check | Observed result |
| --- | --- |
| Pure tier | `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings` and `cargo test --workspace` passed. The workspace ran 21 tests. |
| AT-06 negative cases | Fixtures rejected missing or wrong-size shards, a mismatched tensor shape, malformed Safetensors ranges, duplicate header entries, and same-size payload corruption. A damaged conversion could not be listed as available. An interrupted staged conversion was ignored and reclaimed on retry. |
| Real import and conversion | 18 pinned original files imported. The release CLI converted four shards containing 609 active BF16 tensors. The final model was available. |
| Real process interruption | SIGKILL stopped conversion after its first staged shard reached 71,329,536 bytes at the recorded sample. There was no success output or committed conversion. List reported the verified originals with state `absent`. |
| Real concurrent retry | Two simultaneous conversion processes returned byte-identical manifests. A separate inspect rehashed the store and returned the same manifest. A separate OpenSSL SHA-256 pass over the four converted files matched all manifest digests. |
| Removal | The preceding trial store was removed using the release CLI. Its receipt showed state `absent`, zero store bytes and a null manifest. The final acceptance rebuilt and retained the store. |
| Machine contract | The independent JSON Schema validator and strict Rust decoding accepted the captured real list, inspect, import, convert and remove documents. Pure CLI tests also validated structured errors and exit codes. The G4 schemas apply unchanged. |

## Replay

Build with `cargo build --locked --release -p resut`. Follow the README model
commands with `--json --store-root "$PWD/build/g5a-model-store"` to replay
the import and conversion. For a fresh interruption check, start conversion
in a separate process, wait for
`models/flux2-klein-4b/<revision>/pending-conversion/text_encoder/model-00001-of-00002.safetensors`
to grow, then send SIGKILL to that process. List before retrying or launching
the two concurrent conversion commands.

The session retained the replay command file under `build/g5a-acceptance.sh`
and real CLI receipts and timing logs under `build/g5a-evidence/`.
Validate those receipts with:

```sh
RESUT_G5A_EVIDENCE="$PWD/build/g5a-evidence" \
  cargo test --locked -p resut --test model_cli real_bundle_outputs -- --ignored
```

| Converted shard | Bytes | SHA-256 |
| --- | ---: | --- |
| Text encoder 1 | 4,967,215,360 | `f797089963befe6a9cefd2e56fd0d47c7fa26c9fb3dc634efd56efc193b82441` |
| Text encoder 2 | 1,260,995,264 | `df4ca3c7a2a30456fb40e72ebe73f9285f586487bd3c8975539c36d818f363d5` |
| Transformer | 7,751,109,760 | `2106d6e3c84f45592de23a3bd239796a5ac4310a730481b8169828dc2cf5bd8c` |
| VAE | 99,256,710 | `9149434a6d9659dff155ab88732defc63b7da89065463eb846f6a3fcd0cbf36f` |

The accepted store contains 30,058,708,839 logical asset bytes. Allocated
store space was 15,640,268 KiB after import and 29,415,192 KiB (28.1 GiB)
after conversion. Final free disk space was approximately 75.5 GiB.
Retain `build/g5a-model-store` for G5b so it can load the verified
conversion directly.

## Milestone record

Moved verbatim from `PLAN.md` on 2026-12-07 (last full version at commit
`c5b8643`); only heading levels and relative links were adjusted. Requirement
IDs, decisions, candidates and review wording are unchanged.

### G5a — Model store and conversion for FLUX.2 Klein 4B

- **Status:** done (Claude review 2026-12-06: approve after one fix; merged to `main`) · **Role:** Codex implementation session · **Branch:** `m/g5a-model-store`
- **Outcome:** `resut model list|inspect|import|convert|remove` works for the pinned FLUX
  bundle from the local Hugging Face cache, offline, into a central Resut model store.
- **Do:** manifest per MOD-002 (revision, SHA-256, roles, shapes/dtypes, license);
  Rust-native Safetensors ingestion and documented MLX representation (MOD-003, no Python);
  immutable originals, atomic completion, locking, checksum verification (MOD-006);
  disk use and explicit acquisition only (MOD-007); store under the
  `de.brampf.resut.engine` namespace with an injectable root for tests.
- **Acceptance:** import + convert of the real bundle on the reference Mac; corrupted,
  missing or mismatched shards rejected with precise errors (AT-06); interrupted
  conversion never listed as valid; concurrent operations do not corrupt the store;
  machine output matches the G4 schemas.
- **Candidate:** `c31e7df676886ec54dd2fad4d839d7c022890e57`.
  [Store ADR](../adr/0009-offline-flux-model-store.md) and
  [acceptance evidence](G5a-model-store.md).
- **Review follow-up:** review of `7574f5a` found that Serde accepted positional
  arrays for nested structs. The revised candidate rejects them on the strict
  JSON path and preserves duplicate-member rejection. The regressions cover
  ClientHello, IPC commands with tagged enums, and persisted model manifests.
- **Checks:** pure tier on the reference M5 Pro Mac with Rust 1.99.1.
  `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`
  and `cargo test --workspace` passed (22 tests). The original offline model
  check on `7574f5a` imported all 18 pinned files and converted 609 BF16
  tensors into four Safetensors shards. SIGKILL left only uncommitted
  output. Concurrent retries returned identical manifests and independent
  SHA-256 checks matched all four converted files. The revised candidate
  re-read and verified the retained store and produced a byte-identical
  inspect receipt. The real CLI receipts passed the G4 schemas.
- **Disk and limits:** `build/g5a-model-store` holds 30,058,708,839 logical
  asset bytes and occupies 28.1 GiB. Keep it for G5b. The default macOS layout
  was tested using an isolated home. Live MLX loading and Metal execution
  remain G5b checks. Independent re-review is pending.
- **Review:** first candidate `7574f5a`: changes required. Strict decoding in
  `crates/contracts/src/json.rs` accepted a nested struct given as a JSON array
  (`{"discovery_revision":1,"ipc":[1,1]}` decoded as `ClientHello` although the
  schema rejects it). Revised candidate `c31e7df` (+ status `e3afa96`): approved.
  Reviewer re-ran `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`
  and `cargo test --workspace` (all passed), re-probed nested positional and
  duplicate-member input (rejected), ran `resut model list` and `inspect` with a
  fresh release build against the retained real store (state `available`,
  30,058,708,839 bytes; list rehashed the store in 9.7 s) and re-validated the
  captured real CLI receipts (`real_bundle_outputs`). Reviewed atomic no-replace
  publication, the store lock, `forbid(unsafe_code)`, pinned cache-link
  confinement and AT-06/concurrency tests. Follow-ups (not blocking):
  1. List and inspect rehash all ~30 GB on every call (~10 s under the store lock);
     G5c's daemon should verify on import/convert/load and cache the result rather
     than rehash per list request.
  2. The retained store `build/g5a-model-store` (28.1 GiB) is the G5b input; remove
     it only after G5b closes.
  3. G4 follow-ups 2 (dimension limits at admission) and 3 (MLX build through the
     Metal wrapper) remain open for G5b/G5c.
