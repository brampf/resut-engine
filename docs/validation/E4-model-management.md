# E4 model management

Candidate `716c4bb`, built with the pinned Rust 1.99.1 toolchain and
Xcode 27.3. Native checks loaded `tools/native/env.sh` and used the
installed Metal compiler through the documented launcher override.

| Tier | Check | Result |
| --- | --- | --- |
| Pure | `cargo fmt --check` | Passed. |
| Metal-enabled compile | `cargo clippy --locked --workspace --all-targets -- -D warnings` and the same command with `--no-default-features` | Passed. |
| CPU-only pure | `RESUT_CPU_ONLY=1 cargo test --locked --workspace` in a separate target, repeated with `--no-fail-fast` | 64 passed, 21 ignored, and four daemon integration tests failed at startup. A standalone Unix socket bind reproduced the sandbox's `EPERM`. Skipping those four tests gave 64 passed and 21 ignored, including schema conformance, precision selection and removal in synthetic stores, read-only cache reuse and interruption, resume and verification with a local curl stand-in. |
| Metal-enabled release compile | `cargo build --locked --release -p resut --bins` and the same command with `--no-default-features` | Both passed. The clean binaries identified the candidate as Standard and Minimal respectively. |

Real model downloads, GPU conversion and reference generation remain for
independent review. The curl stand-in is injected only in the Rust tests.
The pinned asset receipts and frozen tolerance ledger are unchanged.

## Review follow-up

The review accepted the design and found one workspace test failure on
`716c4bb`. Candidate `f2802a9` adds a download command to missing-model
errors and names the requested precision when another is installed.
Copied `main` and file URLs resolve to the pinned bundle. Transfers
can resume after more than three failures if they keep making progress.
Planning and downloading already installed precisions require zero bytes
even after originals-only removal.

On `f2802a9`, formatting and both Metal-enabled Clippy configurations
passed. The CPU-only `cargo test --locked --workspace` run passed 64 tests
with 21 opt-ins ignored and the four socket integration tests filtered
for reviewer rerun with `cargo test --locked -p resut --test daemon`.
The synthetic store and CLI tests covered the URL,
retry and zero-byte cases. Worker inspection confirmed the active model
is unset on dispatch refusal, cleared after terminal outcomes including
unload and pressure errors, and cleared when a fatal error ends the worker.

## APFS review follow-up

The reviewer reported a successful real Klein download with two interruptions
and resumes on `f2802a9` (built from `376fdf3`). Three precisions served
with PNG digests matching Engine 0.1.0, targeted removal worked, and Z-Image
installed from a read-only Hugging Face cache. The reviewer observed a
transient verification failure after originals-only removal. Removing the
last APFS clone sibling changed the retained tokenizer's ctime 3–413 ms
later in isolation. Z-Image also reserved 79.0 GB for an installation
that used 46.3 GB.

Candidate `f46f1d2` retries one full hash after a fingerprint change.
Each new receipt requires matching fingerprints around the successful
hash. The disk estimate uses source device IDs and the store volume's
clone capability, and covers the larger of the import and conversion
peaks. Synthetic checks covered one and two fingerprint changes, a
same-volume cache and resumed transfer, copy charges, and cleanup after
simulated disk exhaustion. Formatting and both Metal-enabled Clippy
configurations passed. The CPU-only `cargo test --locked --workspace`
run passed 67 tests with 21 opt-ins ignored and four socket tests filtered
for reviewer rerun.

For review, run `model inspect --rehash` immediately after originals-only
removal and confirm the remaining precisions are verified. Plan an install
from a complete cache on the same clone-capable volume and confirm
`required_free_bytes` matches `conversion_bytes_needed`. A cross-volume
cache should still reserve room for copying the originals.

## Reviewer result

Approved on 2026-12-19 for candidate `f46f1d2`. Outside the sandbox, formatting, both
all-target Clippy configurations, the CPU-only workspace suite (71 passed, 21 opt-ins
ignored, socket tests included) and the Standard release build passed.

The GPU and transfer run on the reference Mac used the build of `376fdf3`. `f46f1d2`
changes only the store's verification retry and the disk estimate, so the serving runs
were not repeated. The comparison build was the 0.1.0 candidate `c611104`.

| Check | Result |
| --- | --- |
| Klein download through a `/tree/main` link with an empty cache | 16.0 GB transferred. SIGTERM and SIGINT each ended with exit 6 and kept the partial data. The third run resumed and published all three precisions. |
| 256² serving digests | BF16, 8-bit and 4-bit equal the comparison build for both models. BF16 also equals the G8c digests. |
| Daemon running | Removal and publication refused with `daemon_running`. |
| Removal | One precision, the originals and the whole model removed. BF16 and 4-bit digests were unchanged without the originals. The removed precision was refused. |
| Z-Image from the Hugging Face cache | Three precisions in 85 s without a transfer, using 46.3 GB. Names, sizes and modification times in the cache were unchanged. |
| Follow-up with `4a70898`, no GPU | Three cycles of originals removal and immediate rehash passed. The Z-Image plan asks for 46.2 GB instead of 79.0 GB. |

| Model | Precision | PNG SHA-256 prefix |
| --- | --- | --- |
| Klein | BF16 / 8-bit / 4-bit | `03355bb3d520294e` / `f6e91b72cc17de44` / `bbc5f0795273f8db` |
| Z-Image | BF16 / 8-bit / 4-bit | `288d8b89411af7fb` / `4499ac2142b347fc` / `442cb8a980ccc749` |

Not exercised: a real transfer of Z-Image, a store on another volume and a full disk.
The first attempt at the Z-Image 4-bit comparison image was refused by the comparison
build under macOS memory pressure and succeeded when repeated.

## Offline-only install

Branch `m/e4-offline-install` starts at `release/0.1.0` merge
`fe3db74`. Candidate `6762b14` adds `model download --offline` without
changing the download result or event schemas. The stopped-daemon and
store guards still protect publication. A missing or invalid local
asset returns `unavailable` with `download_required` and the asset path
when known.

On the candidate, `cargo fmt --check` and both all-target workspace
Clippy configurations with `-D warnings` passed. The CPU-only workspace
run passed 68 tests, with 21 opt-ins ignored and four socket tests
filtered in the managed sandbox. The curl stand-in covered complete
staging and mixed local sources. The tests also exercised missing and
changed cache data after planning, a source changed after staging,
and refusal without model publication. The CLI test covered
`--offline --plan` rejection and the structured error for a missing asset.

Approved on 2026-12-19. Outside the sandbox the CPU-only workspace suite passed 72 tests,
socket tests included, with 21 opt-ins ignored. With real Klein files, an install from
staged files alone succeeded. A missing file was refused without creating a store, and a
damaged original was refused.

## Reference Mac procedure

Use the Standard release build and the shared GPU lock. Build with
`. ./tools/native/env.sh` and `cargo build --locked --release -p resut --bins`,
then copy `"$MLX_RS_METAL_PATH/mlx.metallib"` beside the executables. Run the
review in a shell held by `lockf -k "$RESUT_GPU_LOCK" zsh`. All commands below
use isolated runtime, data, store and cache paths. Allow the plan's required
free space for each download.

```sh
umask 077
e4=$(mktemp -d /tmp/e4.XXXXXX)
e4=$(cd "$e4" && pwd -P)
export RESUT_RUNTIME_ROOT="$e4/r" RESUT_DATA_ROOT="$e4/data"
export RESUT_MODEL_STORE_ROOT="$e4/store" HF_HUB_CACHE="$e4/hf"
cli="$PWD/build/target/release/resut"
klein=black-forest-labs/FLUX.2-klein-4B
krev=e7b7dc27f91deacad38e78976d1f2b499d76a294
zimage=Tongyi-MAI/Z-Image-Turbo
zrev=f332072aa78be7aecdf3ee76d5c247082da564a6

both_bits() {
    "$cli" model download "$1" --precision bf16 --precision u8 --precision u4 "${@:2}"
}
both_bits "https://huggingface.co/$klein/" --plan --json
"$cli" model download "$klein" --precision bf16 --precision u8 --precision u4 \
    --events jsonl > "$e4/interrupted.jsonl" &
transfer=$!
```

Wait for a large file's `download` progress with a positive count below its
total. Run `kill -TERM "$transfer"; wait "$transfer"` and check for exit 6 and
a terminal `cancelled` error. SIGINT can be used in place of SIGTERM. Confirm that
`model list --json` shows partial bytes with no installed Klein conversion,
and that the plan shows staged bytes and less remaining transfer. Resume
with `both_bits "$klein" --events jsonl` and confirm each installed precision.
Use `both_bits "$klein" --plan --json` again to check that transfer and
conversion bytes needed are zero.

Start the isolated daemon with `"$cli" start --json`. Run
`both_bits "https://huggingface.co/$zimage/tree/$zrev" --plan --json` and then
the same command with `--events jsonl` in place of `--plan --json`.
Expect completed staging and an exit 4 error with resource `daemon_running`.
Live `model list --json` should report Z-Image partial bytes without an
installed variant. Stop the daemon and repeat the download. It should use
the staged files and publish all three precisions. Inspect each bundle with
`--rehash --json`. Start the daemon and confirm both rows in capabilities
have `bf16`, `u8`, and `u4` with individual admissible squares.

### Reference images

Generate the two checked-in pear requests in the same daemon epoch. Use
`tests/fixtures/g5c/pear.json` for Klein and
`tests/fixtures/g6c/pear-z-image.json` for Z-Image. For each fixture, produce
the following three requests in the review directory and record
`outcome.outputs.0.sha256`. Keep the request fields other than profile and
precision identical.

```sh
for source in tests/fixtures/g5c/pear.json tests/fixtures/g6c/pear-z-image.json; do
    case "$source" in *pear-z-image*) model=zimage ;; *) model=klein ;; esac
    for precision in bf16 u8 u4; do
        request="$e4/$model-$precision.json"
        cp "$source" "$request"
        if [ "$precision" != bf16 ]; then
            plutil -replace profile -string optimized "$request"
            plutil -replace parameters.precision -string "$precision" "$request" ||
                plutil -insert parameters.precision -string "$precision" "$request"
        fi
        "$cli" generate --request "$request" --json > "$e4/$model-$precision.result.json" || break
        plutil -extract outcome.outputs.0.sha256 raw -o - "$e4/$model-$precision.result.json"
    done
done
```

Compare BF16 to the [G8c serving digests](RESULTS.md#g8c--production-4-bit-qualification).
For packed modes, build the E4 baseline `74670b8` with the same native inputs,
then generate the same four packed requests with that CLI. Import the verified
candidate originals from `models/flux2-klein-4b/$krev/original` and
`models/z-image-turbo/$zrev/original` under the candidate store into two
separate scratch stores using the baseline CLI. Convert with `--q8` in one
and `--q4` in the other. Start and stop each epoch using an isolated runtime
root and the matching CLI and store. Compare PNG digests bit for bit and
record both build identities. Keep the approved tolerance ledger unchanged.

### Removal and offline serving

With the candidate daemon running, verify `model remove "$klein" --revision "$krev" --precision u8 --json`
returns exit 4 and `daemon_running`. Stop the candidate daemon and repeat the
removal, then remove Klein originals with `--originals`. Rehash and confirm
BF16 and U4 remain available with zero original bytes. `model convert` for U8
must return exit 4 with `originals_required`. Run `model download "$klein"
--precision bf16 --precision u4` with and without `--plan --json`. Expect
success and zero bytes needed for transfers, originals and conversions.
Restart the isolated daemon
offline, replay the surviving Klein requests and compare their digests.
Request Klein U8 and expect an explicit unsupported-precision error.
Stop the daemon. A cancelled acquisition in an empty scratch store can be
cleared with `model remove MODEL --revision SHA --partial`. Verify
`partial_bytes` returns to zero. Whole-model removal should clear all three
sizes and leave the pinned catalog row absent.
