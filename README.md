# Resut Engine 0.7.0

Generate images locally on Apple silicon. The Swift command line client (`resut`)
starts a local daemon (`resutd`) that runs one image at a time using Metal and
MPSGraph. Releases are source only. No weights are included.
Use the CLI and daemon from the same build. The v1 schemas remain available.
Only the Rust 0.5.x line includes the MCP server.

## Build and install

Build from a Git checkout with full Xcode 27.3 or later, the macOS 27.3
SDK or later and Swift 6.2 or later. The deployment target is macOS 26.
The reference configuration uses Xcode 27.3 with the Metal Toolchain installed,
an M5 Pro and 64 GB unified memory. Smaller configurations and other GPU
generations may have different limits. Building requires no package downloads.

Clone the [source repository](https://github.com/brampf/resut-engine) and
run the commands from its root. Choose a **new**, private release directory. Stop any
existing daemon with its own CLI first. Back up your data before upgrading.

```sh
mkdir -p build
export RESUT_GPU_LOCK="$PWD/build/engine.lock"
sh swift/build.sh
sh swift/Tests/install.sh
release="$PWD/build/engine-0.7.0"
sh swift/install.sh "$release"
"$release/resut" --version
```

In `resut --version --json`, the legacy v1 field `cargo_lock_sha256` is the
SHA-256 of the exact bytes of `Package.swift` used for the Swift build.
Rust 0.5.x reports the SHA-256 of `Cargo.lock` in that field.

The installer stages all seven entries beside the destination and renames the
directory atomically. Its parent must exist. Keep `resut`, `resutd`,
`resut.build-info` and the four bundles together, including when moving the
directory. The bundles are `Resut_ResutContracts.bundle`, `Resut_ResutEngine.bundle`,
`Resut_ResutMetal.bundle` and `Resut_ResutModels.bundle`. Add the directory to
your PATH if desired. The developer executable is separate.

| Build | Command | Instrumentation compiled in |
|---|---|---|
| Standard | `sh swift/build.sh` | Telemetry |
| Minimal | `sh swift/build.sh build --disable-default-traits` | None |
| Observable | `sh swift/build.sh build --traits Profiling` | Telemetry and profiling |
| Research | `sh swift/build.sh build --traits Diagnostics` | Observable plus diagnostics |

Each command replaces the checkout's release outputs. Install before switching
variants. Run CPU tests with `sh swift/build.sh test`. Share the same
`RESUT_GPU_LOCK` path across checkouts running GPU tests.

## First image

Set the cache location **before** starting the daemon. The Engine checks
`HF_HUB_CACHE`, then `HF_HOME/hub`, then the standard Hugging Face Hub cache.
A complete pinned snapshot works in place. Inspection verifies it. No import
or conversion is required. If Klein is missing, review the download plan
and explicitly run the download. Skip the two download commands if cached.

```sh
cli="$release/resut"
model=black-forest-labs/FLUX.2-klein-4B
revision=e7b7dc27f91deacad38e78976d1f2b499d76a294
"$cli" model download "$model" --plan
# Only if needed
"$cli" model download "$model"
"$cli" model inspect "$model" --revision "$revision"
"$cli" start --json
"$cli" capabilities --json
"$cli" generate --request "$PWD/tests/fixtures/g5c/pear.json" --json
```

Use the returned artifact ID with `resut artifact export ID --directory ABSOLUTE_DIR`.
For long jobs, use `generate --detach`, then `job status ID`, `job wait ID` or
`job cancel ID`. Stop with `resut stop`. See `resut --help` and the
[published contracts](schemas/) for automation.

Use `--events jsonl` on generation or wait for progress. Point clients to
the installed `resut` executable. Keep the checkout, per-user socket and
data roots private. The daemon checks the peer user ID. Export requires
an owned directory and refuses to overwrite an existing file.

## Cache and upgrades

The first inspection verifies hashes and saves a private receipt.
Use `--rehash` to force a new check. Downloads resume and publish verified
files to the shared Hub cache. `--offline` requires local files. A cache
manager can prune snapshots pinned only by commit. Check
`hf cache prune --dry-run` before pruning. Keep Engine data outside the cache.

Stop the old daemon before switching builds. Back up the
`de.brampf.resut.engine` folder in your user Library's Application Support
directory, or your configured `RESUT_DATA_ROOT`. It holds job history and
managed images. Back up a separate `RESUT_MODEL_STORE_ROOT` if configured.
Removing a build directory leaves this data intact. With the daemon stopped,
`model remove MODEL --revision SHA` removes private model data and leaves
the shared cache alone. Retired conversions can be removed with
`--precision u8` or `--precision u4`. See [model management](schemas/README.md#model-management).

## Supported models and CLI examples

Select the exact pinned revision and use `reference` with full weights.
Check `installed_precisions` for the source and readiness of each precision.
`store_bytes` and `cache_bytes` separate private and shared model data.

| Model | Revision | Profiles |
| --- | --- | --- |
| FLUX.2 Klein 4B, distilled | `e7b7dc27f91deacad38e78976d1f2b499d76a294` | `reference` / BF16 |
| Z-Image-Turbo | `f332072aa78be7aecdf3ee76d5c247082da564a6` | `reference` / BF16 |
| FLUX 3 Image Klein, distilled | `3b767ff9b5261d71645e2ec49d87d298d955238d` | `reference` / BF16 transformer, FP32 decoder |
| [Qwen-Image-2.1-Turbo](#qwen-image-21), recommended Qwen model, research and evaluation only | `fc13ba1986fcb905854dc8de2f52eee395f49b5b` | `reference` / BF16 checkpoint, FP32 decoder |
| [Qwen-Image-2.1](#qwen-image-21), research and evaluation only | `d26bb61231c349cf6b7896fa83353113880e1ba3` | `reference` / FP32 text and decoder, BF16 denoiser |

Use `model download` for Klein 4B and Z-Image-Turbo (Apache-2.0).
For Qwen and FLUX 3 use a separate Hugging Face client. Check the
[model terms](docs/provenance/license-inventory.md) before use.
Existing BF16 Engine conversions take precedence over the shared cache.
Supported sides are 256–2560 pixels in multiples of 16 (32 for Qwen),
up to 4,194,304 pixels. Read limits from `capabilities --json`.
Z-Image's nine scheduled steps run eight evaluations. At QHD it can
lose detail near an edge. [Image review](docs/validation/P4-qhd.md#independent-review).

### Qwen-Image-2.1

For Qwen generation, use **Qwen-Image-2.1-Turbo** (`Qwen/Qwen-Image-2.1-Turbo`).
It uses the publisher's eight fixed steps. The
[Qwen Research License Agreement](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/fc13ba1986fcb905854dc8de2f52eee395f49b5b/LICENSE)
allows **research and evaluation use only**. Review the agreement before
use. Authorized users obtain the pinned files with the Hugging Face client.
[Install the Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli).

```sh
hf download Qwen/Qwen-Image-2.1-Turbo --revision fc13ba1986fcb905854dc8de2f52eee395f49b5b --exclude 'assets/*'
```

The Engine verifies all **18 files (32,451,624,677 bytes)**, including
`.gitattributes`, in the shared cache. The excluded publisher preview
images are optional. A complete snapshot works directly from the cache.
The Engine leaves Qwen downloads to the Hugging Face client.

The slower **40-step base** model remains available as `Qwen/Qwen-Image-2.1`
under the same agreement. Of the 28 files in its pinned revision, the
Engine verifies and uses 27 (33,131,616,761 bytes). It ignores the QR image.

```sh
hf download Qwen/Qwen-Image-2.1 --revision d26bb61231c349cf6b7896fa83353113880e1ba3
```

With the daemon running, use this Turbo request from the checkout root.

```sh
mkdir -p build
cat >build/qwen-request.json <<'JSON'
{
  "request_revision": 1, "task": "text_to_image",
  "model": "Qwen/Qwen-Image-2.1-Turbo",
  "revision": "fc13ba1986fcb905854dc8de2f52eee395f49b5b",
  "prompt": "One cobalt blue pitcher and three lemons on a white linen tablecloth.",
  "width": 1024, "height": 1024, "seed": "000000000000002a",
  "profile": "reference", "parameters": {"precision": "bf16"}
}
JSON
"$cli" generate --request "$PWD/build/qwen-request.json" --json >build/qwen-result.json
```

Omit `steps` or send the exact count (8 for Turbo, 40 for base). Omit
`guidance`. Both models decode in FP32. Inputs over 8,205 rendered tokens
(including the 14-token prefix) are refused. Qwen can miss direction and
object arrangement instructions.

### FLUX 3 Image Klein

Review the [FLUX Kommunity License v1.0](https://huggingface.co/black-forest-labs/flux-3-image-klein/blob/3b767ff9b5261d71645e2ec49d87d298d955238d/LICENSE.md)
and the [component terms](docs/provenance/license-inventory.md#n1--flux-3-image-klein).
Accept the terms and obtain access at the [publisher's gate](https://huggingface.co/black-forest-labs/flux-3-image-klein),
then download the complete pinned snapshot with an authenticated
Hugging Face client. The Engine uses that cache directly.

```sh
model=black-forest-labs/flux-3-image-klein
revision=3b767ff9b5261d71645e2ec49d87d298d955238d
hf download "$model" --revision "$revision" &&
"$cli" model inspect "$model" --revision "$revision" &&
"$cli" generate --request "$PWD/tests/fixtures/n4-pear.json" --json
```

Use 16 steps and omit guidance. The limit is 8,192 rendered tokens.
Through 2,088,960 pixels the denoiser uses corrected accelerated products
when device calibration succeeds. Larger images use split products with
strict FP32 attention.

## Memory

The default job budget is 75% of physical memory. Set
`RESUT_MEMORY_BUDGET_BYTES` before startup to override it. The daemon also
checks pressure, prompt length, image size and other resident models.
Mapped weights count toward memory demand even though process footprint
omits them. **Do not compare process footprint with Rust 0.5.x.** The
[SW7 comparison](docs/validation/SW-swift-engine.md#sw7--final-comparison-with-rust-051-2026-12-31)
measured whole-system memory above idle. At 1024², repeated staged Turbo
runs peaked 17.9–20.8 GB above idle on the 64 GB reference Mac.
These observations are not minimum RAM requirements.

[Changes](CHANGELOG.md) · [License](LICENSE) · [Notices](THIRD_PARTY_NOTICES.md)

## Reference checks

Run `sh swift/build.sh test` from the checkout root for CPU checks with
tracked fixtures. For a full exact replay, set `RESUT_SNAPSHOT` to the
pinned snapshot directory, `RESUT_REFERENCE` to the capture root below,
and `MODEL` and `CASE` to one entry from the table.

| MODEL | Capture root | Cases |
|---|---|---|
| `flux2-klein-4b`, `z-image-turbo` | G3a directory containing manifest.json | pear, boat, pitcher |
| `qwen-image-2.1`, `qwen-image-2.1-turbo` | Q1 or T2 parent of the model directory | pear, boat, pitcher, repairs, native |
| `flux3-image-klein` | N1 parent of the model directory | pear, boat, pitcher, repairs |

```sh
dev=build/swift/product/release/resut-dev
"$dev" verify --model "$MODEL" --snapshot "$RESUT_SNAPSHOT" \
  --reference "$RESUT_REFERENCE" --case "$CASE" --stage exact
```

This CPU command authenticates both capture files. Missing or changed
inputs fail. For a GPU replay, run the same command under
`lockf -k "$RESUT_GPU_LOCK"` with `--stage reference`. It also reports
distances to the captured FP32 trajectory and enforces FLUX.2 Klein’s
frozen trajectory limits. Other distances are diagnostic. Only the
[`swift-migration-evidence` tag](https://github.com/brampf/resut-engine/tree/swift-migration-evidence)
can reproduce the paired Swift and Rust qualification.
