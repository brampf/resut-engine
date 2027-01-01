# Resut Engine 0.7.0

Generate images locally on Apple silicon. The Swift command line client (`resut`)
starts a local daemon (`resutd`) that runs one image at a time using Metal and
MPSGraph. Releases are source only. No weights are included.

## Build and install

Use a Git checkout, macOS 26 or later and full Xcode with Swift 6.2 or later.
The reference configuration uses Xcode 27.3 with the Metal Toolchain installed,
an M5 Pro and 64 GB unified memory. Smaller configurations and other GPU
generations may have different limits. Building requires no package downloads.

From the checkout root, choose a **new**, private release directory. Stop any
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
and explicitly run the download.

```sh
cli="$release/resut"
model=black-forest-labs/FLUX.2-klein-4B
revision=e7b7dc27f91deacad38e78976d1f2b499d76a294
"$cli" model download "$model" --plan
# Only if needed
"$cli" model download "$model"
"$cli" model inspect "$model" --revision "$revision"
"$cli" start --json
"$cli" capabilities
"$cli" generate --request "$PWD/tests/fixtures/g5c/pear.json" --json
```

Use the returned artifact ID with `resut artifact export ID --directory ABSOLUTE_DIR`.
For long jobs, use `generate --detach`, then `job status ID`, `job wait ID` or
`job cancel ID`. Stop with `resut stop`. See `resut --help` and the
[published contracts](schemas/) for automation.

## Other models

Use `model download` for `Tongyi-MAI/Z-Image-Turbo`. For Qwen and FLUX 3
populate the Hub cache separately, for example with the optional Hugging Face
CLI. Both Qwen models are for research and evaluation only. Review the
[model terms](docs/provenance/license-inventory.md) and obtain access at the
[FLUX 3 publisher gate](https://huggingface.co/black-forest-labs/flux-3-image-klein)
before downloading FLUX 3 with an authenticated client.

```sh
hf download Qwen/Qwen-Image-2.1-Turbo --revision fc13ba1986fcb905854dc8de2f52eee395f49b5b --exclude 'assets/*'
hf download Qwen/Qwen-Image-2.1 --revision d26bb61231c349cf6b7896fa83353113880e1ba3
hf download black-forest-labs/flux-3-image-klein --revision 3b767ff9b5261d71645e2ec49d87d298d955238d
```

Run `resut model list --json` to check availability. Use the exact revision,
dimensions and parameters from capabilities. Qwen Turbo uses eight steps,
base uses 40 and FLUX 3 uses 16. Admission depends on geometry, prompt,
available memory and other resident models.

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
