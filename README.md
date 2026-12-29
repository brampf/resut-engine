# Resut Engine

Resut Engine generates images locally on Apple Silicon using Rust and MLX.
Use `resut` to manage models and jobs, and `resutd` to run them. Observable
and Research builds also include the optional read-only `resut-mcp` server.

[Engine 0.4.0](docs/validation/0.4.0-release-notes.md) adds [Qwen-Image-2.1](#qwen-image-21)
for **research and evaluation use only** alongside FLUX.2 Klein 4B,
Z-Image-Turbo and [FLUX 3 Image Klein](#flux-3-image-klein). The first
example uses FLUX.2. Obtain Qwen and FLUX 3 separately.

Releases contain source and release notes. The Engine ships no weights or binaries.
Build the Engine on the Mac that will run it.

## Prerequisites

- **Apple Silicon and macOS.** Check with `uname -m` and `sw_vers -productVersion`.
  The reference Mac is an M5 Pro with 64 GB of unified memory on macOS 27.3.
  Check memory with `sysctl -n hw.memsize` (bytes). Other memory sizes and
  system versions are unverified.
- **Full Xcode.** Xcode 27.3 (27C47) and its matching macOS SDK were used
  on the reference system. Check the selected version with `xcodebuild -version`
  and the SDK with `xcrun --sdk macosx --show-sdk-version`. Check Git with
  `git --version`. [Apple Xcode downloads](https://developer.apple.com/xcode/resources/).
- **Xcode Metal Toolchain.** In Xcode Settings → Components, install Metal
  Toolchain if needed. The command-line equivalent is
  `xcodebuild -downloadComponent MetalToolchain`. After cloning, run
  `./tools/native/preflight` to check the selected Xcode, SDK and Metal
  compiler through the same launcher the build uses.
  [Apple component instructions](https://developer.apple.com/documentation/xcode/downloading-and-installing-additional-xcode-components).
- **Rust through rustup.** Check `rustup --version`. The checkout pins
  Rust 1.99.1 with rustfmt and Clippy. If rustup is missing, use the
  official installer below. [Rust installation guide](https://rustup.rs/).
- **Free disk space.** Check with `df -h "$HOME"`. After Xcode, the
  measured Standard build used about 1.5 GiB and native inputs, Rust
  and Cargo about 0.85 GiB together. Allow another 14.9 GiB for Klein
  (15,980,131,745 bytes) if the pinned snapshot is missing. A complete
  snapshot needs no additional BF16 weight files.

Paste one block at a time into Terminal's default zsh and continue after
it succeeds. If rustup is already installed, skip the installer block.

```sh
(
  set -e
  installer=$(mktemp)
  trap 'rm -f -- "$installer"' EXIT
  curl --disable --fail --show-error --silent --location --proto '=https' --proto-redir '=https' https://sh.rustup.rs -o "$installer"
  sh "$installer" -y --profile minimal --default-toolchain none --no-modify-path
)
```

```sh
export PATH="$HOME/.cargo/bin:$PATH"
rustup --version
```

## Clone and build

A Git clone is required. GitHub's automatically generated source archives
cannot be built because they lack the Git metadata used for build identity.
If you already have the `v0.4.0` source checkout, skip this block.

```sh
git clone https://github.com/brampf/resut-engine.git "$HOME/resut-engine" &&
cd "$HOME/resut-engine" &&
git switch --detach v0.4.0
```

From the checkout root, fetch the verified native inputs and the exact
Cargo dependencies. Cargo installs the pinned Rust toolchain on first
use if it is missing. Native setup needs no Homebrew or global CMake.

```sh
(
  set -e
  ./tools/native/preflight
  ./tools/native/setup
  cargo fetch --locked --target aarch64-apple-darwin
)
```

Build Standard and copy its Metal library alongside the two executables.
Setup applies the hash-locked MLX patch for scoped product selection.
The native environment makes Cargo and CMake FetchContent offline after setup.

```sh
(
  set -e
  . ./tools/native/env.sh
  cargo build --locked --release -p resut --bins
  cp "$MLX_RS_METAL_PATH/mlx.metallib" build/target/release/
  build/target/release/resut --version --json
)
```

Check that `engine_version` is `0.4.0`. For a clean release checkout,
`dirty` should be `false`. Use the commit to identify the exact build.
Run the next block now to select the built CLI and Klein revision. Run
it again in every new terminal before continuing the quickstart. The
checkout, installed tools, cached inputs, built files, downloaded models,
Engine data and exported PNGs survive a new terminal window. The daemon
also keeps running until stopped. If you have switched builds, set
`resut_cli` to the CLI path you selected for that build. The native build
environment is needed inside the build blocks.
```sh
export PATH="$HOME/.cargo/bin:$PATH"
cd "$HOME/resut-engine" &&
resut_cli="$PWD/build/target/release/resut" &&
model=black-forest-labs/FLUX.2-klein-4B &&
revision=e7b7dc27f91deacad38e78976d1f2b499d76a294
```

## Get the Klein model

A complete, pinned Apache-2.0 Klein snapshot in your Hugging Face cache
is ready for BF16 generation. You can go straight to **Generate, export
and stop**. To see the first SHA-256 check and cancel it with Ctrl-C, run

```sh
"$resut_cli" model inspect "$model" --revision "$revision" --events jsonl
```

The check records a small private receipt. It runs again when a file
changes or when you request `--rehash`. If the snapshot is absent, review
the offline plan and explicitly download it with

```sh
"$resut_cli" model download "$model" --plan &&
"$resut_cli" model download "$model" &&
"$resut_cli" model inspect "$model" --revision "$revision"
```

Expect `available`. Downloads resume and publish verified files to the
shared Hub cache. Existing blobs and references are left intact. Downloads
use exact commits, so a snapshot without a branch or tag can be pruned.
Preview the effect with `hf cache prune --dry-run`. The Engine keeps
resumable downloads in private staging.
`--offline` uses only verified local files and reports `download_required`
if a file is missing. Repair conflicting shared entries in your cache manager.

The cache location comes from `HF_HUB_CACHE`, then `HF_HOME/hub`, then
`~/.cache/huggingface/hub`. Set it before `resut start`. Live list,
inspect, capabilities and generation keep the starter's setting until
restart. Downloads and offline inventory (including `--store-root`,
`--rehash` or model `--events jsonl`) use the current CLI environment.
Keep the Engine roots separate from the shared cache.

[Publisher snapshot](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/tree/e7b7dc27f91deacad38e78976d1f2b499d76a294) ·
[Publisher license](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/blob/e7b7dc27f91deacad38e78976d1f2b499d76a294/LICENSE.md).

## Generate, export and stop

Start the daemon and generate a 256×256 pear image using the checked-in
request. The request fixes the model revision, prompt, seed and four
denoising steps. The first request includes loading the model.

```sh
"$resut_cli" start --json &&
"$resut_cli" maintenance health --json &&
"$resut_cli" generate --request "$PWD/tests/fixtures/g5c/pear.json" --json > "$PWD/build/pear-result.json"
```

Export the artifact while the daemon is running. Look at the PNG in
Preview. The SHA-256 for the recorded reference run was
`03355bb3d520294e141e9254b53c107001e435b8eb4d77feeedbd2e18fc49097`.
The export directory is outside the checkout and Engine store.

```sh
(
  set -e
  artifact_id=$(plutil -extract outcome.outputs.0.id raw -o - build/pear-result.json)
  exports="$HOME/Resut Exports"
  mkdir -p "$exports"
  "$resut_cli" artifact export "$artifact_id" --directory "$exports" --json
  shasum -a 256 "$exports/$artifact_id.png"
  open -a Preview "$exports/$artifact_id.png"
)
```

```sh
"$resut_cli" stop --json
```

Stop drains work and shuts down the daemon. A held measurement or
maintenance lease can defer stop. Release the holder and retry before
switching builds or removing data. [Lifecycle commands](docs/adr/0008-lifecycle.md).

## Use the build with a client

Keep `resut`, `resutd`, `mlx.metallib` and, where built, `resut-mcp`
together. Configure the client's Engine CLI field with the absolute path
to **`resut`**, including its filename. For the build above, print the
exact path to copy into that field.

```sh
printf '%s\n' "$resut_cli"
```

The default is `$HOME/resut-engine/build/target/release/resut` with
`$HOME` expanded. An MCP client configures the sibling `resut-mcp`
executable as a separate stdio command with explicit evidence roots.

## Choose a build variant

Use a distinct target directory for an additional variant. Change
`variant` in the block below and point clients to the printed CLI path.
Stop the daemon from its current build before starting another build on
the same per-user endpoint.

| Variant | Cargo features | Additional executable |
| --- | --- | --- |
| Minimal | None | |
| Standard | `telemetry` (default) | |
| Observable | `profiling` includes telemetry | `resut-mcp` |
| Research | `diagnostics` includes profiling and telemetry | `resut-mcp` |

```sh
(
  set -e
  variant=observable
  set -- -p resut --no-default-features
  case "$variant" in
    minimal) ;;
    standard) set -- "$@" --features telemetry ;;
    observable) set -- "$@" --features profiling -p resut-mcp ;;
    research) set -- "$@" --features diagnostics -p resut-mcp ;;
    *) exit 1 ;;
  esac
  . ./tools/native/env.sh
  variant_target="$PWD/build/variants/$variant"
  cargo build --locked --release --bins --target-dir "$variant_target" "$@"
  cp "$MLX_RS_METAL_PATH/mlx.metallib" "$variant_target/release/"
  "$variant_target/release/resut" --version --json
  printf '%s\n' "$variant_target/release/resut"
)
```

## Update or go back

Review the release notes and compatibility policy before starting a new
version. Keep the current checkout and build. Clone another tag into a
separate directory, then run the native setup and Standard build blocks
from that directory. Replace `REPLACE_WITH_NEW_TAG` before pasting.

```sh
git clone https://github.com/brampf/resut-engine.git "$HOME/resut-engine-next" &&
cd "$HOME/resut-engine-next" &&
git switch --detach REPLACE_WITH_NEW_TAG
```

The default store, retained jobs, outputs and settings are shared across
source builds. A compatible rebuild leaves them in place. If the newer
release documents a data migration incompatible with the older build, stop
the original daemon and back up the shared data before starting the new
build. To go back after such a migration, stop the newer daemon and restore
that backup before starting the older build. Data written after the backup
belongs to the newer version.

After building the new checkout, stop the original daemon, select the
new CLI, check its build identity and start it. Use the same default data
root for compatible versions. If you use an external client, update its
CLI path to the printed path.

```sh
"$HOME/resut-engine/build/target/release/resut" stop --json &&
cd "$HOME/resut-engine-next" &&
resut_cli="$PWD/build/target/release/resut" &&
"$resut_cli" --version --json &&
"$resut_cli" start --json &&
printf '%s\n' "$resut_cli"
```

To go back, use the original build. If you removed it, rebuild it first
with the native setup and Standard build blocks. Point any external
client back to the printed path.

```sh
"$HOME/resut-engine-next/build/target/release/resut" stop --json &&
cd "$HOME/resut-engine" &&
resut_cli="$PWD/build/target/release/resut" &&
"$resut_cli" --version --json &&
"$resut_cli" start --json &&
printf '%s\n' "$resut_cli"
```

## Remove a build or its data

Stop the daemon with the active CLI before removing models, data or
build outputs.

```sh
"$resut_cli" stop --json
```

To remove the Engine's files for Klein, stop the daemon and run the
following command. Shared cache files belong to the cache and remain
available. Use your cache manager to remove those files. When a snapshot
disappears, the daemon rejects new requests that need it and releases
idle weights. Restoring the complete pin makes it usable again.

```sh
"$resut_cli" model remove "$model" --revision "$revision" --json
```

To erase all default Engine data instead of removing one model, move
`~/Library/Application Support/de.brampf.resut.engine` to the Trash in
Finder. That removes its models, job records, managed images and settings.
PNGs in `~/Resut Exports` and the Rust toolchain are separate.

Build removal is independent of data removal. After stopping the daemon
and doing any targeted model removal, delete the Standard build outputs
with the next block. It removes the original checkout's target directory.
Use the newer checkout's target directory or `build/variants/<variant>`
for an additional build. You can delete a whole checkout in Finder
instead if you no longer need its source or local changes.

```sh
rm -rf -- "$HOME/resut-engine/build/target"
```

## Supported models and CLI examples

Select the exact pinned revision and use `reference` with full weights.
Each row in `installed_precisions` identifies its source and readiness.
`store_bytes` and `cache_bytes` separate private and shared model data.

| Model | Revision | Profiles |
| --- | --- | --- |
| FLUX.2 Klein 4B, distilled | `e7b7dc27f91deacad38e78976d1f2b499d76a294` | `reference` / BF16 |
| Z-Image-Turbo | `f332072aa78be7aecdf3ee76d5c247082da564a6` | `reference` / BF16 |
| FLUX 3 Image Klein, distilled | `3b767ff9b5261d71645e2ec49d87d298d955238d` | `reference` / BF16 storage, FP32 arithmetic and decoder |
| [Qwen-Image-2.1-Turbo](#qwen-image-21), recommended Qwen model, research and evaluation only | `fc13ba1986fcb905854dc8de2f52eee395f49b5b` | `reference` / BF16 checkpoint, FP32 decoder |
| [Qwen-Image-2.1](#qwen-image-21), research and evaluation only | `d26bb61231c349cf6b7896fa83353113880e1ba3` | `reference` / BF16 language and denoising, FP32 decoder |

Existing BF16 Engine conversions take precedence. Otherwise the Engine reads the supported pinned
snapshot directly. It rounds the Z-Image FP32 transformer to BF16 one
tensor at a time. On the same APFS volume, private unlinked clones
isolate all active shards from later cache changes. Without cloning, a
file or metadata change during generation can interrupt a later read.
Qwen and FLUX 3 read each stage directly into MLX memory. This uses
dirty memory during the stage, which can increase host pressure on Macs
with less memory. [Hub verification](docs/adr/0031-hugging-face-cache.md)
and [staged weight loading](docs/adr/0037-staged-direct-weight-reads.md).

Retired 8-bit and 4-bit conversions remain visible with their disk size
in `capabilities`, `model list` and `model inspect`. Stop the daemon and use
`model remove MODEL --revision SHA --precision u8` or `--precision u4`
to reclaim the corresponding private files. Macs with little memory
lose the lower-memory option. Prior 512 × 512 daemon footprints were
9.75 GiB versus 6.21 GiB in 8-bit for Klein and 22.16 GiB versus
16.42 GiB in 8-bit for Z-Image. See [ADR 0035](docs/adr/0035-full-models-only.md)
and the [model management contract](schemas/README.md#model-management). The
[model license inventory](docs/provenance/license-inventory.md) records
the publisher declarations for these revisions.

Run these examples with a build selected and its daemon running, before
removing the build. They list jobs and inspect model availability.

```sh
"$resut_cli" --version --json &&
"$resut_cli" status --json &&
"$resut_cli" capabilities --json &&
"$resut_cli" job list --json &&
"$resut_cli" model list --json
```

Use `generate --detach` for the job ID and `job status ID`, `job wait ID`
or `job cancel ID` from another process. Use `--events jsonl` on
generation or wait to stream events. See the [CLI and lifecycle contract](docs/adr/0008-lifecycle.md).

### Qwen-Image-2.1

For Qwen generation, use **Qwen-Image-2.1-Turbo** (`Qwen/Qwen-Image-2.1-Turbo`).
It uses the publisher's eight fixed steps. The
[Qwen Research License Agreement](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/fc13ba1986fcb905854dc8de2f52eee395f49b5b/LICENSE)
allows **research and evaluation use only**. Review the agreement before
use. Authorized users obtain the pinned files with the Hugging Face client.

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
"$resut_cli" generate --request "$PWD/build/qwen-request.json" --json >build/qwen-result.json
```

Omit `steps` or send the exact count (8 for Turbo, 40 for base). Omit
`guidance`. Both models use BF16 language and denoising with FP32 decoding
and RGB output. Turbo's stored BF16 decoder weights widen exactly to FP32.
Use sides from 256 through 2560 in **multiples of 32**,
with at most 4,194,304 pixels. For example, 1280×736 is accepted and
1280×720 is refused. The other three models use multiples of 16.
The advertised 8,205 rendered tokens include 14 system tokens. The
remaining 8,191 include user and assistant delimiters. Longer prompts
are refused without truncation. An empty prompt becomes a single space.

In the P7 experiment on the reference M5 Pro with 64 GB, Turbo direct
reads took **14.4–14.8 s at 640×640** and **36.3–39.0 s at 1024×1024**
over three jobs per size in one daemon. Earlier T1 mapped runs took
**183.1 s at 2048×2048**. GPU timings for the final direct-read implementation,
independent Turbo reference captures and numerical qualification are pending.
[P7 measurements](docs/validation/P7-repeat-jobs.md#phase-1-reference-measurements)
and [T1 validation](docs/validation/T1-qwen-turbo.md#measured-gpu-results).

On the reference M5 Pro with 64 GB, base cold runs took about 172 seconds at
1024×1024 and 853 seconds at 2048×2048. A 2048×2048 capacity check with
8,191 retained tokens took 1,002 seconds. The repeated-token prompt
produced an abstract pattern and provides no evidence of image quality.

**Base model visual checks.** Qwen sometimes misses explicit prompt instructions.
In [visual checks](docs/validation/Q4-qwen-image-qualification.md#visual-review-and-controls),
it drew two violins instead of one at 1440×2560 and sent one of two
cyclists left instead of right at 2560×1440. Direction and posture errors
varied with seed and also occurred at smaller sizes. These few examples
cannot establish failure rates or relative reliability by size.

The user froze the [base Qwen trajectory tolerances](docs/validation/tolerances-qwen.toml)
as proposed on 2026-12-29. Across five
[reference cases](docs/validation/Q3-qwen-image-inference.md#native-2048-and-overall-result),
1 of 325 comparisons exceeded its ceiling. The user accepted the pitcher
case's first denoiser cosine distance as a documented exception. The
ceiling is unchanged and any value above the recorded observation fails.

### FLUX 3 Image Klein

The only profile is `reference`. The request precision `bf16` selects
the reference weights. The Engine widens the text and transformer weights
to FP32 and uses the decoder's stored FP32 weights. Through 2,088,960
pixels (1920×1088), eligible operations in the text encoder, denoiser and
decoder use accelerated reduced-precision products on FP32 arrays. Area
determines the mode for every aspect ratio. Larger images use exact FP32
products because one of three accelerated comparisons at 2560×1440 lost
a fine detail. Accumulation and the 16 flow-map updates use FP32. The
result reports `accelerated_fp32_products: true` in its effective
optimizations for accelerated jobs.

A diagnostic build took about 60 seconds per image at 1024×1024 and 16
steps, compared with about 136 seconds with exact products. Both peaked at
19.4 GiB in MLX. The accelerated path in N4 passed all 260 frozen
comparisons. The measurements, the review results and image comparisons at larger sizes
are in the [P6 validation record](docs/validation/P6-flux3-accelerated.md).

Review the [FLUX Kommunity License v1.0](https://huggingface.co/black-forest-labs/flux-3-image-klein/blob/3b767ff9b5261d71645e2ec49d87d298d955238d/LICENSE.md)
and the [component terms](docs/provenance/license-inventory.md#n1--flux-3-image-klein).
Accept the terms and obtain access at the [publisher's gate](https://huggingface.co/black-forest-labs/flux-3-image-klein),
then download the complete pinned snapshot to your Hugging Face cache
yourself. The Engine never downloads FLUX 3, accepts terms or handles
credentials. Inspection is optional.

```sh
model=black-forest-labs/flux-3-image-klein
revision=3b767ff9b5261d71645e2ec49d87d298d955238d
"$resut_cli" model inspect "$model" --revision "$revision" &&
"$resut_cli" start --json &&
"$resut_cli" generate --request "$PWD/tests/fixtures/n4-pear.json" --json
```

Use a full scene description with subject placement, lighting and any
quoted lettering. Short prompts give weaker results. The Engine preserves
your prompt and accepts **8,192 rendered tokens including chat delimiters**
at every supported size. That is roughly **6,000–7,000 English words**,
depending on vocabulary and punctuation. Discovery reports
`max_prompt_tokens`. Longer prompts are refused before weights load,
with the actual count and limit. The request JSON and IPC command must
each fit in 65,536 bytes including their respective overhead. A scene
can fit the limit and still lose details in the image.

The low 32 bits of the seed determine the noise. Use 16 steps and omit
guidance. Width and height can each be **256 to 2560 in multiples of
16**, with **at most 4,194,304 pixels** altogether. Both 2560×1440 and
1440×2560 fit. The largest square is 2048×2048. For a width of 1920
use 1088 or 1072 for the height. The Engine refuses 1080 because it is
not divisible by 16. It never rounds your request.

Read the side limits and `max_image_area` from `resut capabilities --json`.
The reported `admissible_max_square` also accounts for the running
daemon's budget at the full prompt limit. Submission uses your actual
padded prompt length and checks residency again at dispatch.

In the [N5 size sweep](docs/validation/N5-flux3-sizes.md), cold requests
on the same Mac took about **2 min 8 s at 1280×720**, **2 min 29 s at
1024²**, **3 min 54 s at 1536×1024**, **5 min 9 s at 1920×1088**,
**11 min 8 s at QHD** in either orientation and **13 min 25 s at 2048²**.
These single-image observations used 160 or 240 padded slots. At
2048² the full 8,192-token scene took **23 min 41 s** and reached
**32.14 GiB** of physical footprint with a 47.39 GiB plan.

## Compatibility

Engine 0.4.0 keeps CLI, IPC and discovery revision 1. Strict clients
should refresh the [five response schemas](schemas/README.md#model-readiness-and-ownership)
that can carry the optional model license notice. The schema set also describes external evidence
revisions 1 and 2. `resut-mcp` provides the optional revision 1 read-only
tool contract via stdio using explicitly authorized roots. Inspect
`resut --version --json` and `resut capabilities --json` for the running
build and its admitted model profiles. Clients using earlier development
builds should refresh their [revision 1 schemas](docs/adr/0004-compatibility.md#n4-long-prompts-before-first-publication)
for long prompts and [model source and byte counts](schemas/README.md#model-management).
Use the CLI and daemon from the same build.
Before 1.0, a breaking public change bumps the minor version and
documents migration.
[Public schemas](schemas/README.md) · [Compatibility policy](docs/adr/0004-compatibility.md).

## Security boundaries

The private Unix socket checks the peer's effective user ID. Keep the
per-user endpoint, checkout and data roots private. The daemon
operates on pinned and verified local model assets. It does not listen
on the network or download models. Output export is confined to an owned
destination with physical path components and rejects overwrite.
MCP only reads explicitly authorized evidence roots. It returns metadata
and omits prompts, compiler flags and file contents.
[Paths and permissions](docs/adr/0002-paths-and-permissions.md) ·
[MCP boundary](docs/adr/0018-read-only-mcp.md).

## Support and limits

| Hardware and OS | Verification |
| --- | --- |
| Apple M5 Pro, 64 GB, macOS 27.3 | Reference Mac CPU, GPU and model evidence |
| All other Mac hardware, memory sizes and OS releases | Unverified |

Physical support is verified on the configuration above. The
normal-pressure switching, disk-full, crash and damaged-store cases
have physical evidence. Refusal under deliberate physical memory
pressure remains unqualified.

FLUX.2 and Z-Image accept sides from 256 to 2560 in multiples of 16, with at
most 4,194,304 pixels in total. Check the optional `max_image_area` in
`resut capabilities --json` as well as both side ranges. Memory admission
can further restrict size. On the reference Mac the default 48 GiB
budget admitted **2560×1440 and 1440×2560 in BF16** for both models.
Klein met the 1920×1088 timing criterion. Z-Image missed it on the
first run and met it on retry. [P4 measurements](docs/validation/P4-qhd.md).

**Z-Image quality drops at QHD.** In all five reviewed prompts, detail broke
down towards the right edge in landscape or the bottom in portrait. The
original Diffusers implementation shows the same defects. Prefer Klein at QHD, or use Z-Image at 1920×1088, where
the review did not show this. [Image review](docs/validation/P4-qhd.md#independent-review) · [Reference comparison](docs/validation/P4-qhd.md#reference-comparison-at-qhd).

Earlier FLUX.2 and Z-Image 2048² runs used explicit larger budgets. P4 did not retest
2048² or qualify other new shapes, hardware or packed modes.
Packed-profile results apply to the measured workloads. The
[claims and support matrix](docs/validation/G10-support.md) lists
the evidence, tested envelopes and outstanding limits.

## External measurements and development

Use the [external measurement procedure](docs/validation/engine-development.md#external-measurements-and-evidence)
for controlled sessions and evidence schemas. The
[pear workload sequence](docs/validation/engine-development.md#generate-the-pear-workload-through-the-cli)
covers cold, warm and model-switching runs, with external wall-time and
daemon physical-footprint measurement. The
[observability procedure](docs/validation/engine-development.md#observability)
documents variants, collector switches and measurement scope.

[Native setup and development checks](docs/validation/engine-development.md#development-checks) ·
[Source-release verification](docs/validation/G10-source-release.md) ·
[Requirements](docs/requirements/Resut_Engine_Requirements.md).

### Opt-in tests

BF16 model and serving tests use the complete pinned Hugging Face
snapshots for FLUX.2 Klein, Z-Image or FLUX 3, depending on the test.
The Engine checks `HF_HUB_CACHE`, then `HF_HOME/hub`, then
`$HOME/.cache/huggingface/hub`. Test stores are private and start empty.
A missing or incomplete pin fails the test. The tests use existing files
without downloading. The Qwen opt-ins also require its complete authorized pin.

To verify those three pins without Metal, load the native build
environment and run the opt-in CPU check. It uses the real cache and
writes verification receipts in its private test root.

```sh
export RESUT_CPU_ONLY=1 CARGO_TARGET_DIR="$PWD/build/target-cpu"
. ./tools/native/env.sh
cargo test --locked --release -p resut-model-store --test model_cache \
    pinned_bf16_snapshots -- --exact --ignored --nocapture
```

Run GPU tests only on the reference Mac with `RESUT_GPU_TESTS=1`
and the shared GPU lock. See the [native setup](docs/validation/engine-development.md#development-checks)
and [GPU review commands](docs/validation/engine-development.md#e7-gpu-review).

## License

Original Engine code is MIT. Model assets carry their own terms.
[Engine license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md).
