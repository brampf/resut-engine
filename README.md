# Resut Engine

Resut Engine generates images locally on Apple Silicon using Rust and MLX.
Use `resut` to manage models and jobs, and `resutd` to run them. Observable
and Research builds also include the optional read-only `resut-mcp` server.

**No public release exists yet.** Releases contain source and release notes.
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
- **Free disk space.** Allow **46 GiB free** for the Standard build and
  Klein BF16 after installing Xcode. Check with `df -h "$HOME"`. The
  download is 15,980,131,745 bytes (14.9 GiB). The originals and conversion
  in the Engine store can take about 28 GiB on a full-copy import. The
  measured release build used about 1.5 GiB, and the native inputs, Rust
  toolchain and Cargo cache used about 0.85 GiB together. Same-volume APFS
  clones can share the original file blocks.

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
Once the first tag is published, clone it into a new directory. For private
review, substitute the supplied clone URL and reviewed branch or commit
for the public URL and tag.

```sh
git clone https://github.com/brampf/resut-engine.git "$HOME/resut-engine" &&
cd "$HOME/resut-engine" &&
git switch --detach v0.1.0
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

Run the next block now to select the built CLI and Klein snapshot. Run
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
revision=e7b7dc27f91deacad38e78976d1f2b499d76a294 &&
snapshot="$HOME/.cache/huggingface/hub/models--black-forest-labs--FLUX.2-klein-4B/snapshots/$revision"
```

## Get the Klein model

Use the distilled FLUX.2 Klein 4B model from Black Forest Labs. The pinned
snapshot is Apache-2.0. The download uses the 18 files listed by the Engine. The publisher
also offers a separate combined checkpoint. This uses macOS curl, plutil and shasum. Each
download is verified before it takes its final name. Rerunning the block
reuses files whose SHA-256 matches. An existing complete snapshot with
the same revision works too.
[Publisher snapshot](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/tree/e7b7dc27f91deacad38e78976d1f2b499d76a294) ·
[Publisher license](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/blob/e7b7dc27f91deacad38e78976d1f2b499d76a294/LICENSE.md).

```sh
(
  set -eu
  umask 077
  scratch=$(mktemp -d)
  trap 'rm -rf -- "$scratch"' EXIT
  receipt="$scratch/klein.json"
  "$resut_cli" model inspect "$model" --revision "$revision" --json > "$receipt"
  count=$(plutil -extract reply.manifest.files raw -o - "$receipt")
  for (( asset=0; asset<count; asset++ )); do
    file=$(plutil -extract "reply.manifest.files.$asset.path" raw -o - "$receipt")
    sha=$(plutil -extract "reply.manifest.files.$asset.sha256" raw -o - "$receipt")
    file=${file#original/}
    dest="$snapshot/$file"
    if [ -f "$dest" ]; then
      actual=$(shasum -a 256 < "$dest")
      if [ "${actual%% *}" = "$sha" ]; then
        continue
      fi
    fi
    mkdir -p "${dest%/*}"
    curl --disable --fail --show-error --location --retry 2 --proto '=https' --proto-redir '=https' \
      "https://huggingface.co/$model/resolve/$revision/$file" -o "$scratch/asset"
    actual=$(shasum -a 256 < "$scratch/asset")
    if [ "${actual%% *}" != "$sha" ]; then
      printf 'SHA-256 mismatch for %s\n' "$file" >&2
      exit 1
    fi
    mv -f -- "$scratch/asset" "$dest"
  done
)
```

## Import, convert and verify

Keep the daemon stopped during model import and conversion. The Engine
verifies the originals again during import, stores them under its private
data root and converts them to the default BF16 format. Rehash performs
a full local verification. Expect the model state `available`.

```sh
"$resut_cli" model import "$model" --revision "$revision" --directory "$snapshot" &&
"$resut_cli" model convert "$model" --revision "$revision" &&
"$resut_cli" model inspect "$model" --revision "$revision" --rehash
```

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
from that directory. Replace `REPLACE_WITH_NEW_TAG` before pasting. When
reviewing private commits, use a local clone and the commit supplied by
the reviewer in place of the public URL and tag.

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

If you want to delete just the imported Klein model and its conversion,
run targeted removal while the CLI still exists. You can skip this step
if you want to keep the Engine store or if you plan to erase all Engine data.

```sh
"$resut_cli" model remove "$model" --revision "$revision" --json
```

To erase all default Engine data instead of removing one model, move
`~/Library/Application Support/de.brampf.resut.engine` to the Trash in
Finder. That removes its models, job records, managed images and settings.
Delete the separately downloaded snapshot at `$snapshot` if you no longer
need it. PNGs in `~/Resut Exports` and the Rust toolchain are separate.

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

Select the exact pinned revision and use the profile reported for the
conversion installed in the configured store.

| Model | Revision | Profiles |
| --- | --- | --- |
| FLUX.2 Klein 4B, distilled | `e7b7dc27f91deacad38e78976d1f2b499d76a294` | `reference` / BF16, `optimized` / U8 or U4 |
| Z-Image-Turbo | `f332072aa78be7aecdf3ee76d5c247082da564a6` | `reference` / BF16, `optimized` / U8 or U4 |

Use a separate store root for each precision. The
[offline store and conversion commands](docs/validation/engine-development.md#offline-model-store)
cover both models and U8 and U4. The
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

## Compatibility

Engine 0.1.x uses CLI, IPC and discovery revision 1. The schema set also describes external evidence
revisions 1 and 2. `resut-mcp` provides the optional revision 1 read-only
tool contract via stdio using explicitly authorized roots. Inspect
`resut --version --json` and `resut capabilities --json` for the running
build and its admitted model profiles. Before 1.0, a breaking public change
bumps the minor version and documents migration.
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
pressure remains unqualified. The 2048² BF16 jobs required explicit
larger budgets on the reference Mac. The packed-profile speed and
quality results apply to the measured workloads. The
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

## License

Original Engine code is MIT. Model assets carry their own terms.
[Engine license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md).
