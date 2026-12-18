# Resut Engine

Resut Engine generates images locally on Apple Silicon using Rust and MLX.
The CLI is `resut`, its per-user daemon is `resutd`, and Observable and
Research include the optional read-only stdio server `resut-mcp`.

**No public release exists yet.** Releases will be source only: you build the
Engine yourself, and no binaries are published. G10 replaces this section with
that guide; until then, see the
[development instructions](docs/validation/engine-development.md#development-checks).
The install procedure below uses a private
review kit with untrusted fixture signatures. Its signing key is public.
Run the kit only if you received it and its checksum list through an
authenticated handoff from the reviewer or builder.

## Verify and install

Use the built-in macOS tools and system Ruby on the reference system.
See [support and limits](#support-and-limits) for the verified configuration.
Open Terminal and start a clean POSIX shell with the system PATH.

```sh
env -i HOME="$HOME" PATH=/usr/bin:/bin:/usr/sbin:/sbin /bin/sh
```

Replace each `REPLACE_WITH_…` value in the command blocks before pasting.
Paste one whole block at a time into the clean shell and continue only
after it succeeds. Keep the same shell for the rest of the procedure.
Verify the SHA-256 of
`SHA256SUMS` against the value supplied independently before running the
checksum list. Use a private copy and keep it private through installation.

```sh
{
  kit='REPLACE_WITH_COPIED_KIT_PATH'
  expected='REPLACE_WITH_INDEPENDENT_SHA256SUMS_DIGEST'
  failed() { printf '%s failed. Stop here.\n' "$1" >&2; return 1; }
  managed_paths() {
    home_dir=$(cd "$HOME" && pwd -P) &&
    export RESUT_INSTALL_ROOT="$home_dir/Library/Application Support/de.brampf.resut.engine.g9c" &&
    export RESUT_DATA_ROOT="$RESUT_INSTALL_ROOT/data" &&
    resut_cli="$RESUT_INSTALL_ROOT/current/bin/resut" &&
    exports="$RESUT_INSTALL_ROOT/exports"
  }
  pear_artifact_id() {
    plutil -extract outcome.outputs.0.id raw -o - "$RESUT_DATA_ROOT/pear-result.json"
  }
  check_pear_export() {
    artifact_id=$(pear_artifact_id) && test -s "$exports/$artifact_id.png"
  }
  unset installer OPENSSL RESUT_RELEASE RESUT_RELEASE_PIN RESUT_FIXTURE_AT &&
  umask 077 &&
  test "$kit" != 'REPLACE_WITH_COPIED_KIT_PATH' &&
  test "$expected" != 'REPLACE_WITH_INDEPENDENT_SHA256SUMS_DIGEST' &&
  kit=$(cd "$kit" && pwd -P) &&
  actual=$(cd "$kit" && shasum -a 256 SHA256SUMS) &&
  test "${actual%% *}" = "$expected" &&
  (cd "$kit" && shasum -a 256 -c SHA256SUMS) &&
  test -x /usr/bin/ruby &&
  "$kit/tools/openssl" version &&
  "$kit/tools/resut-release" --help &&
  export OPENSSL="$kit/tools/openssl" RESUT_RELEASE="$kit/tools/resut-release" &&
  export RESUT_RELEASE_PIN="$kit/untrusted-primary.json" RESUT_FIXTURE_AT=1800000001 &&
  installer="$kit/tools/install" &&
  base="$kit/offer-0.1.0" &&
  upgrade="$kit/offer-0.1.1" &&
  model=black-forest-labs/FLUX.2-klein-4B &&
  revision=e7b7dc27f91deacad38e78976d1f2b499d76a294
} || failed 'Kit verification (check the path and independently supplied digest)'
```

The kit supplies the offline reference verifier and a standalone OpenSSL 3
CLI built from the hash-pinned upstream source. The fixture clock above
applies only to the fixture offer. The verifier still checks the actual
architecture and macOS version. System LibreSSL is unnecessary.

For a future production release, download `release-manifest.json`,
`release-manifest.sig` and the selected archive with its exact signed name
from one tag in the [official GitHub Releases](https://github.com/brampf/resut-engine/releases).
For example, once a stable tag is published, use its version without
the leading `v` to fetch the Standard offer.

```sh
{
  version='REPLACE_WITH_PUBLISHED_VERSION'
  case "$version" in
    ''|*[!0-9.]*) printf 'Set the published version without the leading v.\n' >&2; false ;;
    *) true ;;
  esac &&
  unset offer &&
  download_dir=$(mktemp -d) &&
  url="https://github.com/brampf/resut-engine/releases/download/v$version" &&
  (
    for asset in release-manifest.json release-manifest.sig "resut-engine-$version-macos-arm64-standard.tar.gz"; do
      /usr/bin/curl --disable --fail --location --proto '=https' --proto-redir '=https' \
        --output "$download_dir/$asset" "$url/$asset" || exit 1
    done
  ) &&
  offer="$download_dir" &&
  printf 'Offer saved at %s\n' "$offer"
} || (printf 'Production offer download failed. Stop here.\n' >&2; exit 1)
```

Obtain the production publisher pin and trusted copies of the reference
verifier, installation helper and OpenSSL 3 from an independently
authenticated trust channel. That production bootstrap is pending G10.
With those inputs, use the same commands with the production offer
directory `"$offer"` and paths and run `unset RESUT_FIXTURE_AT` before verification.
Use the system clock. The release signature authenticates the manifest
bytes and binds the expected SHA-256 and size for the chosen archive.
A checksum on its own detects byte changes. The
[trust and recovery policy](docs/adr/0021-release-manifest-and-trust.md)
covers key rotation, compromise and freshness.

Developer ID and notarization are deferred to the release gate. Keep
quarantine and follow macOS policy. Stop if Gatekeeper blocks execution.
The helper carries archive quarantine to the extracted binaries.
Stop on any failed verification or missing trust input.

### Choose the managed paths and verify the offers

The install root holds verified versions, the stable `current/bin/resut`
path, the transaction journal and the release checkpoint. It also holds
the separate daemon data directory. Keep unmanaged installs and their
endpoints outside these paths. Use a fresh root for this reviewer exercise.

```sh
{
  test -n "${installer:-}" &&
  managed_paths &&
  test ! -e "$RESUT_INSTALL_ROOT" && test ! -L "$RESUT_INSTALL_ROOT" &&
  "$installer" verify "$base" standard &&
  "$installer" check "$base" minimal &&
  "$installer" check "$base" observable &&
  "$installer" check "$base" research &&
  user_temp=$(getconf DARWIN_USER_TEMP_DIR) &&
  temp_dir=$(cd "$user_temp" && pwd -P) &&
  RESUT_RUNTIME_ROOT=$(mktemp -d "$temp_dir/de.brampf.resut.engine.XXXXXX") &&
  export RESUT_RUNTIME_ROOT &&
  mkdir -p "$RESUT_INSTALL_ROOT" &&
  mkdir "$RESUT_DATA_ROOT" &&
  printf '%s\n' "$RESUT_RUNTIME_ROOT" > "$RESUT_INSTALL_ROOT/runtime-root"
} || failed 'Offer checks or managed directory setup (use a fresh install root)'
```

`verify` authenticates and checks the selected archive without extraction.
`check` also extracts to a private temporary directory, compares the
executables with the signed digests, runs the staged CLI version check
and checks that Minimal and Standard omit MCP. The checks for Observable
and Research require it. Each install repeats verification under its
installer lock using the latest saved policy. The example policy selects
stable 0.1.x and CLI, IPC and discovery revision 1. It rejects a stale or
replayed offer, incompatible revisions, unexpected variants and host
mismatches before extraction. It selects a specific variant for each
managed root. [Compatibility and schemas](#compatibility).

### Configure the offline Klein model store

The release archives and kit contain no model weights. Obtain the
preconverted **BF16** Klein store separately from the review operator,
as a private directory owned by your account. At minimum it must contain
this subtree under the store root. Transfer the whole revision directory,
preserving contents, read-only file modes and private directory modes.

```text
models/flux2-klein-4b/e7b7dc27f91deacad38e78976d1f2b499d76a294/
  manifest.json
  original/                             # all 18 pinned files listed below
  converted/manifest.json
  converted/text_encoder/model-00001-of-00002.safetensors
  converted/text_encoder/model-00002-of-00002.safetensors
  converted/transformer/diffusion_pytorch_model.safetensors
  converted/vae/diffusion_pytorch_model.safetensors
```

Set the **store root containing `models/`**. Keep the store available at
the same physical path throughout the journey.

```sh
{
  supplied_store='REPLACE_WITH_BF16_STORE_PATH'
  test "$supplied_store" != 'REPLACE_WITH_BF16_STORE_PATH' &&
  test -f "$RESUT_INSTALL_ROOT/runtime-root" &&
  store_path=$(cd "$supplied_store" && pwd -P) &&
  test -f "$store_path/models/flux2-klein-4b/$revision/converted/manifest.json" &&
  printf '%s\n' "$store_path" > "$RESUT_INSTALL_ROOT/model-store-root" &&
  export RESUT_MODEL_STORE_ROOT="$store_path"
} || failed 'Klein store setup (check the path to the store containing models/)'
```

If you receive the **original bundle** instead, use the following exact
files from the pinned [Klein snapshot](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/tree/e7b7dc27f91deacad38e78976d1f2b499d76a294).
A model provider may prepare them on a connected machine first, then
transfer them for offline import. The 18 original files are also the
files under `original/` in a preconverted store.

```text
model_index.json
scheduler/scheduler_config.json
text_encoder/config.json
text_encoder/generation_config.json
text_encoder/model-00001-of-00002.safetensors
text_encoder/model-00002-of-00002.safetensors
text_encoder/model.safetensors.index.json
tokenizer/added_tokens.json
tokenizer/chat_template.jinja
tokenizer/special_tokens_map.json
tokenizer/tokenizer.json
tokenizer/tokenizer_config.json
tokenizer/merges.txt
tokenizer/vocab.json
transformer/config.json
transformer/diffusion_pytorch_model.safetensors
vae/config.json
vae/diffusion_pytorch_model.safetensors
```

For originals, use this block instead of the preconverted store block.
Install with the empty store, then
import and convert with the daemon stopped. Allow about 28 GiB when the
originals require a full copy plus the BF16 conversion. Continue at the
model verification command in the next section.

```sh
{
  snapshot='REPLACE_WITH_PINNED_SNAPSHOT_PATH'
  test "$snapshot" != 'REPLACE_WITH_PINNED_SNAPSHOT_PATH' &&
  test -f "$RESUT_INSTALL_ROOT/runtime-root" &&
  snapshot=$(cd "$snapshot" && pwd -P) &&
  test -f "$snapshot/model_index.json" &&
  printf '%s\n' "$RESUT_DATA_ROOT" > "$RESUT_INSTALL_ROOT/model-store-root" &&
  export RESUT_MODEL_STORE_ROOT="$RESUT_DATA_ROOT" &&
  "$installer" install "$base" standard &&
  "$resut_cli" stop --json &&
  "$resut_cli" model import "$model" --revision "$revision" --directory "$snapshot" --json &&
  "$resut_cli" model convert "$model" --revision "$revision" --json &&
  "$resut_cli" start --json
} || failed 'Klein snapshot setup, install, import or conversion'
```

### Activate and generate a PNG

For the preconverted store, install and activate Standard.

```sh
test -n "${RESUT_MODEL_STORE_ROOT:-}" &&
"$installer" install "$base" standard ||
failed 'Standard activation (configure the model store first)'
```

Verify the model store and check that the daemon is ready. The model
inspection should report the pinned Klein conversion as `available`.
Imports, conversion, verification and generation use local files.
Inspect with `--rehash` to verify the stored files even if a cached
verification receipt exists. A load also verifies the model assets.

```sh
"$resut_cli" model inspect "$model" --revision "$revision" --store-root "$RESUT_MODEL_STORE_ROOT" --rehash --json &&
"$resut_cli" maintenance health --json &&
"$resut_cli" capabilities --json ||
failed 'Model verification or daemon health'
```

Generate with this fixed-seed 256 × 256 BF16
text-to-image request with four steps. The success response includes the
job ID, image dimensions, byte length and SHA-256. Export the PNG from
the daemon to an existing, owned physical directory.

```sh
{
  test -n "${RESUT_DATA_ROOT:-}" &&
  cat > "$RESUT_DATA_ROOT/pear.json" <<'JSON'
{
  "request_revision": 1,
  "task": "text_to_image",
  "model": "black-forest-labs/FLUX.2-klein-4B",
  "revision": "e7b7dc27f91deacad38e78976d1f2b499d76a294",
  "prompt": "A green pear on a white ceramic plate, side view, soft daylight.",
  "width": 256,
  "height": 256,
  "seed": "000000000000002a",
  "profile": "reference",
  "parameters": {"steps": 4, "guidance": 1, "scheduler": "flux2_euler", "precision": "bf16"}
}
JSON
} || failed 'Writing the pear request'
```

```sh
"$resut_cli" generate --request "$RESUT_DATA_ROOT/pear.json" --json > "$RESUT_DATA_ROOT/pear-result.json" &&
artifact_id=$(pear_artifact_id) &&
mkdir -p "$exports" &&
"$resut_cli" artifact export "$artifact_id" --directory "$exports" --json &&
check_pear_export &&
shasum -a 256 "$exports/$artifact_id.png" &&
printf 'PNG saved at %s\n' "$exports/$artifact_id.png" ||
failed 'Pear generation or PNG export'
```

### Upgrade, roll back and recover

Pause other programs that launch the managed CLI and close managed MCP
sessions before changing versions. Keep the same runtime, store and
data settings. Activation defers for jobs or a held lease. The helper
checks the responding daemon against the receipt, drains it, obtains and
releases the idle maintenance lease, stops the daemon, atomically
switches `current`, starts the new daemon and verifies health and
interface revisions. The checkpoint advances only after the new version
is healthy.

```sh
"$installer" install "$upgrade" standard &&
"$resut_cli" --version --json &&
"$resut_cli" maintenance health --json &&
"$installer" rollback 0.1.0 &&
"$resut_cli" --version --json &&
"$resut_cli" maintenance health --json ||
failed 'Upgrade or rollback'
```

Rollback reauthenticates the retained archive and compares the installed
binaries and Metal library to it. It keeps the higher checkpoint, so
offering 0.1.1 again through `install` is a replay. The two fixtures
share the same program and data formats. Recovery authenticates stored
receipts using the configured pin and clock. If those checks fail,
stop and keep the journal and receipts for investigation.

For an interrupted activation, wait until the prior installer has exited.
Keep managed launchers paused. In the same environment, use this command
if `activation/transaction.json` exists. Recovery restores the recorded previous
version, or an inactive endpoint after a failed first install. The
checkpoint is preserved if it already advanced.

If the shell also closed, reopen the clean shell and repeat the kit
checksum and trust setup. That block restores the model and revision,
both offers and the functions used below. Restore the existing paths with
the following commands. The model store path comes from the saved copy.
The PNG check reads the artifact ID from the saved generation result.

```sh
{
  test -n "${installer:-}" &&
  managed_paths &&
  RESUT_RUNTIME_ROOT=$(cat "$RESUT_INSTALL_ROOT/runtime-root") &&
  RESUT_MODEL_STORE_ROOT=$(cat "$RESUT_INSTALL_ROOT/model-store-root") &&
  test -d "$RESUT_RUNTIME_ROOT" && test -d "$RESUT_MODEL_STORE_ROOT" &&
  export RESUT_RUNTIME_ROOT RESUT_MODEL_STORE_ROOT
} || failed 'Restoring the managed environment'
```

```sh
{
  test -n "${RESUT_RUNTIME_ROOT:-}" &&
  if test -f "$RESUT_INSTALL_ROOT/activation/transaction.json"; then
    "$installer" recover
  fi &&
  if test -L "$RESUT_INSTALL_ROOT/current"; then
    "$resut_cli" --version --json &&
    "$resut_cli" maintenance health --json
  fi
} || failed 'Activation recovery or daemon health'
```

### Uninstall

Use the same environment and keep managed launchers paused. The helper stops
the matching managed daemon and removes the current link and the listed
version directories for this managed variant. Keep receipts, the checkpoint,
model assets, job records, exported PNGs and settings. Remove any launcher
or PATH entry you added for this managed CLI.

```sh
"$installer" uninstall 0.1.0 0.1.1 &&
test ! -L "$RESUT_INSTALL_ROOT/current" &&
test ! -e "$RESUT_INSTALL_ROOT/versions/0.1.0/standard" &&
test ! -e "$RESUT_INSTALL_ROOT/versions/0.1.1/standard" &&
test -f "$RESUT_INSTALL_ROOT/release-policy.json" ||
failed 'Uninstall or checkpoint check'
```

Check that the exported PNG survived the upgrade, rollback and uninstall.

```sh
check_pear_export || failed 'Checking the retained PNG'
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

With an active installation and the environment above, try these
commands after the first generation, before uninstalling.

```sh
"$resut_cli" --version --json &&
"$resut_cli" status --json &&
"$resut_cli" job list --json &&
"$resut_cli" model list --json ||
failed 'CLI inspection'
```

```sh
artifact_id=$(pear_artifact_id) &&
"$resut_cli" artifact inspect "$artifact_id" --json ||
failed 'Artifact inspection'
```

Use `generate --detach` for the job ID and `job status ID`, `job wait ID`
or `job cancel ID` from another process. Use `--events jsonl` on
generation or wait to stream events. See the [CLI and lifecycle contract](docs/adr/0008-lifecycle.md).

## Compatibility

Engine 0.1.x fixtures use CLI, IPC, discovery, release manifest and
publisher pin revision 1. The schema set also describes external evidence
revisions 1 and 2. `resut-mcp` provides the optional revision 1 read-only
tool contract via stdio using explicitly authorized roots. Inspect
`resut --version --json` and `resut capabilities --json` for the running
build and its admitted model profiles. Before 1.0, a breaking public change
bumps the minor version and documents migration.
[Public schemas](schemas/README.md) · [Compatibility policy](docs/adr/0004-compatibility.md).

## Security boundaries

The private Unix socket checks the peer's effective user ID. Keep the
per-user endpoint, installation and data roots private. The daemon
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

The packages declare macOS **27.0.0 as their packaging floor**.
Physical support is verified only on the configuration above. The
normal-pressure switching, disk-full, crash and damaged-store cases
have physical evidence. Refusal under deliberate physical memory
pressure remains unqualified. The 2048² BF16 jobs required explicit
larger budgets on the reference Mac. The packed-profile speed and
quality results apply to the measured workloads. The
[claims and support matrix](docs/validation/G9c-claims-support.md) lists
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
[Build the local fixture kit and see the rehearsal record](docs/validation/G9c-install-journey.md) ·
[README audit](docs/validation/G9c-documentation-audit.md) ·
[Legal and provenance audit](docs/validation/G9c-legal-provenance.md) ·
[Requirements](docs/requirements/Resut_Engine_Requirements.md).

## License

Original Engine code is MIT. Model assets carry their own terms.
[Engine license](LICENSE).
