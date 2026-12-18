# Resut Engine

*Dreams made visible.* A CLI-first, local image-generation engine for Apple Silicon,
written in Rust on MLX: persistent daemon (`resutd`), public CLI (`resut`) and an
optional read-only MCP server (`resut-mcp`). Initial models: FLUX.2 Klein 4B (distilled)
and Z-Image-Turbo, BF16 reference first.

## Status

The [G4 public contracts](schemas/README.md) include Engine-owned JSON Schemas,
Rust types, state machines and labelled conformance fixtures. The `resut`
CLI manages the pinned FLUX.2 Klein 4B and Z-Image-Turbo bundles offline
and serves both through the local daemon.
Runtime milestones are tracked in [PLAN.md](PLAN.md).

The internal `resut-flux` and `resut-z-image` crates run the pinned BF16
pipelines from verified local conversions and explicit initial samples.
Z-Image-Turbo uses FP32 NCHW noise and the fixed guidance-zero path.
Pipeline verification is tracked in [RESULTS.md](docs/validation/RESULTS.md).

## Verify, install and update a release

E2 stages local fixture packages. Production distribution starts after G10
provisions publisher trust and approves publication. The official download
source is [Engine GitHub Releases](https://github.com/brampf/resut-engine/releases).
For a production install, obtain a trusted copy of the offline verifier and
a production publisher pin through your existing authenticated trust
channel. Use a private download directory on a supported arm64 Mac.
Download the selected variant's archive, `release-manifest.json` and
`release-manifest.sig` from the same official release. Use the exact asset
basenames. Keep downloads private from verification through installation.

### Verify the signature with OpenSSL

Use OpenSSL 3 with Ed25519 support. The system LibreSSL on macOS may lack
it. Set `OPENSSL` to the verified OpenSSL executable if it is named
differently or outside your PATH. The pin below comes from your existing
trust store. `pin` contains the key ID, key validity window and raw
32-byte public key in padded base64. First verify the original manifest
bytes and then verify the archive with the reference verifier before
extracting anything.

```sh
set -eu
: "${OPENSSL:=openssl}"
pin=trusted-release-key.json
manifest=release-manifest.json
signature=release-manifest.sig
pubder=publisher-ed25519.der

# Wrap the pinned raw key in Ed25519 SubjectPublicKeyInfo for OpenSSL.
key_b64=$(plutil -extract public_key_base64 raw -o - "$pin")
{
  printf '302a300506032b6570032100' | xxd -r -p
  printf '%s' "$key_b64" | "$OPENSSL" base64 -d -A
} > "$pubder"
test "$(wc -c < "$pubder" | tr -d ' ')" = 44
test "$(wc -c < "$signature" | tr -d ' ')" = 64
"$OPENSSL" pkeyutl -verify -pubin -keyform DER -inkey "$pubder" \
  -rawin -in "$manifest" -sigfile "$signature"
```

To run the same commands from the checkout root against the stable
synthetic fixture, set the four input and output paths below in the
preceding block. The test matrix runs the OpenSSL command and reference
verifier on all labelled cases. A valid signature authenticates a
document from the given pin. Compatibility, release identity, freshness
and the archive's bytes are separate checks.

```sh
pin=schemas/fixtures/release/untrusted-primary.json
manifest=schemas/fixtures/release/documents/valid-stable.json
signature=schemas/fixtures/release/documents/valid-stable.sig
mkdir -p build
pubder=build/untrusted-fixture-ed25519.der

cargo build --locked -p resut-release
OPENSSL="${OPENSSL:-openssl}" tools/release/check-openssl
```

### Verify the selected archive

Keep a local policy in the managed root as `release-policy.json`. This
example is the initial policy for a user choosing Standard and supporting
Engine 0.1.x with CLI, IPC and discovery revision 1.

```json
{
  "variant": "standard",
  "version_min": "0.1.0",
  "version_before": "0.2.0",
  "cli": {"min": 1, "max": 1},
  "ipc": {"min": 1, "max": 1},
  "discovery": {"min": 1, "max": 1},
  "allow_prerelease": false,
  "high_water": null
}
```

Set `high_water` to `{"version":"X.Y.Z","sequence":N}` after a successful
activation. Always use that saved policy for upgrades. Stable is the
default. Set `allow_prerelease` to true only for an intentional prerelease
installation compatible with the specified version interval. An offer
must have a higher version and sequence than the checkpoint. Preserve
the checkpoint across rollback and uninstall. Use the system clock and
stop on any verification failure.

```sh
resut-release verify "$pin" "$manifest" "$signature" "$archive" "$policy" > verified.json
```

Set `archive` to the downloaded archive path and `policy` to your saved
local policy. The verifier checks the signature, signed key ID, repository,
product, host, revisions, version policy, filename, byte length and SHA-256.
`verified.json` contains the authenticated manifest and selected archive
entry. The signature authenticates publisher metadata. Gatekeeper enforces
separate macOS code-signing and quarantine policy. Retain quarantine and use
the supported macOS workflow. If execution is blocked, stop the
installation and consult the release's support information.

### Install and activate

Use a clean shell for the managed endpoint and keep the same settings for
every command in the transaction. Set `version` and `variant` from the
verified result. Use a private staging directory under the same root as
the version directories. Run each step only after the previous step succeeds.

```sh
umask 077
root="$HOME/Library/Application Support/de.brampf.resut.engine"
export RESUT_RUNTIME_ROOT="$(getconf DARWIN_USER_TEMP_DIR)de.brampf.resut.engine.managed"
export RESUT_DATA_ROOT="$root"
export RESUT_MODEL_STORE_ROOT="$root"
mkdir -p "$root"
mkdir "$root/activation"
target="versions/$version/$variant"
staging=$(mktemp -d "$root/.stage.XXXXXX")
tar -xzf "$archive" -C "$staging"
"$staging/bin/resut" --version --json
shasum -a 256 "$staging/bin/resutd"
```

Use existing owned directories and inspect any existing `current` link.
`mkdir "$root/activation"` is exclusive. A pre-existing transaction
directory requires deferral or recovery. Compare the staged CLI identity
with the selected `cli_build`, and the daemon and any MCP executable
hashes with their signed digests. Check that the variant directory is
absent. Create its parent and rename the complete staging directory into
place within the same filesystem. Save the verified manifest and signature
under `receipts/<SemVer>/<variant>/`, along with the exact selected archive
entry. Repeat package verification under the transaction lock against the
latest saved checkpoint if verification preceded acquisition.

For an upgrade, use the direct old version's CLI path with the managed
endpoint settings. Match `maintenance status --json` against the old
verified receipt before sending lifecycle commands. Stop when a different
daemon responds or a measurement lease is held. During this transaction
pause cooperating managed launchers and close their MCP sessions.

1. Run `"$old_cli" maintenance drain --json`. Poll
   `"$old_cli" maintenance status --json` until `active_job` is null and
   `waiting_jobs` is zero. Keep waiting or defer if work remains.
2. Run `"$old_cli" maintenance lock --json` in another terminal with the
   same endpoint settings. Keep the command running after the grant
   reports `maintenance_locked: true`. Record the previous `current`
   link and the intended target in `activation/previous` and
   `activation/candidate`. A first installation records an empty
   previous target and confirms the managed endpoint is stopped.
3. For an upgrade, terminate and reap the old lock command while the
   installer lock remains held and the old daemon stays drained. Run
   `"$old_cli" stop --json` and confirm stopped. Stop defers while the
   daemon lease is held. Switch the link with the two commands below.
   Only the managed installer may change the link.
4. Start `"$root/current/bin/resut" start --json`. Check
   `--version --json`, `maintenance health --json` and `capabilities --json`
   through that same CLI. Require a ready daemon matching the signed
   version, commit, variant and daemon digest, and the advertised
   interface revisions. Open new MCP sessions only after health passes.
5. Atomically replace `release-policy.json` with its updated checkpoint
   on that same filesystem, then remove the completed transaction files
   and directory to unlock activation. The stable CLI is
   `"$root/current/bin/resut"`. Use the same managed environment for
   calls to it. Keep explicitly configured external CLI paths and their
   endpoints outside managed activation.

```sh
ln -s "$target" "$root/activation/current.next"
mv -fh "$root/activation/current.next" "$root/current"
```

### Roll back or uninstall

On activation failure keep the installer lock. Confirm the responding
daemon's identity, then drain and stop the verified failed version if
present. Restore the recorded earlier relative link using the same
atomic rename, then start and check health against the earlier receipt
before unlocking. On first-install failure remove the failed
`current` link once its daemon is stopped. If activation was interrupted,
first establish that the transaction has no running owner. Use its saved
targets, receipts and the authenticated status to complete recovery
while cooperating launchers remain paused. Preserve the checkpoint from
the last accepted release.

For an explicit rollback, choose a retained verified installation
with compatible data and settings. Check the installed hashes against
its retained receipt and follow the same drain, lock, switch and health
procedure. This local recovery operation keeps the higher release
checkpoint. E2 makes no data migration. A future schema-changing release
needs a documented reversible migration and qualified backup/restore
procedure before crossing that boundary.

For uninstall, acquire the same installer lock, drain and stop only the
matching managed daemon, then remove the managed `current` link and the
specific Engine version directories you intend to uninstall. Retain the
release checkpoint, receipts, settings, model cache and evidence. Remove
any user-added launcher or PATH entry pointing into the managed tree.
Keep other installations and runtime endpoints outside this operation.

### Build a local fixture package

On native Apple Silicon, load the [prepared native build environment](#development-checks)
in a clean checkout, then run one variant at a time. The command builds
the binaries locally, stages them under `build/release/<variant>/`, and
writes normalized archives, provenance, notices, checksums and a fixture
manifest. Set `OPENSSL` for fixture signing. Each run requires an unused
variant output directory. With the same commit, tools and inputs, the
archive uses fixed file order, modes, ownership and timestamps. The
provenance records the compiler, SDK, archiver, dependency locks and flags.

```sh
. ./tools/native/env.sh
tools/release/package standard --fixture-sign
```

Omit `--fixture-sign` to emit an unsigned manifest. A signed local
package is still a fixture. Use the untrusted pin and
`resut-release verify ... --fixture --at 1800000001` with the initial
policy above for its acceptance check. Its payload is distinct from the
small text archives under `schemas/fixtures/release/`. See the [release
and trust ADR](docs/adr/0021-release-manifest-and-trust.md) for the formats
and rotation policy.


## Generate the pear workload through the CLI

From the checkout root, prepare the documented [native environment](#development-checks)
and build the two sibling executables. Use a single local store containing
both imported and converted bundles. The reference checkout's verified
store is `build/g6a-model-store`. Omit the override to use the default store.
On the shared reference Mac, hold `lockf -n -k "$RESUT_GPU_LOCK"`
around the entire generation sequence, including daemon stop.

```sh
. ./tools/native/env.sh
cargo build --locked --release -p resut
export RESUT_MODEL_STORE_ROOT="$PWD/build/g6a-model-store"
export RESUT_DATA_ROOT="$PWD/build/g6c-pear-data"
export RESUT_RUNTIME_ROOT="$PWD/build/g6c-pear-run"
resut_cli="$PWD/build/target/release/resut"
flux_pear="$PWD/tests/fixtures/g5c/pear.json"
z_pear="$PWD/tests/fixtures/g6c/pear-z-image.json"

"$resut_cli" start --json
"$resut_cli" generate --request "$flux_pear" --json
"$resut_cli" generate --request "$flux_pear" --json
"$resut_cli" generate --request "$z_pear" --json
"$resut_cli" generate --request "$z_pear" --json
"$resut_cli" generate --request "$flux_pear" --json
"$resut_cli" stop --json
```

The blocking generation command returns a terminal result. Its output
entry provides the PNG's SHA-256, byte length, dimensions and artifact ID.
`resut artifact inspect ID --json` verifies the referenced artifact while
the daemon is running. Managed output and job records survive a clean stop.
The result reports the measured MLX allocator high-water mark as
`mlx_peak_bytes`, including model load on a cold job. The result also
reports end-of-job active and cached bytes and the admission estimate.
For external CLI measurements, the sequence covers cold FLUX, warm FLUX,
the switch to Z-Image, warm Z-Image and the switch back with both models
resident. For cold Z-Image, start a fresh daemon and reverse the request
order. Use the same budget in both runs and record it with the results.
Use `status --json`, `model list --json` and the generation results
to identify daemon readiness, residency and allocator scope. Prefix each
blocking `generate` with `/usr/bin/time -p` for elapsed CLI time and sample
the `resutd` process separately for system memory. The result's MLX
high-water mark measures the allocator inside that daemon.

For the G8a 512×512 measurements, first load the native build environment.
Build and run each revision from the checkout root using the same build
configuration, verified model store, and shared GPU lock.

```sh
. ./tools/native/env.sh
cargo build --locked --release -p resut
lockf -n -k "$RESUT_GPU_LOCK" sh tools/native/measure-daemon z-image
lockf -n -k "$RESUT_GPU_LOCK" sh tools/native/measure-daemon klein
```

Each invocation starts a fresh daemon with the default admission budget.
It runs the pear fixture once cold and five times warm, at four steps for
Klein and the default nine steps for Z-Image. The JSON lines report blocking CLI
wall time in seconds, the output PNG hash, the daemon lifetime maximum
physical footprint, and the separate job-scoped MLX allocator counters.
Use the median of the five warm times. The cold footprint includes startup
and loading. Later footprint readings are cumulative across jobs in the
same daemon. The footprint probe queries Darwin's
`ri_lifetime_max_phys_footprint` for the process serving the isolated socket.
The `-k` flag preserves the shared lock file after release. Without it, lock ordering and inode identity are not guaranteed. The `-n` flag requires an existing lock file.

`generate --detach --json` returns the job ID immediately.
`job list --json`, `job status ID --json`, `job wait ID --json` and
`job cancel ID --json` work across CLI processes. Use `--events jsonl` on
generation or wait to stream events. Stopping drains admitted jobs.
Restart marks orphaned jobs interrupted and leaves their status queryable.
Only `start` launches the daemon. `status --json`, `capabilities --json`
and `--version --json` expose daemon state, negotiated limits and build
identity respectively.

Remove the runtime and data overrides to use the per-user endpoint and
`~/Library/Application Support/de.brampf.resut.engine/`. Use absolute
override paths with private, user-owned roots and physical directory
components. The runtime socket path must
fit macOS `sockaddr_un`. The start command inherits daemon settings.
`RESUT_MEMORY_BUDGET_BYTES` sets the admission budget (default 75% of physical
memory). Switching is driven by the pinned model and revision in the
request. With the default settings, the daemon keeps the other model only
when its full weights and the requested peak together fit in half of
physical memory. An explicit budget also sets the dual-residency ceiling.
The daemon unloads an idle model before allocating when the combined plan
exceeds that ceiling. If the requested job exceeds the admission budget on
its own, the daemon refuses it before creating a job.
Klein maps the sealed BF16 text-encoder weights read-only from the verified
store. The admission planner still charges the full weight bytes.
[File-backed weight decision](docs/adr/0016-klein-file-backed-weights.md).
Each model in `capabilities --json` reports `admissible_max_square`, the
largest supported square side that passes the daemon's current memory
plan, allowing for the release of idle weights. Zero means no square fits
the plan. The `width` and `height` ranges describe the static model profile.
Submission also checks queue capacity and host memory pressure. At submission
and worker checkpoints, elevated pressure triggers idle model reclamation
and a re-check for up to two seconds. Running and queued jobs protect their
models from eviction. Persistent pressure or a dispatch that cannot fit with
protected weights returns `resource_refused`. The model states reported in
capabilities and model queries follow the actual load and unload transitions.
On the 64 GiB reference Mac, both 2048 × 2048 workloads exceed the default
admission budget. The registered maximum was verified at explicit budgets
of 56 GiB for FLUX and 61 GiB for Z-Image.
[Measured peaks and budget decision](docs/validation/RESULTS.md#g6c-two-model-daemon-serving).

`RESUT_WAITING_JOBS` and `RESUT_CONNECTIONS` can lower the
default limits of 16 waiting jobs and 32 connections.
[Daemon and storage decision](docs/adr/0011-local-flux-daemon.md).
[Two-model residency, memory and seed decision](docs/adr/0015-two-model-serving.md).
[Pressure-aware residency decision](docs/adr/0023-pressure-aware-residency.md).
[Reference Mac switching results](docs/validation/G9d-residency.md).

The G9b restart completed the repeated switching workloads at normal
pressure. The bounded physical pressure trial stayed at normal pressure
through its 8 GiB helper cap, leaving physical pressure refusal unqualified.
[G9b restart results](docs/validation/G9b-restart.md) ·
[G9b completion results](docs/validation/G9b-completion.md).

## Export a generated artifact

With the daemon running, use the artifact ID from the generation result
and an existing destination directory.

```sh
mkdir -p "$PWD/build/exports"
resut artifact export "$artifact_id" --directory "$PWD/build/exports" --json
```

The daemon authorizes the directory for this request if it is owned by the
authenticated calling user and every component of the absolute path can be
opened without following symlinks. Use a physical path such as the output
of `pwd -P` if a directory is normally reached through a symlink.
The daemon verifies the source and staged copy against the recorded byte
length and SHA-256, then publishes the PNG atomically without overwriting
any existing target. The JSON response contains `reply.kind` set to
`artifact_export`, `reply.artifact` with the original metadata and
`reply.path` with the relative filename `<artifact-id>.png`.

| Condition | Error code | Exit | `context.resource` |
| --- | --- | --- | --- |
| Unknown or expired artifact | `not_found` | 4 | Artifact ID |
| Destination missing | `not_found` | 4 | `export_destination_missing` |
| Destination component is a file or other non-directory | `unsafe_path` | 2 | `export_destination_not_directory` |
| Destination contains a symlink | `unsafe_path` | 2 | `export_destination_symlink` |
| Destination contains a dot component | `unsafe_path` | 2 | `export_destination_traversal` |
| Destination component is too long | `unsafe_path` | 2 | `export_destination_invalid` |
| Destination directory belongs to another user | `permission_denied` | 4 | `export_destination_not_owned` |
| Destination cannot be accessed or written | `permission_denied` | 4 | `export_destination_not_writable` |
| Staging directory cannot be kept private, including an inherited ACL | `permission_denied` | 4 | `export_staging_not_private` |
| Target already exists | `invalid_input` | 2 | `export_target_exists` |
| Source unreadable or source/copy fails size or SHA-256 verification | `integrity_failed` | 5 | Artifact ID |
| Other destination I/O failure | `execution_failed` | 5 | `export_destination_io` |
| Daemon unavailable | `unavailable` | 4 | |

[Artifact export authorization and publication](docs/adr/0002-paths-and-permissions.md#artifact-export-authorization-e3).

## External measurements and evidence

Run `resut measurement lock SESSION --ttl-seconds 300 --json` as a
child process with stdout piped. Read its first JSON line before starting
measurements. The process owns the lease until it exits or the requested
1–3600 second TTL expires. Submit and wait for jobs through separate
connections to the same daemon. `resut status --json` reports the holder,
acquisition time and expiry in `measurement_lease`. Keep using the same
runtime root for all participants.

Installation clients use `resut maintenance lock --json` to acquire the
idle activation lease. While either lease is held, competing activation
and stop requests defer. The measurement lease also defers model-store
mutations through that endpoint. See the [CLI and socket lifecycle protocol](docs/adr/0008-lifecycle.md).

External harnesses can export revision 2 evidence bundles with their own
producer identity. Both revisions have downloadable schemas and fixture
instances in the [public schema documentation](schemas/README.md#external-evidence).

## Read-only MCP evidence

Build the standalone stdio server with
`cargo build --locked --release -p resut-mcp`. It supports MCP
2025-11-25 and runs independently of the daemon. A client starts it as
a subprocess with an absolute executable path and explicit root aliases.
There is no default root or automatic launch.

To export a retained Engine job, run the following while its daemon is
available. Choose a completed job ID from the CLI.

```sh
resut_job_id=JOB_ID_FROM_CLI
resut_evidence="$PWD/build/reviewer-engine-evidence"
(
  set -eu
  umask 077
  mkdir -p "$resut_evidence/$resut_job_id"
  resut job status "$resut_job_id" --json > "$resut_evidence/$resut_job_id/.job.json"
  mv "$resut_evidence/$resut_job_id/.job.json" "$resut_evidence/$resut_job_id/job.json"
)
```

Set your MCP client's stdio command and arguments to the expanded values
in this invocation. The Engine daemon can be stopped. For the G7c
review, `build/g7c-accept/kill/evidence` also contains the retained
Engine snapshot from the lifecycle check.

```sh
"$PWD/build/target/release/resut-mcp" \
  --engine-root engine "$resut_evidence" \
  --bundle-root g8a-klein "$PWD/build/g7c-external/g8a-klein" \
  --bundle-root g8a-z-image "$PWD/build/g7c-external/g8a-z-image" \
  --bundle-root g7b-klein-minimal "$PWD/build/g7c-external/g7b-klein-minimal"
```

Use `--bundle ALIAS ABSOLUTE_DIR` to authorize an individual directory
containing `bundle.json`. Use private roots for Engine snapshots and
authorize only evidence you intend to disclose. MCP returns measurement
and provenance metadata. Prompts, compiler flags and file contents are
withheld. Artifact metadata from external bundles is returned after
checking its length and SHA-256.

To perform the MCP-006 reviewer exercise, use `list_runs` to find
trials in the three Benchmark roots. Continue with `next_cursor` until
it is null. Use each `root` and `entry` with `inspect_run` to group
trials by run, suite revision and producer build commit. Compare
`daemon_physical_footprint`, `mlx_peak_bytes` and
`mlx_model_load_peak_bytes` with `list_metrics`, including each
measurement's source, aggregation and availability. Use `list_stages`
and `list_artifacts` to check recorded stage coverage, image dimensions
and digests. Relate the G8a Klein and Z-Image results to the G7b Klein
control. Cite run and trial IDs, identify plausible explanations and
choose a follow-up that tests one of them using the recorded settings.
The bundle revisions record the suite, model and environment, with no
standard field for the full request, cohort labels or trial order.
Record these gaps in the exercise. The separate Engine snapshot shows
the level of detail available for a locally reproduced workload.

[Protocol and evidence access decision](docs/adr/0018-read-only-mcp.md).

## Offline model store

Build the CLI with `cargo build --locked --release -p resut` after loading
the native environment. Use the pinned snapshot already in your local
Hugging Face cache.

```sh
resut_cli="$PWD/build/target/release/resut"
model=black-forest-labs/FLUX.2-klein-4B
revision=e7b7dc27f91deacad38e78976d1f2b499d76a294
snapshot="$HOME/.cache/huggingface/hub/models--black-forest-labs--FLUX.2-klein-4B/snapshots/$revision"

"$resut_cli" model list
"$resut_cli" model inspect "$model" --revision "$revision"
"$resut_cli" model import "$model" --revision "$revision" --directory "$snapshot"
"$resut_cli" model convert "$model" --revision "$revision" --json
```

Inspect shows expected assets, checksums and license before import. Import
requires the complete 18-file local bundle. The store clones originals
on the same APFS volume when supported and copies bytes on other volumes.
Both paths verify SHA-256 and seal independent store files. Allow about
28 GiB when the originals require a full copy plus the BF16 conversion. Add `--store-root "$PWD/build/local-model-store"`
to every invocation to use an isolated store. The default data root is
`~/Library/Application Support/de.brampf.resut.engine`.

For Z-Image-Turbo, use these values and an isolated store root with the
same commands. Its 19 originals and six converted shards occupy about
49.5 GiB together. The conversion rounds the FP32 transformer to BF16.

```sh
model=Tongyi-MAI/Z-Image-Turbo
revision=f332072aa78be7aecdf3ee76d5c247082da564a6
snapshot="$HOME/.cache/huggingface/hub/models--Tongyi-MAI--Z-Image-Turbo/snapshots/$revision"
store="$PWD/build/local-model-store"

"$resut_cli" model import "$model" --revision "$revision" --directory "$snapshot" --store-root "$store"
"$resut_cli" model convert "$model" --revision "$revision" --store-root "$store"
"$resut_cli" model list --store-root "$store"
```

The model becomes `available` after conversion. Offline list and inspect
verify committed assets with SHA-256 and reuse the receipt while file
identities match. Receipts live under `model-verification/` in the Engine
data root (`RESUT_DATA_ROOT` can override it). Use `--rehash` on either
command to run full offline verification immediately. Use `--store-root`
to select an offline catalog while the daemon is running. Full SHA-256
verification runs before model load. Stop the daemon before mutating its
leased store. `resut model remove MODEL --revision SHA` removes the
originals and conversion for the specified revision from the Engine store. Add
`--json` to any model operation for the public machine contract.
[FLUX store and conversion](docs/adr/0009-offline-flux-model-store.md),
[Z-Image-Turbo catalog and conversion](docs/adr/0013-z-image-model-store.md).

### 8-bit conversion and generation

The 8-bit profile packs eligible denoiser matrices into groupwise affine
weights and keeps the text encoder, VAE and scheduler at their reference
precision. Each model revision has one conversion in a given store.
Use a separate root for 8-bit so the BF16 store remains available for
reference runs. The import can use each pinned local snapshot or the
verified `original/` directory from an existing Engine entry.

```sh
. ./tools/native/env.sh
cargo build --locked --release -p resut --bins
resut_cli="$PWD/build/target/release/resut"
store="$PWD/build/g8b-model-store"
: "${RESUT_GPU_LOCK:?set to the shared GPU lock file}"

convert_q8() {
    model=$1 pipeline=$2 revision=$3 source=$4
    "$resut_cli" model import "$model" --revision "$revision" --store-root "$store" \
        --directory "$PWD/build/$source/models/$pipeline/$revision/original" --json
    lockf -k "$RESUT_GPU_LOCK" "$resut_cli" model convert "$model" \
        --revision "$revision" --store-root "$store" --q8 --json
}
convert_q8 black-forest-labs/FLUX.2-klein-4B flux2-klein-4b \
    e7b7dc27f91deacad38e78976d1f2b499d76a294 g5a-model-store
convert_q8 Tongyi-MAI/Z-Image-Turbo z-image-turbo \
    f332072aa78be7aecdf3ee76d5c247082da564a6 g6a-model-store
```

Start the daemon with `RESUT_MODEL_STORE_ROOT` pointing to the chosen
store. For an 8-bit entry, `resut capabilities --json` reports
`profiles: ["optimized"]`, `precision: ["u8"]` and the admissible square
size for that entry's actual resident weight bytes. Set both
`"profile": "optimized"` and `"parameters": {"precision": "u8"}` in the
generation request, retaining the workload's other parameters. Success
reports `affine_q8` in effective optimizations. A request specifying
the other mode returns `unsupported_capability`. To switch conversions
of a model, stop the daemon and start a new epoch with the other store.

For reviewer comparisons, build the previous main and the candidate
as separate release binary pairs using the same build command and
native inputs. Use the BF16 store with the baseline. Use the 8-bit
store with the candidate and keep the original workload prompt, seed,
dimensions and steps. For a same-build BF16 control, run the candidate
with the BF16 store and the original reference request. Run the measurement
cohorts under the GPU lock, including daemon start and stop.
[8-bit format and qualification](docs/adr/0019-8-bit-qualification.md).

### 4-bit conversion and reviewer runs

The 4-bit profile uses the same denoiser matrix selection as 8-bit, with
eight codes per word. Use the import commands above with
`store="$PWD/build/g8c-model-store"` and replace `--q8` with `--q4`.
Conversion uses Metal and holds `$RESUT_GPU_LOCK`.

Start a fresh daemon epoch with `RESUT_MODEL_STORE_ROOT` pointing to the
4-bit store. Hold the shared GPU lock from daemon start through stop. Capabilities
report the installed `optimized` profile, `u4` precision and the
admissible square size. Set the request profile to `optimized` and
`parameters.precision` to `u4`. The result reports `affine_q4`.

For paired comparisons, use the same prompt, seed, dimensions and steps
in separate daemon epochs. Use the original reference request with the
BF16 store and `optimized` / `u8` with the 8-bit store. Run Klein at
512×512 and four steps and Z-Image at 512×512 and nine steps. The
[qualification record](docs/validation/RESULTS.md#g8c--production-4-bit-qualification)
has the numerical results and independent image review.
[4-bit format and contract](docs/adr/0020-4-bit-qualification.md).

## Documents

- Requirements: [docs/requirements/Resut_Engine_Requirements.md](docs/requirements/Resut_Engine_Requirements.md)
- Verification strategy (proposal): [docs/validation/verification-strategy.md](docs/validation/verification-strategy.md)
- G0 clean-room process and licensing: [docs/validation/G0-clean-room-licensing.md](docs/validation/G0-clean-room-licensing.md)
- How agents work in this repository: [AGENTS.md](AGENTS.md)

## Observability

Build the following from the same clean commit after loading `tools/native/env.sh`.
Each command writes `resut` and `resutd` together under its target directory's
`release/` path. Standard is the default when no feature flags are supplied.

```sh
cargo build --locked --release -p resut --bins --no-default-features --target-dir build/variants/minimal
cargo build --locked --release -p resut --bins --no-default-features --features telemetry --target-dir build/variants/standard
cargo build --locked --release -p resut --bins --no-default-features --features profiling --target-dir build/variants/observable
cargo build --locked --release -p resut --bins --no-default-features --features diagnostics --target-dir build/variants/research
```

Check the CLI with `resut --version --json` and the running daemon with
`resut capabilities --json`. Their build identities include variant,
compiled collector flags and the digest of each actual executable. Run
each pair with its own private runtime and data roots when comparing variants.

Set collector switches in the environment of `resut start`. Restart the
daemon to change them. A switch only applies when its collector was compiled in.

| Setting | Default | Effect |
| --- | --- | --- |
| `RESUT_TELEMETRY=0\|1` | `1` in Standard and above | Run, queue, stage and completed-step durations, memory and cache counters |
| `RESUT_PROFILING=0\|1` | `1` in Observable and Research | Host operation spans, residency decisions and observable model residence |
| `RESUT_DIAGNOSTICS=0\|1` | `0` in Research | Tensor dimensions, dtype and bounded aggregate statistics |
| `RESUT_TRACE_EVERY` | `1` | Sample the first and then every Nth dispatch, up to 1,000,000 |
| `RESUT_TRACE_CAPACITY` | `128` | Retain up to N events per trace, with a maximum of 128 to fit the terminal event |

Inspect successful sampled jobs with `resut job wait <job-id> --json`.
The existing outcome `measurements` array links observations to the
result's job, effective settings, outputs and build identity. Use
`collector_dropped_events` and `collector_failures` to assess coverage.
Unavailable observations include a reason and a null value. Minimal
generates with no collectors. All variants generate independently of MCP.
Diagnostics are retained with the private job record and its existing
authorization and pruning. See the [metric boundaries and privacy rules](docs/adr/0017-observability-builds.md).

With Research diagnostics enabled, repeated denoising operations use inclusive
step ranges such as `denoiser_steps_01_to_09`. Each range summarizes the tensor
samples and, when profiling is on, the total host operation time. Completed
denoising steps still have individual stage durations. Capacity 128 covers all
Klein step counts and guarantees complete Z-Image traces through 32 steps with
all Research collectors enabled. Longer requests can report drops depending on
the collected measurements and residency. See the [capacity bounds and reference
Mac results](docs/validation/G9e-research-trace.md).

The reference Mac met the Standard warm-time and daemon-footprint budgets
for both models in the BF16 512² paired comparisons.
[G9b instrumentation results](docs/validation/G9b-completion.md#instrumentation-results).

To measure overhead through the public CLI, run the native procedure on the
reference Mac with `$RESUT_GPU_LOCK` set and the retained stores available.
For a variant comparison, build Minimal and the measured variants from the
same commit. Use the same model, workload and host conditions, and record the
environment switches.

```sh
: "${RESUT_GPU_LOCK:?set to the shared GPU lock file}"
lockf -n -k "$RESUT_GPU_LOCK" sh tools/native/measure-daemon klein build/variants/standard/release
lockf -n -k "$RESUT_GPU_LOCK" env RESUT_DIAGNOSTICS=1 sh tools/native/measure-daemon z-image build/variants/research/release
```

## Development checks

Use native arm64 macOS, rustup and a selected full Xcode installation with
its Metal Toolchain. Rust, rustfmt and Clippy are pinned in
[`rust-toolchain.toml`](rust-toolchain.toml) and rustup installs them on
first use. Check Xcode before fetching the native inputs. If the Metal
preflight fails, install the component with
`xcodebuild -downloadComponent MetalToolchain`, then rerun the check.

```sh
./tools/native/preflight
./tools/native/setup
cargo fetch --locked --target aarch64-apple-darwin
. ./tools/native/env.sh
```

Setup verifies and unpacks CMake, MLX and the other archives in
[`tools/native/inputs.lock`](tools/native/inputs.lock) under
`build/native/`. The environment uses those inputs and makes Cargo and
CMake FetchContent offline. If Xcode's launcher cannot discover an
already installed Metal compiler, set `RESUT_METAL_COMPILER` to the
installed `metal` executable before preflight. The wrapper supplies the
selected Xcode SDK. For a fresh build, select an unused target directory.

```sh
export CARGO_TARGET_DIR="$PWD/build/clean-target" CMAKE_BUILD_PARALLEL_LEVEL=6
unset RESUT_GPU_TESTS
cargo fmt --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo clippy --locked --workspace --all-targets --no-default-features -- -D warnings
cargo test --locked --workspace
```

The default Cargo output directory is `build/target`. The pure tier exercises
contracts, store integrity, CLI model management and exact pipeline fixtures
on the CPU. GitHub Actions runs it on hosted arm64 macOS with
`RESUT_CPU_ONLY=1`, which builds MLX's CPU backend for headless tests.
Use a separate Cargo target directory for this setting. The CI package
matrix builds with Metal for all four variants and compares two Standard
packages. [CI and reproducibility decisions](docs/adr/0022-ci-and-reproducible-builds.md).

The **GPU and model tiers are reference-Mac only**. Run them on the
reference M5 Pro Mac under the shared GPU lock.
The synthetic GPU check
uses no weights. The model tests read the retained stores at
`build/g5a-model-store` and `build/g6a-model-store`. Full acceptance also
requires the approved G3a handoff for both models under `artifacts/g3a/`,
including its manifest and original BF16 and FP32 tensors.
Prepare the separate `build/g8b-model-store` using the 8-bit conversion
commands above for paired model and serving checks. Prepare
`build/g8c-model-store` using the 4-bit commands for the G8c checks.

```sh
export RESUT_GPU_TESTS=1
: "${RESUT_GPU_LOCK:?set to the shared GPU lock file}"
lockf -n -k "$RESUT_GPU_LOCK" cargo test --locked -p resut-flux --test gpu -- --include-ignored --nocapture
lockf -n -k "$RESUT_GPU_LOCK" cargo test --locked -p resut-model-mlx --lib affine_matches_r3_probe -- --include-ignored --nocapture
lockf -n -k "$RESUT_GPU_LOCK" cargo test --locked -p resut-flux -p resut-z-image --test model -- --include-ignored --nocapture --test-threads=1 --skip r3_q8_paired_acceptance --skip r3_q4_paired_acceptance
lockf -n -k "$RESUT_GPU_LOCK" cargo test --locked --release -p resut-flux -p resut-z-image --test model r3_q8_paired_acceptance -- --include-ignored --nocapture --test-threads=1
lockf -n -k "$RESUT_GPU_LOCK" cargo test --locked --release --no-fail-fast -p resut-flux -p resut-z-image --test model r3_q4_paired_acceptance -- --include-ignored --nocapture --test-threads=1
lockf -n -k "$RESUT_GPU_LOCK" cargo test --locked -p resut-z-image --lib -- --include-ignored --nocapture --test-threads=1
lockf -n -k "$RESUT_GPU_LOCK" env MLX_ENABLE_TF32=0 cargo test --locked -p resut-z-image --lib fp32_denoiser_witness -- --include-ignored --nocapture
lockf -n -k "$RESUT_GPU_LOCK" cargo test --locked --release -p resut --test daemon public_ -- --include-ignored --nocapture --test-threads=1
```

## License

MIT for original code — see [LICENSE](LICENSE). Model weights are not included and keep
their own licenses.
