# G9b physical qualification restart

The restart builds from clean Engine commit `f7b91394951833ab53bc205c968ebd772f2aadfb`
after G9d. The [first stop](G9b-physical.md) remains the original
qualification record. This report uses the [frozen budgets](G9b-budgets.md)
and only counts runs from this restart.

## Reference hardware and release builds

Apple M5 Pro, 64 GiB unified memory, arm64 macOS 27.3 (26C62), Xcode
27.3 (27C47), SDK 27.3, Apple Metal compiler 32023.928, Rust and Cargo
1.99.1, and pinned MLX 0.32.2. The SHA-256 digests of
`tools/native/inputs.lock` and `Cargo.lock` are
`dcd5865c2a0b3e7b87e402ed62f93cb6db222168ac3b86d87a4646a0a570aa06` and
`8da7f8525f7b0207912db654c3ad4e453f047f4be4985d9707e0ba63f11b4e08`, respectively.

| Build | Feature flags | CLI SHA-256 | Daemon SHA-256 |
| --- | --- | --- | --- |
| Standard | `telemetry` | `ee8f46a47426ab2ea6782dbb2ecbf6c447a025d6d00789274dc35db05a43a6bf` | `83f5fb1ba1a12c7b7ea8fd068351513e93a25398eab9ce8b1c3d69ca414054f9` |
| Minimal | No default features | `f7657ff1ca884807fa96d6b65bac2ddf8408428c2b3b800acc89302f1c63e567` | `5218c2958afbad69d9da2f5ed9b0b34acdc865c3e8bf03a693b4ca40d6ee0c75` |
| Research | `diagnostics` | `4b1bd0ae0ca29cd423225b18e6e9692268898350b1f42470ec7716ced30de064` | `6c0ef20ba0ae4b7cd9a6802deeccbc41a6f0e2244288b7a1a5d76a7d7e6374a0` |

```sh
./tools/native/preflight
./tools/native/setup
cargo fetch --locked --target aarch64-apple-darwin
lockf -k "$RESUT_GPU_LOCK" sh -ec '
  . ./tools/native/env.sh
  export CARGO_TARGET_DIR=build/target CMAKE_BUILD_PARALLEL_LEVEL=6
  cargo build --locked --release -p resut --bins --no-default-features --features telemetry
'
# Preserve each CLI with its sibling daemon. Repeat with no features for
# Minimal and with --features diagnostics for Research.
xcrun clang -O2 -Wall -Wextra -framework Foundation \
  build/g9b/restart/sample.m -o build/g9b/restart/sample
lockf -k "$RESUT_GPU_LOCK" ruby build/g9b/restart/qualify.rb
```

## Resource stress (AT-17)

The harness used Standard with telemetry on every job and trace capacity
128. It started an isolated daemon through `resut start --json`, issued
serial `resut generate --request REQUEST --json` and
`resut capabilities --json`, then stopped it through `resut stop --json`.
Each epoch scheduled 12 jobs at 512² in Klein, Klein, Z-Image, Z-Image
order, repeated three times. The requests kept the pinned pear fixtures'
seeds and four Klein or nine Z-Image steps. BF16 used
`build/g6a-model-store`, 8-bit used `build/g8b-model-store`, and 4-bit used
`build/g8c-model-store`. The latter two used the public optimized profile
and explicit `u8` or `u4` precision.

| Frozen admission row | Mapping after ADR 0023 | Frozen process cap |
| --- | --- | ---: |
| 48 GiB default workload | 48 GiB solo, 32 GiB combined. BF16 evicts at each switch. The packed modes can keep both models resident. | 40 GiB |
| 28 / 21 / 18 GiB eviction workloads | Explicit BF16 / 8-bit / 4-bit limits apply to both solo and combined estimates. Each model fits alone at 512² and switches evict the other model. | 28 GiB |

The harness sampled Darwin memory pressure and host-wide swap, Foundation
thermal state, `pmset -g therm`, and current daemon RSS and lifetime
physical footprint via `proc_pid_rusage`. It identified the daemon PID
through the private socket. Numeric CPU speed and scheduler limits were
unavailable. The 60-second recovery windows used the same host checks.
Trend values compare the final four jobs with the corresponding four
jobs of the second cycle, after both models had run.

All 72 jobs passed. Each MLX job peak fit its dispatch estimate and
configured budget. The maximum measured shares of their own dispatch
estimates were 98.05% for the two BF16 epochs, 94.14% and 97.33% for
8-bit, and 92.96% and 88.65% for 4-bit, in default / eviction order.
The packed default epochs loaded each model once and retained both
after the first switch. Both BF16 epochs and the packed eviction
epochs loaded each model three times and recorded the unload before
each switch. Read-only SQLite integrity checks returned `ok` for all
six epochs. Each contained 12 successful job records and exactly two
committed PNGs whose bytes matched the durable receipts.

All 1,809 host samples, including recovery, showed normal pressure
and nominal thermal state. Swap was flat or fell in each epoch.
Maximum matched end-of-job growth was 0 MiB for allocator active
and cache bytes and 67.95 MiB for sampled RSS. The frozen limits are
64, 512 and 512 MiB respectively.

| Precision and policy | Jobs | Active / longest job (s) | Samples / max gap (s) | Peak RSS / footprint (GiB) | Max matched growth MLX active / MLX cache / RSS (MiB) | Swap baseline / peak / final (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 default | 12 | 153.369 / 26.453 | 335 / 0.674 | 19.198 / 20.823 | 0.00 / 0.00 / 67.09 | 1198.25 / 1198.25 / 1198.25 |
| BF16 eviction | 12 | 154.223 / 26.579 | 336 / 0.674 | 19.200 / 20.823 | 0.00 / 0.00 / 67.58 | 1198.25 / 1198.25 / 1110.19 |
| 8-bit default | 12 | 96.170 / 25.420 | 248 / 0.679 | 12.788 / 19.454 | 0.00 / 0.00 / 0.39 | 1110.19 / 1110.19 / 1094.19 |
| 8-bit eviction | 12 | 148.240 / 25.038 | 326 / 0.680 | 13.844 / 15.465 | 0.00 / 0.00 / 67.95 | 1094.19 / 1094.19 / 974.19 |
| 4-bit default | 12 | 89.194 / 23.253 | 242 / 0.682 | 13.251 / 14.874 | 0.00 / 0.00 / 0.44 | 974.19 / 974.19 / 958.19 |
| 4-bit eviction | 12 | 139.579 / 23.477 | 322 / 0.682 | 10.982 / 12.599 | 0.00 / 0.00 / 66.84 | 958.19 / 958.19 / 958.19 |

| Precision | Klein PNG SHA-256 | Z-Image PNG SHA-256 |
| --- | --- | --- |
| BF16 | `ea30a005aeb5f92661b022af3609fb16c9bceb53cd80d43932051dd719d38be3` | `c7d299fe64acc9ccd864c67b10e89c03226020bf5cca24bf0ba97395f6098be8` |
| 8-bit | `036d762ae5e7d9046eac436e63357673216a0054990221b381f6a61c6a646dd0` | `c7efb51b9ab7791c18efdd02057e58337dca49894b4eabc0255f6cd2526b9f46` |
| 4-bit | `b710f0909517b21389172e08fbaad98ecb09a50603e1133cda20ce6106cb9dd6` | `eb3c48a2efa3083464602fad399f1e6360598262e51be7fe40bb428a4c605a17` |

Both policies and all 12 results per model and precision reproduced
their respective digests. The BF16 digests also match the earlier
512² serving results.

### Stress evidence

The JSONL ledgers and harness are retained in ignored
`build/g9b/restart/`. The stress harness SHA-256 is
`20a03d7ea0614607f9776f893db92d357f4b35439d917d074165ae07e997ac78`.
The native sampler SHA-256 is
`e6f80b8d3b22cc9e85f33a40c5b4a7def53d91afaa338560c3281b4423cc60c9`.

| Ledger | SHA-256 |
| --- | --- |
| `stress-bf16-default.jsonl` | `bd4a71902e271dc5778daa0cd508f3b5db75d702531652bb6009ff2482951617` |
| `stress-bf16-eviction.jsonl` | `dee783b03184d11454e978346b89014114dcfd5ad64ed055df32a69fd384704e` |
| `stress-u8-default.jsonl` | `30d1dbbb6e0228971bd5167d28693854ea937113d77c9f298f59458d8b648b1f` |
| `stress-u8-eviction.jsonl` | `97d93fbb5aaa73d0e3f34ba715995aea8703f005c4bd04e29f347adc05291219` |
| `stress-u4-default.jsonl` | `3ac374eaf35941a17bab69d12972d1f887565a1a57e39b39db4b2a07eed0a937` |
| `stress-u4-eviction.jsonl` | `4cda8e1affbffa530ba3d51183e4e9d55606cb0fcb852d1b7e5af3717f4e3bc3` |

## Physical fault trials (NFR-004)

### Intentional memory pressure

The Standard daemon admitted and completed a BF16 Z-Image pear job at
normal pressure. With that model still resident, one owned helper
touched 128 MiB of random data per step, waiting at least one second
between steps. It reached 8,192 MiB and exited within the 90-second cap.
The daemon then completed the same job with the same PNG digest. The
cold and warm calls took 26.281 and 6.854 seconds respectively.

All 292 samples, including the 60-second recovery window, showed
normal pressure and nominal thermal state. Swap stayed at 958.19 MiB.
The largest sample gap was 0.691 seconds. **Physical refusal was not
qualified.** The helper reached the allocation cap without producing a
physical warning. The frozen procedure defines that outcome as an
unqualified refusal. The other fault trials are independent of this
outcome.

Read-only SQLite integrity returned `ok`. Both durable jobs were
successful and shared one verified PNG. Offline
`resut model list --store-root build/g6a-model-store --rehash --json`
verified both models as available and reproduced the original two
BF16 store receipts.

```sh
xcrun clang -O2 -Wall -Wextra build/g9b/restart/pressure.c -o build/g9b/restart/pressure
lockf -k "$RESUT_GPU_LOCK" ruby build/g9b/restart/faults.rb pressure
```

The pressure ledger SHA-256 is
`7b319e7e347c80e4524adcdbf165c1edcf390797bb088f0b858f733c5c2a7f4e`.
The helper source SHA-256 is
`bb562e319b267e7854c5446f4a7638e916834ba2915c9d6b541e3ee82618e476`.
The full BF16 rehash produced receipt digests
`387fcb2760b25e79ad2e8d258f4fe890e3d603e711967734542688f24730070e`
and `a36d412dec657b3553a9be4f5e29848713ee167e68afd34d22ea3bf645da5545`.

### Disk full during generation

The run attached and formatted a disposable 64 MiB HFS+ RAM disk
image without root, mounted it under the private build area, and set
`RESUT_DATA_ROOT` to a directory on the image. Filler and output blocks
were allocated on the image. The test stopped and restarted its own
daemon after committing a 351,523-byte Klein control PNG. It then
detached a second generation request with a different seed, observed
the job running and filled the image to 196,608 bytes free.

`resut job wait JOB --json` returned exit 7 and terminal `failed` with
`resource_refused` and macOS error 28 (no space left on device). After
removing the filler, the database passed read-only SQLite integrity
and contained the successful control and the failed job. The control
PNG still matched its receipt and the objects directory contained
only that PNG. Retrying the second request succeeded and committed a
distinct 463,510-byte PNG. A second database and object check verified
both successful artifacts and the failed record. The image was detached.

### Disk full during export

The run retained a verified Klein export in the destination directory
on a fresh 64 MiB image. After filling the image to 65,536 bytes free,
exporting the Z-Image PNG returned exit 5, `execution_failed`,
`export_destination_io` and macOS error 28. The destination contained
only the prior export. After removing the filler, the Klein file
still matched its receipt and the Z-Image export succeeded at 516,854
bytes with the expected SHA-256. Read-only SQLite integrity returned
`ok` and both managed PNGs matched their job receipts.

### Disk full during model import

The trial used a fresh image with 196,608 bytes free. The local
`resut model import` command read the complete sealed BF16 Klein
originals from the retained store and attempted a cross-volume copy
into the disposable store. It returned exit 7 and `resource_refused`
while writing the first text-encoder shard (macOS error 28). The
import stage and committed revision were both absent from the disposable
store. After filler removal, a read-only model rehash reported both
models absent from the disposable destination.

Since the originals require more space than the image provides, the
retry used a separate private same-volume APFS store. The import
and an explicit read-only model rehash verified all 15,980,131,745
original bytes. The retry store was removed. The control job
database passed read-only SQLite integrity and its PNG matched the
original receipt.

The disk commands used the following harness entry points, each with a
fresh memory-backed image. Images were attached with
`hdiutil attach -nomount -nobrowse ram://131072`, formatted with
`newfs_hfs`, mounted beneath the checkout, and detached after the trial.

```sh
lockf -k "$RESUT_GPU_LOCK" ruby build/g9b/restart/faults.rb disk-generation
lockf -k "$RESUT_GPU_LOCK" ruby build/g9b/restart/faults.rb disk-export
lockf -k "$RESUT_GPU_LOCK" ruby build/g9b/restart/faults.rb disk-import
```

All three trials performed an offline full BF16 store rehash and
reproduced both pressure-trial receipt digests. The disposable images
were detached and their backing memory released.

### Daemon crash during a job

After committing and exporting a Klein control PNG, the harness admitted
a Z-Image job and observed it running with the model in state `loading`.
It sent SIGKILL to the recorded peer PID of its private daemon and
started a new daemon against the same data root. `resut job status`
reported `interrupted` for the orphan. `resut job wait` returned exit 6
and the durable `interrupted` outcome and error. The database passed
read-only SQLite integrity. The control object and its prior exported
copy matched the original receipt. A fresh Z-Image job then succeeded,
and a second integrity check verified two successful jobs, the
interrupted record and both managed PNGs.

```sh
lockf -k "$RESUT_GPU_LOCK" ruby build/g9b/restart/faults.rb crash
```

### Missing and corrupted model files

Each trial used an independent APFS clone of the retained BF16 store.
The missing case moved the clone's Klein `tokenizer/added_tokens.json`
aside. The corrupt case replaced that file in a fresh clone with a
same-size copy containing one flipped bit. Both daemons started and
completed a healthy Z-Image control job. Klein generation then returned
exit 5 and terminal `integrity_failed`. The missing case identified
the absent required file. The corrupt case reported a SHA-256 mismatch.
The live Klein model state was `error` in each case, and offline
`resut model inspect --rehash` rejected the damaged clone with the
same error code. The missing file stayed absent and the corrupt file
kept its injected digest until the harness explicitly restored it.

Both SQLite databases passed integrity checks after the failures.
Each Z-Image control PNG and its exported copy matched the durable
job receipt. After restoration and daemon restart, Klein generated
successfully with the pinned PNG digest. The harness removed both
clones.

```sh
lockf -k "$RESUT_GPU_LOCK" ruby build/g9b/restart/faults.rb missing
lockf -k "$RESUT_GPU_LOCK" ruby build/g9b/restart/faults.rb corrupt
```

The post-fault full rehash verified the pinned originals and conversions
in both retained BF16 models after every trial. The Klein receipt digest
stayed the same. The Z-Image receipt digest was unchanged through crash
recovery and changed after each model clone was removed. The retained
Z-Image manifest and seven converted files showed updated inode change
timestamps (`ctime`) and their prior modification timestamps (`mtime`).
The verification fingerprint includes `ctime`. The assets and manifests
passed full byte verification, and the fault injection wrote only to the
clones. The receipt digests after the missing and corrupt trials were
`b28f99c79a72976f01e549d840b5b473ac7d2216af19a3addce7f850f114c530` and
`ce50129661a660ad8982e6b8f38667fd87a289b9346687b318beb47533f7b316`,
respectively.

### Fault evidence

All fault trials stayed at normal pressure and nominal thermal state.
Swap was flat within each trial, including recovery. These active times
exclude the read-only store rehash and the 60-second recovery window.

| Trial | Active (s) | Samples including recovery | Ledger SHA-256 |
| --- | ---: | ---: | --- |
| Intentional pressure | 123.577 | 292 | `7b319e7e347c80e4524adcdbf165c1edcf390797bb088f0b858f733c5c2a7f4e` |
| Disk full during generation | 31.900 | 149 | `0ff6d3a927a560200c99513a54ea4b530a30fbafac929b1b2c4cb8adf81c14cf` |
| Disk full during export | 40.686 | 164 | `94f854a8a4542263b90c26a5970bb1d0180a7d686fbe7373ba2d7523c16ee43a` |
| Disk full during import | 25.442 | 139 | `093fc4c7671e9aae4973a953e05913d12d433ee6486954651f78a3045f76bc2e` |
| Daemon crash | 40.612 | 164 | `38efd83c8337c9007b20e446487414ad8993cc30fcc47e96176499409ef4f023` |
| Missing file | 43.336 | 168 | `e14054be8b8ef8cc7b40f4bfe8e87ec9d510353e8a2e107c11bacc368155ee89` |
| Corrupt file | 46.139 | 173 | `dd0d5405289486c78ee25d96666011f33e8cb5ca44c013dbddb753a197fb6334` |

## Instrumentation (NFR-009)

```sh
lockf -k "$RESUT_GPU_LOCK" ruby build/g9b/restart/instrument.rb
```

All build pairs came from the same clean commit. Each comparison used
fresh daemons in Minimal, target, target, Minimal order, with one cold
and five warm BF16 512² jobs per daemon. The first request defines cold
startup with the host's ordinary page cache. Each model ran separate
Standard and Research comparisons. All jobs were sampled at capacity
128 where compiled collectors were available, and Research enabled
diagnostics. The harness measured blocking CLI wall time and daemon
lifetime physical footprint. It pooled the ten warm times for each
build and took the maximum footprint across that build's two epochs.
Host sampling continued between blocks and for 60 seconds after each
comparison.

A separate saturation cohort for each model ran three consecutive jobs
per variant at capacity 1. The checks count retained trace events
separately from fixed allocator, admission, host and collector
counters.

The first Klein saturation cohort stopped on a harness assertion. The
raw Standard result contained one retained queue trace event, 12
intentional drops, zero collector failures and a fixed
`mlx_model_load_peak_bytes` measurement. The harness had classified
the fixed cold-load counter as a second trace event. The daemon was
stopped by its recorded PID, and the committed job and PNG passed
read-only integrity checks. The fixed-counter classification was
corrected in the test harness and the saturation cohort was restarted
with fresh daemons. The completed Klein capacity-128 comparisons
were retained.

```sh
lockf -k "$RESUT_GPU_LOCK" ruby build/g9b/restart/instrument.rb resume-klein-loss
```

### Completed overhead comparisons

| Model | Variant | Minimal / variant warm median (s) | Warm delta | Minimal / variant peak footprint (bytes) | Footprint delta |
| --- | --- | ---: | ---: | ---: | ---: |
| Klein | Standard | 2.9544 / 2.9536 | -0.03% | 9819216568 / 9817447048 | -0.02% |
| Klein | Research | 2.9745 / 2.9920 | +0.59% | 9818626696 / 9802504840 | -0.16% |
| Z-Image | Standard | 6.9460 / 7.0535 | +1.55% | 22212246600 / 22208216112 | -0.02% |

Both Standard comparisons met the +3% warm-time and +2% footprint
ceilings. Research overhead is diagnostic under the frozen budgets.

### Loss checks and Research stop

At capacity 128, both completed Standard comparisons and the Klein
Research comparison reported zero drops and zero collector failures.
Minimal emitted no measurement payload at either capacity. The corrected capacity-1 Klein
cohort completed all nine jobs with the expected PNG. Standard reported
12, 11 and 11 drops. Research reported 116, 115 and 115 drops. Each
instrumented result retained one trace event and reported zero
collector failures.

The restart stopped at the first diagnostics-enabled Research job for
Z-Image. This fresh-daemon BF16 512², nine-step job completed in 25.914
seconds with the expected PNG. The result retained 128 trace events
and reported **264 dropped events and zero collector failures**.
The frozen capacity-128 budget permits zero drops. The harness
stopped the isolated daemon after the job result. Read-only SQLite
integrity returned `ok` and the sole succeeded job and stored PNG
matched the receipt. A separate 60-second post-stop observation
recorded 95 samples at normal pressure, nominal thermal state and
flat swap at 942.19 MiB.

| Instrumentation evidence | SHA-256 |
| --- | --- |
| Completed comparison ledger | `9e54c70e6ea9fe14e62f761f27e1387f30f61c9b6370104e25b6cbb4d09e57fc` |
| Excluded Klein saturation ledger | `ca5f199d37141fcfa778f23e44acc9b24789927696e448016278f931d263c1e3` |
| Corrected Klein capacity-1 Minimal ledger | `1d6638f2d63d9b10b6086d9ac0c7f82d7eda5bb2ed1698644931afa6ad33deeb` |
| Corrected Klein capacity-1 Standard ledger | `e64968464aac874fc9307eb28189916241c9ba86a90f5f37f01c1ee399f71956` |
| Corrected Klein capacity-1 Research ledger | `0572fe8e22077da2fb58b14c05f3e92e5e37c380bb7678ec8109778392e5aee9` |
| Z-Image Research stop ledger | `c8b8fcff89e38f1c4d62b259d1241f0ef590ce9bd26b7c17a0cea7c37c023167` |
| Stop database and artifact verification | `e999a1017559d88e2ccef3bae8b4151faf633f0830a55fc47fdf23ee9bf0ee66` |
| Post-stop host samples | `706dcfcde10f032753fc1db591640450255da41e20156dab4e27b707bcddf3cc` |
| Fault harness | `cd0144ba5fd9b2274fbf91c94e328c219ecfc2968d77cdee08a06d6fff7718a1` |
| Corrected instrumentation harness | `b40244c5f09b4092e365ff6c33861836e1600c4a4f2c51492a6e25532916650d` |
| Corrected instrumentation epoch harness | `5ef3b1865dd4fec76dba11f873d6e57b2127e5afecb0bae1e8b8336c720635a3` |

## Disposition

This restart left G9b at `needs-user`. The Research capacity-128 loss exceeded its
budget. The Z-Image Research overhead comparison and Z-Image
capacity-1 checks remain incomplete. Physical refusal remains
unqualified because the intentional pressure ramp stayed normal.
Native preflight, three release builds and `cargo fmt --check` passed.
The stop preceded both Clippy configurations, the workspace suite and
the reference-Mac GPU opt-in review suite.

All recorded daemon and pressure-helper PIDs had exited. The three
disposable RAM disk images were detached and both model clones were
removed. The duplicated Research executable pair was deduplicated
with APFS clones after measurement and its hashes were rechecked.
System-volume free space after cleanup exceeded the reading taken
before the first disk trial.

The post-G9e session carried forward the stress and fault outcomes and
repeated the instrumentation comparisons on a single source revision.
[G9b completion record](G9b-completion.md).
