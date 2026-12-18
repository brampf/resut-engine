# G9b physical qualification stop

On 2026-12-18, the Standard daemon refused the first switch from Klein
to Z-Image-Turbo in the BF16 dual-residence stress epoch. The CLI exited
7 and returned a terminal `failed` result with `resource_refused` and
the diagnostic `macOS unified-memory pressure level 2; free memory and
retry`. The [frozen budgets](G9b-budgets.md) require normal pressure
(level 1) outside intentional pressure trials. This result stopped G9b
at the third of the 12 planned jobs, before the second half of the first
epoch and before any deliberate fault injection.

## Build and commands

Apple M5 Pro, 64 GiB unified memory, arm64 macOS 27.3 (26C62), Xcode
27.3 (27C47), SDK 27.3, Apple Metal compiler 32023.928, Rust 1.99.1 and
pinned MLX 0.32.2. The release binaries reported clean source commit
`773eaa6`, the budget commit above `c2377f1`. Standard used
`telemetry`, Minimal used no default features, and Research used
`diagnostics`. Only Standard served measured jobs.

```sh
lockf -k "$RESUT_GPU_LOCK" ./tools/native/preflight
lockf -k "$RESUT_GPU_LOCK" ./tools/native/setup
cargo fetch --locked --target aarch64-apple-darwin
. ./tools/native/env.sh
export CARGO_TARGET_DIR="$PWD/build/target" CMAKE_BUILD_PARALLEL_LEVEL=6
lockf -k "$RESUT_GPU_LOCK" cargo build --locked --release -p resut --bins --no-default-features --features telemetry
# Repeated without --features for Minimal and with --features diagnostics for Research.
# The build retained each CLI and its sibling daemon as a separate pair.
lockf -k "$RESUT_GPU_LOCK" ruby build/g9b/qualify.rb stress
```

The checkout-local harness held the GPU lock across daemon start, serial
CLI submissions and cleanup. It used the existing BF16 store
`build/g6a-model-store` with private data and runtime roots and the
default 48 GiB admission limit. It resized
`tests/fixtures/g5c/pear.json` and `tests/fixtures/g6c/pear-z-image.json`
to 512×512 and preserved their seed and other parameters. Those requests
use four Klein steps and nine Z-Image steps. It enabled Standard telemetry
with sampling every job and trace capacity 128. It called
`resut start --json`, `resut capabilities --json` and blocking
`resut generate --request REQUEST --json`.

The sampler read host pressure and swap via Darwin sysctls, CPU limit
availability via `pmset -g therm`, and Foundation thermal state. It used
`LOCAL_PEERPID` on the isolated daemon socket and Darwin
`proc_pid_rusage` for current RSS and lifetime physical footprint. It
logged 60 periodic or job-boundary samples in the stopped epoch. The
first harness pass had a test-only assertion that read artifact dimensions
from the wrong JSON object. Its successful Klein job was excluded from
the measured cohort. The assertion was corrected before the fresh epoch.

| Serving build | CLI SHA-256 | Daemon SHA-256 |
| --- | --- | --- |
| Standard | `4b1225d81c10b9fe9550d99dae0a2fe1f3c8553468be9891b722ad602fbec07c` | `c421f09e68f1034e2796f93e56b1094c2c952ac406ff955ee5e4c30edc535b7e` |
| Minimal | `cef38694ede68b05780e7691085485dcce4a9b8296451e9d115b483fc4de5d57` | `78aa1d7094607d34b5e9d93dfb8af187f615724dc681d1f08ae265b0d01f726a` |
| Research | `1f0054aac1935e86d16adbb7047cf007f5073050f19e222363515593a2257668` | `15fade8b693ab6fb9204f97a7cef9635294dd97ee7036eac404b793c53107d72` |

## Observed results

| BF16 job | CLI wall time | Outcome | MLX peak / dispatch estimate (bytes) |
| --- | ---: | --- | ---: |
| Klein, cold | 15.219 s | Succeeded | 16,464,968,982 / 18,181,654,982 |
| Klein, resident | 2.963 s | Succeeded with the same PNG digest | 16,464,968,982 / 18,181,654,982 |
| First switch to Z-Image-Turbo | 21.920 s | `failed`, `resource_refused` at pressure level 2 | Unavailable in failed result |

The two successful jobs both reported 14,080,817,158 active and
281,804,944 cached MLX bytes at completion, below the per-job limits.
There were too few matched steady-state jobs to evaluate the leak trend.
The daemon's sampled RSS peaked at 8,029,847,552 bytes and its recorded
lifetime physical footprint peaked at 27,808,436,384 bytes, both below
the 40 GiB dual-residence caps. The independent pressure samples read 1.
The daemon's checkpoint observed level 2 between those observations and
refused the job. Host swap peaked at 53,346,304 bytes (50.88 MiB) from
zero, within the per-sample and epoch growth limits. Post-stop spot
checks showed pressure 1 and swap still 50.88 MiB. The harness exited
on the terminal failure, so it did not run the timed recovery loop.
Foundation thermal state remained nominal in the samples. Power
management reported no thermal or performance warning and supplied no
numeric CPU speed or scheduler limit.

The harness stopped its owned daemon by its captured socket-peer PID and
the exit check found it gone. After the stop, `sqlite3 -readonly` and
`PRAGMA integrity_check` returned `ok`. The database contained two
`succeeded` jobs and one terminal `failed` job with
`resource_refused`. The objects directory held exactly one committed
351,523-byte PNG shared by both successful jobs. Its SHA-256 was
`ea30a005aeb5f92661b022af3609fb16c9bceb53cd80d43932051dd719d38be3`,
matching both receipts. There was no object for the failed job and no
staged output. The preliminary epoch also passed the read-only SQLite
check and its sole committed PNG matched the same digest.

A read-only offline `resut model list --store-root build/g6a-model-store
--rehash --json` under the GPU lock verified pinned originals and
conversions for both models. It returned both as `available` and wrote
two verification receipts in the isolated verification data root. No
export had been attempted when the run stopped.

Remaining acceptance includes completing the BF16, 8-bit and 4-bit stress
epochs, intentional pressure admission and refusal, the three disk-full
cases, crash reconciliation, missing and corrupt model cases, and
instrumentation timing and buffer loss. The workspace and GPU opt-in test
suites are unrun for G9b. No product behavior or frozen budget changed.

Raw outputs and harness sources are retained under ignored `build/g9b/`.
The two daemon epochs used generated private directories under `build/`.

| Evidence | SHA-256 |
| --- | --- |
| `stress-bf16-dual.jsonl` | `72818c3341e460178eb6553bf617f52edab3db6e57487aa88f50afeffcf6f4a7` |
| `harness-geometry-preliminary.jsonl` | `d1445ae9f4255a6cc5afbafb0e5d812a2c0765cdb12eff3ca9863a467bf1908c` |
| `post-stop-rehash.json` | `6ad3ae8c33f8540ed0112dacebad77558a38e5539f885de9b5c9f05b98ce671f` |
| Klein verification receipt | `387fcb2760b25e79ad2e8d258f4fe890e3d603e711967734542688f24730070e` |
| Z-Image verification receipt | `a36d412dec657b3553a9be4f5e29848713ee167e68afd34d22ea3bf645da5545` |
| `qualify.rb` | `8d3cade5d2085906b6c0a4e9fd551a13dcda5a3af46279962374b1342b85e435` |
| `sample.m` | `e6f80b8d3b22cc9e85f33a40c5b4a7def53d91afaa338560c3281b4423cc60c9` |

## Restart after G9d

The [G9b restart record](G9b-restart.md) contains the separate
qualification runs on the post-G9d build under the original budgets. The
post-G9e measurements and local checks are in the
[G9b completion record](G9b-completion.md).
