# G9b physical qualification after G9e

This session used a clean `6aae3654fc6b611dd5e63d2aa1668e3af3cf96c7`
from `main`. The frozen budgets apply unchanged. [Budgets](G9b-budgets.md).

Both models met the frozen NFR-009 overhead and loss budgets. The measured
workload comprised 114 jobs in 22 fresh daemon epochs.

## Retained evidence

`git log --oneline f7b9139..6aae365 -- crates` identified `0eb8002` as the
only commit changing crate files. The full diff changes model-side trace
collection and its tests, adds a diagnostics-only daemon framing test and
updates the CLI's observability test. Model admission, inference and
publication, process recovery, disk handling, and store validation use
identical code on both revisions. The 72 AT-17 jobs and physical fault
outcomes from `f7b9139` therefore carry forward. All instrumentation runs
from the restart are excluded from the new comparison because the collectors
changed. This includes the abandoned Klein saturation attempt, whose harness
misclassified a fixed load counter, and the partial Z-Image Research
comparison that hit the capacity-128 budget. G9e's shorter trace runs
supplied folding evidence independently of the overhead comparisons.
[Restart instrumentation](G9b-restart.md#instrumentation-nfr-009).
[G9e trace check](G9e-research-trace.md).

Deliberate physical pressure refusal remains unqualified. The restart's
helper reached the frozen 8 GiB cap at normal pressure, and this session
made no additional ramp. The original physical run observed a terminal
`resource_refused` at macOS pressure level 2 before ADR 0023. The G9d pure-tier
tests exercised injected elevated pressure, bounded polling and protection of
needed resident handles. [Original run](G9b-physical.md) ·
[ADR 0023](../adr/0023-pressure-aware-residency.md) ·
[G9d pure-tier tests](G9d-residency.md#verification).

## Build and method

The reference Mac was an Apple M5 Pro with 64 GiB unified memory
and macOS 27.3 (26C62). Native preflight passed with Xcode 27.3 (27C47),
SDK 27.3 and Apple Metal compiler 32023.928. The builds used Rust 1.99.1
(58cf8f9c3), Cargo 1.99.1 (5f94df478) and pinned MLX 0.32.2. The native
input lock and Cargo lockfile hashes match the restart.
[Restart build hashes](G9b-restart.md#reference-hardware-and-release-builds).

```sh
lockf -k "$RESUT_GPU_LOCK" tools/native/preflight
lockf -k "$RESUT_GPU_LOCK" sh -ec '
  . tools/native/env.sh
  unset RESUT_CPU_ONLY RESUT_GPU_TESTS
  export CARGO_TARGET_DIR=build/target CMAKE_BUILD_PARALLEL_LEVEL=6
  for variant in minimal standard research; do
    mkdir "build/g9b/completion/$variant"
    case "$variant" in
      minimal) set -- ;;
      standard) set -- --features telemetry ;;
      research) set -- --features diagnostics ;;
    esac
    cargo build --locked --release -p resut --bins --no-default-features "$@"
    cp -c build/target/release/resut build/target/release/resutd "build/g9b/completion/$variant/"
  done
'
export G9B_EXPECTED_COMMIT="$(git rev-parse 6aae365)"
lockf -k "$RESUT_GPU_LOCK" ruby build/g9b/completion/instrument.rb
```

The build list below binds each variant to its own CLI and sibling daemon.
The builds share a source revision, dependency locks and release profile.
Each returned result is checked against the clean commit and its variant.

| Build | CLI SHA-256 | Daemon SHA-256 |
| --- | --- | --- |
| Minimal | `4dbb57f4fc893b62af21ffab6342d2d0c0daef49fab87bcbb01689296401d69a` | `0c4e0d292cdb8da72fcca1f8878e8cb34372aa4bf86fe469e7f2d79af2c38655` |
| Standard | `336dfbf0dc486eb50e137d783d1962001c01741af02dc181c198930c3e1c63af` | `ab6cf77be24669b761e9bc29cfd8e23d7314028c038e4b975104d53b6ab5b48f` |
| Research | `3943bf3c2af419df8c8c60f8fc2c2ca4ed53946eb3156b6be4174abdf3866dde` | `7b57654b30babfc89e05c2bf8cf46842d0f9fda760ccd290c2952a8ab83128e9` |

The harness uses the pinned BF16 pear fixtures at 512² from
`tests/fixtures/g5c/pear.json` and `tests/fixtures/g6c/pear-z-image.json`.
Klein uses four steps and Z-Image nine. The existing `build/g6a-model-store`
is read-only. Each epoch uses a new daemon with private 0700 runtime and
data roots. Cold refers to the first job in that daemon with the host's
ordinary page cache. Every job is sampled. Diagnostics are enabled in Research.
The same native sampler reads actual pressure, host swap, thermal state,
`pmset -g therm`, daemon RSS and lifetime physical footprint. Each cohort
includes a 60-second recovery window.

The copied restart harness checks folded Research operation ranges and all
completed-step durations at capacity 128, and uses the same fixed-counter
exclusions when counting retained entries at either capacity. It runs both
models' ABBA comparisons before the capacity-1 cohorts. Each daemon is
spawned directly and reaped by its recorded PID. It measures CLI wall time
through child exit with 10 ms polling. Per-job PNGs are checked against the
pinned digests and durable receipts. The harness checks SQLite integrity
and stored artifact bytes read-only at the end of each completed epoch.

## Instrumentation results

A is Minimal and B is the comparison variant. Each comparison pools five warm
CLI times from each of its two A and two B epochs. The footprint is the maximum
daemon lifetime physical footprint across the two epochs of each variant.
Both ratios use the unrounded readings.

| Model | B variant | Warm median A / B (s) | Warm delta | Peak footprint A / B (bytes) | Footprint delta | Outcome |
| --- | --- | --- | --- | --- | --- | --- |
| klein | standard | 2.979 / 2.939 | -1.343% | 9834715856 / 9819282056 | -0.157% | Pass |
| klein | research | 2.934 / 2.953 | +0.637% | 9817840240 / 9805208248 | -0.129% | Diagnostic |
| z-image | standard | 6.921 / 6.982 | +0.889% | 22208986160 / 22216670280 | +0.035% | Pass |
| z-image | research | 6.932 / 7.081 | +2.148% | 22211902512 / 22199991392 | -0.054% | Diagnostic |

Every job reproduced its model's pinned PNG digest. All 22 databases passed
read-only integrity checks, and stored PNG bytes matched their receipts.
Every instrumentation run is included below, with no excluded or repeated
epoch. The longest epoch was 62.693 seconds and the longest job was
26.449 seconds, within the five-minute and 90-second limits.

| Model | PNG SHA-256 across all its jobs |
| --- | --- |
| Klein | `ea30a005aeb5f92661b022af3609fb16c9bceb53cd80d43932051dd719d38be3` |
| Z-Image | `c7d299fe64acc9ccd864c67b10e89c03226020bf5cca24bf0ba97395f6098be8` |

### Epochs in execution order

In each capacity-128 epoch the first CLI time is cold and the remaining five
are warm. At capacity 1 all three jobs are listed in order. Trace triples
are retained entries / dropped observations / collector failures. A dash
means Minimal omitted the measurement payload. Footprint is the maximum
sampled lifetime value in bytes.

| Epoch | Capacity | CLI seconds in job order | Trace triples in job order | Peak daemon footprint (bytes) | Active seconds | Outcome |
| --- | --- | --- | --- | --- | --- | --- |
| klein-minimal-standard-1 | 128 | 14.538, 3.018, 2.997, 3.024, 3.014, 3.018 | —, —, —, —, —, — | 9834715856 | 30.691 | pass |
| klein-standard-standard-2 | 128 | 13.727, 2.926, 2.963, 2.997, 2.971, 2.954 | 13/0/0, 12/0/0, 12/0/0, 12/0/0, 12/0/0, 12/0/0 | 9819282056 | 29.537 | pass |
| klein-standard-standard-3 | 128 | 13.880, 2.891, 2.897, 2.881, 2.927, 2.952 | 13/0/0, 12/0/0, 12/0/0, 12/0/0, 12/0/0, 12/0/0 | 9812023944 | 28.893 | pass |
| klein-minimal-standard-4 | 128 | 14.092, 2.917, 2.881, 2.914, 2.923, 2.961 | —, —, —, —, —, — | 9810926192 | 29.065 | pass |
| klein-minimal-research-1 | 128 | 13.561, 2.894, 2.931, 2.919, 2.927, 2.937 | —, —, —, —, —, — | 9813269152 | 28.593 | pass |
| klein-research-research-2 | 128 | 14.102, 2.889, 2.959, 2.911, 2.947, 2.944 | 63/0/0, 62/0/0, 62/0/0, 62/0/0, 62/0/0, 62/0/0 | 9799506592 | 29.801 | pass |
| klein-research-research-3 | 128 | 14.161, 2.902, 2.967, 2.961, 3.003, 3.000 | 63/0/0, 62/0/0, 62/0/0, 62/0/0, 62/0/0, 62/0/0 | 9805208248 | 29.462 | pass |
| klein-minimal-research-4 | 128 | 14.046, 2.929, 2.976, 3.044, 3.004, 3.039 | —, —, —, —, —, — | 9817840240 | 29.442 | pass |
| z-image-minimal-standard-1 | 128 | 26.112, 6.878, 6.918, 7.145, 7.174, 7.195 | —, —, —, —, —, — | 22208986160 | 61.917 | pass |
| z-image-standard-standard-2 | 128 | 26.449, 6.892, 7.048, 7.154, 7.182, 7.143 | 18/0/0, 17/0/0, 17/0/0, 17/0/0, 17/0/0, 17/0/0 | 22208511000 | 62.339 | pass |
| z-image-standard-standard-3 | 128 | 26.318, 6.925, 6.900, 6.948, 6.973, 6.991 | 18/0/0, 17/0/0, 17/0/0, 17/0/0, 17/0/0, 17/0/0 | 22216670280 | 61.551 | pass |
| z-image-minimal-standard-4 | 128 | 26.280, 6.837, 6.868, 6.901, 6.924, 6.935 | —, —, —, —, —, — | 22206807088 | 61.177 | pass |
| z-image-minimal-research-1 | 128 | 25.447, 6.857, 6.846, 6.890, 6.948, 7.069 | —, —, —, —, —, — | 22206626888 | 60.506 | pass |
| z-image-research-research-2 | 128 | 26.317, 6.963, 7.141, 7.271, 7.296, 7.232 | 96/0/0, 95/0/0, 95/0/0, 95/0/0, 95/0/0, 95/0/0 | 22199991392 | 62.693 | pass |
| z-image-research-research-3 | 128 | 26.347, 6.911, 6.998, 7.051, 7.077, 7.084 | 96/0/0, 95/0/0, 95/0/0, 95/0/0, 95/0/0, 95/0/0 | 22185950256 | 61.881 | pass |
| z-image-minimal-research-4 | 128 | 26.326, 6.930, 6.927, 6.933, 7.008, 7.027 | —, —, —, —, —, — | 22211902512 | 61.676 | pass |
| klein-minimal-saturated | 1 | 14.249, 2.927, 2.934 | —, —, — | 9814694488 | 20.433 | pass |
| klein-standard-saturated | 1 | 13.691, 2.895, 2.953 | 1/12/0, 1/11/0, 1/11/0 | 9808517768 | 19.850 | pass |
| klein-research-saturated | 1 | 13.916, 2.934, 2.971 | 1/116/0, 1/115/0, 1/115/0 | 9795066480 | 20.115 | pass |
| z-image-minimal-saturated | 1 | 25.630, 6.868, 6.847 | —, —, — | 22214655048 | 39.659 | pass |
| z-image-standard-saturated | 1 | 26.318, 6.941, 7.117 | 1/17/0, 1/16/0, 1/16/0 | 22207593448 | 40.770 | pass |
| z-image-research-saturated | 1 | 26.346, 7.103, 7.309 | 1/391/0, 1/390/0, 1/390/0 | 22198893616 | 41.141 | pass |

### Host samples

Swap values are deltas from each cohort's baseline in MiB. The maximum
upward step is between consecutive samples. Pressure level 1 is normal.
Thermal state 0 is nominal. Each cohort included 60 seconds of recovery.
All 2,095 samples showed normal pressure and nominal thermal state.
`pmset -g therm` exposed neither numeric CPU speed nor scheduler limits.

| Cohort | Samples | Max gap (s) | Pressure levels | Thermal states | Baseline swap (MiB) | Peak swap delta (MiB) | Max upward swap step (MiB) | Final swap delta (MiB) | Peak daemon RSS (GiB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| klein-standard | 300 | 0.651 | 1 | 0 | 910.19 | 0.00 | 0.00 | 0.00 | 7.487 |
| klein-research | 299 | 0.652 | 1 | 0 | 910.19 | 0.00 | 0.00 | 0.00 | 7.487 |
| z-image-standard | 500 | 0.652 | 1 | 0 | 910.19 | 0.00 | 0.00 | 0.00 | 19.034 |
| z-image-research | 496 | 0.652 | 1 | 0 | 910.19 | 0.00 | 0.00 | 0.00 | 19.033 |
| klein-saturated | 203 | 0.651 | 1 | 0 | 910.19 | 0.00 | 0.00 | 0.00 | 7.487 |
| z-image-saturated | 297 | 0.652 | 1 | 0 | 910.19 | 0.00 | 0.00 | 0.00 | 19.033 |

### Raw evidence

The JSONL ledgers, executable pairs and harnesses are in ignored
`build/g9b/completion/`. SHA-256 binds each completed or partial epoch
ledger to the inventory.

| Epoch ledger | SHA-256 |
| --- | --- |
| `instrument-klein-minimal-research-1.jsonl` | `c29b834403a6b0b821bd0ac8a48acc6fb9c31ff3fbe16a2389275f23d268f343` |
| `instrument-klein-minimal-research-4.jsonl` | `8b0a1632d89f9e7eae51b6a51fe186d606294fab0cf344fa043539fad8ded35a` |
| `instrument-klein-minimal-saturated.jsonl` | `31c6f0667eb1d3beeaa231843ae90a7ef0ef92756c3287cdb058cf62d2db63b9` |
| `instrument-klein-minimal-standard-1.jsonl` | `38934c5acea153a468501b8951364169133da802be47e5db9355af4ab8b916cb` |
| `instrument-klein-minimal-standard-4.jsonl` | `6c83c0b542fca15d42d18a1f53ba79936315ea41211ae1635e563b04ee0f42d6` |
| `instrument-klein-research-research-2.jsonl` | `fdaea00e8c2711c9ca91255bec503f966d3d3855bb4f5636b34df876d0b389bd` |
| `instrument-klein-research-research-3.jsonl` | `7a40df724c9678d653a623ea9fd46790e6417be8108c063a25e67702f3392356` |
| `instrument-klein-research-saturated.jsonl` | `af305d4cfdbb1059bcb049f290b92b311cc2b0a886c6371f564af48e2fed6db6` |
| `instrument-klein-standard-saturated.jsonl` | `ac1d986138204bd146a3179ff703af0a1cd9b79f765245269de0cad256934d89` |
| `instrument-klein-standard-standard-2.jsonl` | `c82263cf5a4e46453b219e6aa55c9ce2d46e72bfb4ec19d21890fd95b518df6e` |
| `instrument-klein-standard-standard-3.jsonl` | `18d3bd080a7dddffc06d52837a8e93180b6907371718c4a63a4295dd6865d7c7` |
| `instrument-z-image-minimal-research-1.jsonl` | `1a2fa854719c4a9e713e7b4cb032b4261c29e8ccfe5e0bad758d02256952436a` |
| `instrument-z-image-minimal-research-4.jsonl` | `eb19493c465f6380a7ecdba4c2b003b56650b76d875a81155f4d5ae3af6fc7dd` |
| `instrument-z-image-minimal-saturated.jsonl` | `71cda42e476539e14f7f0f0574baa27042a58414ef426ae0a7995aaa63a229b3` |
| `instrument-z-image-minimal-standard-1.jsonl` | `0e3e0cb0b905d01b9329aeb2baa84102d0ccabf1bac824206150a024cc76db57` |
| `instrument-z-image-minimal-standard-4.jsonl` | `45b025810a063bd6901bf176cdb94818f22612180cc5f7ba08356aafa0960224` |
| `instrument-z-image-research-research-2.jsonl` | `74117ef54ee05b9651e5a05dc381ebbcc33d3636c12879f47367cd276fb064b4` |
| `instrument-z-image-research-research-3.jsonl` | `869fbc1ccfd7220859381dfd2cb7f1d844d27850a8676eae4e2f5e7943c91cda` |
| `instrument-z-image-research-saturated.jsonl` | `a8ada756e0ba04a877457bc582ac4dee073af2445be0b15d4be975b0b07c2045` |
| `instrument-z-image-standard-saturated.jsonl` | `b96b8d2dde7c2eb9361921b881bf80f449bf57aea0f71d642434a8a6e036871d` |
| `instrument-z-image-standard-standard-2.jsonl` | `f4d10ca8e11e9046a5cf22eaeb6fe01df7cce4c2aa8758865b64c6530e302d8b` |
| `instrument-z-image-standard-standard-3.jsonl` | `698db112272ec75794d272c442fc7592d8134bddc778368076fa8d14a15ef055` |

| Harness and supplementary evidence | SHA-256 |
| --- | --- |
| `qualify.rb` | `1960cfc8ab43ebe822940b4b2669eed1fd732691fa459146165b178db893c59e` |
| `instrument.rb` | `e2d4636b334de6c20080c822db93a69dc433c390f0d70e208f572920a9383c9d` |
| `instrument_epoch.rb` | `7d46b958fd74b88e0a34459868b54ef87011299805c310dcb772a8b6c550c358` |
| `integrity.rb` | `e56926123c8d5d566d168597bd2ac5c0b4621dcfaff68f97a099b39376c753a5` |
| `sample` | `38750184f34348ae2fe693640a151bb62a40888d8f92d4682926b6a2a4878d34` |
| `sample.m` | `e6f80b8d3b22cc9e85f33a40c5b4a7def53d91afaa338560c3281b4423cc60c9` |
| `instrument.log` | `50fde2f01911414bb38af1a21c3ab77e39316836608caa4469b033d175fb2c29` |
| `instrument-comparisons.jsonl` | `98ff7325c6d71d2f23955a7eb46eacb668b4bc472d1ea48cb289cc1e7a444666` |
| `instrument-integrity.jsonl` | `d4c59fda2aa3f24d543d703a8692c2c2015d24e7e10782187d77d4c42abf1963` |

## Frozen budget coverage

| Budget row | Evidence | Result |
| --- | --- | --- |
| Standard stress admission | [Restart, six stress epochs](G9b-restart.md#resource-stress-at-17) | Default 48 GiB and explicit eviction limits of 28/21/18 GiB used. Under ADR 0023 the default also applies a 32 GiB combined ceiling. Both models stayed resident in each packed-precision default run. Default BF16 switched by eviction, so the 512² stress evidence does not establish simultaneous BF16 residence. |
| Stress memory high-water | [Restart, six stress epochs](G9b-restart.md#resource-stress-at-17) | Every MLX peak fit its dispatch estimate and configured budget. Maximum sampled RSS / lifetime footprint was 19.198 / 20.823 GiB at default and 19.200 / 20.823 GiB at explicit eviction, against 40 / 28 GiB caps respectively. |
| Stress memory trend | [Restart, matched steady-state jobs](G9b-restart.md#resource-stress-at-17) | Maximum active / cache / RSS growth was 0 / 0 / 67.95 MiB, within 64 / 512 / 512 MiB. |
| Host memory and swap | [Restart stress](G9b-restart.md#resource-stress-at-17), [restart faults](G9b-restart.md#fault-evidence), and [completion host samples](#host-samples) | Normal pressure throughout, with recovery observed. Completion's longest sample interval was 0.652 s and swap stayed flat. No cohort crossed a swap growth limit. |
| Thermal and throttling | Same host sample records | Nominal at each start and throughout the recorded restart and completion trials. Numeric CPU speed and scheduler limits were unavailable. |
| AT-17 runs | [Restart, six stress epochs](G9b-restart.md#resource-stress-at-17) | All 72 jobs, with pinned seeds, model identity and repeatable PNGs. Longest epoch 154.223 s and longest job 26.579 s, within 720 s and 90 s. BF16 default residency scope is given above. |
| Fault repetitions and limits | [Restart, disk-full, crash and store trials](G9b-restart.md#physical-fault-trials-nfr-004) | Three separate 64 MiB disk-full trials, crash recovery, missing-file and corrupted-file refusals, one outcome and recovery each. All six active trials took 25.442–46.139 s. Stored receipts, SQLite and prior output bytes were verified. |
| Intentional pressure | [Restart ramp](G9b-restart.md#intentional-memory-pressure), [original physical refusal](G9b-physical.md#observed-results), [G9d pure-tier tests](G9d-residency.md#verification) | Deliberate physical refusal unqualified within the 8 GiB cap. Existing evidence and its scope are described above. |
| NFR-009 overhead | [Completion ABBA comparisons](#instrumentation-results) | Klein Standard −1.343% warm time / −0.157% footprint. Z-Image Standard +0.889% / +0.035%. Both meet +3% and +2%. Research overhead was diagnostic. All epoch and job times met their caps. |
| NFR-009 loss | [Completion capacity-128 and capacity-1 epochs](#epochs-in-execution-order) | Minimal omitted measurements throughout. Standard and Research had zero drops and failures at capacity 128. At capacity 1, each took three consecutive jobs per model, retained one entry per job, reported intentional drops and zero collector failures. All variants reproduced the pinned PNGs. |

## Review checks

All checks ran locally on the measured source revision. Hosted CI did not
start jobs because of the account limit, so hosted verification is pending.

The release daemon run selected five Standard opt-ins, including the two
explicit-budget 2048² fits, both packed modes and observability. The separate
Minimal and Research observability runs used the same suite's one opt-in each.
The Standard run excluded `public_flux_daemon_acceptance` and
`public_two_model_daemon_acceptance` because both intentionally crash a daemon
mid-job. The earlier G9d release suite and G9b restart supply the historical
results for those paths. [G9d release suite](G9d-residency.md#verification) ·
[G9b crash trial](G9b-restart.md#daemon-crash-during-a-job).

```sh
lockf -k "$RESUT_GPU_LOCK" sh -ec '
  umask 077
  . tools/native/env.sh
  unset RESUT_CPU_ONLY
  export CARGO_TARGET_DIR=build/target CMAKE_BUILD_PARALLEL_LEVEL=6
  export RESUT_GPU_TESTS=1
  cargo test --locked --release -p resut --test daemon public_ -- \
    --include-ignored --nocapture --test-threads=1 \
    --skip public_flux_daemon_acceptance --skip public_two_model_daemon_acceptance
  cargo test --locked --release -p resut --no-default-features --test daemon \
    public_observability_variants -- --include-ignored --nocapture --test-threads=1
  cargo test --locked --release -p resut --no-default-features --features diagnostics --test daemon \
    public_observability_variants -- --include-ignored --nocapture --test-threads=1

  unset RESUT_GPU_TESTS
  cargo fmt --check
  cargo clippy --locked --workspace --all-targets -- -D warnings
  cargo clippy --locked --workspace --all-targets --no-default-features -- -D warnings
  cargo clippy --locked --workspace --all-targets --features resut/diagnostics -- -D warnings
  cargo test --locked --workspace
  cargo test --locked --workspace --features resut/diagnostics
'
```

| Tier | Scope | Result |
| --- | --- | --- |
| Reference Mac GPU/model | Standard release daemon tests | 5 passed, 2 intentional-crash tests excluded |
| Reference Mac GPU/model | Minimal and Research release observability | 1 passed in each build |
| Pure | Formatting and the three Clippy configurations | Passed |
| Pure | Default locked workspace suite | 67 passed, 21 opt-ins ignored |
| Pure | Diagnostics-enabled locked workspace suite | 71 passed, 21 opt-ins ignored |

The review log SHA-256 is
`6b6a74553b044694690f70a55322d845c773d3a3bd3b614b09b85c556c4b61c6`.
All 22 recorded instrumentation daemon PIDs were reaped. The daemon PID
inventory was unchanged before and after the review checks.
