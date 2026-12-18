# G9d pressure-aware model residency

G9d reran the default-budget stress workload from the
[G9b stop](G9b-physical.md) under the unchanged
[frozen budgets](G9b-budgets.md). The default now allows a 48 GiB solo
plan and a 32 GiB combined plan on the reference Mac. The BF16 epoch
exercised eviction before each switch. The packed epochs exercised
retention of both models where the combined plan fit.
[Policy](../adr/0023-pressure-aware-residency.md).

## Reference hardware and build

Apple M5 Pro, 64 GiB unified memory, arm64 macOS 27.3 (26C62), Xcode
27.3 (27C47), SDK 27.3, Apple Metal compiler 32023.928, Rust 1.99.1
and pinned MLX 0.32.2. The Standard daemon used `telemetry`.
The review candidate is `5f3c9d9eebecaeaeafe3a2067165d53a307dd62e`.

| Executable | SHA-256 |
| --- | --- |
| Standard CLI | `bce72576c7ef73de9e704de32a5dcc2017fedfa18e42ff4e8b5811fda8b8fda9` |
| Standard daemon | `8be5851c1c558556d013af1164c7af8dcd8c65f9678fcb4bc570db9279cf134c` |

## Commands

Run from the Engine checkout with the offline native inputs available.
Set `RESUT_GPU_LOCK` to the shared lock. The test data and runtime roots
were private and the verified stores supplied read-only model inputs.

```sh
umask 077
export CARGO_TARGET_DIR=build/target CMAKE_BUILD_PARALLEL_LEVEL=6
lockf -k "$RESUT_GPU_LOCK" ./tools/native/preflight
cargo fmt --check
lockf -k "$RESUT_GPU_LOCK" sh -ec '
  . ./tools/native/env.sh
  unset RESUT_GPU_TESTS
  cargo clippy --locked --workspace --all-targets -- -D warnings
'
lockf -k "$RESUT_GPU_LOCK" sh -ec '
  . ./tools/native/env.sh
  unset RESUT_GPU_TESTS
  cargo clippy --locked --workspace --all-targets --no-default-features -- -D warnings
'
lockf -k "$RESUT_GPU_LOCK" sh -ec '
  . ./tools/native/env.sh
  unset RESUT_GPU_TESTS
  cargo test --locked --workspace
'
lockf -k "$RESUT_GPU_LOCK" sh -ec '
  . ./tools/native/env.sh
  export RESUT_GPU_TESTS=1
  cargo test --locked --release -p resut --test daemon public_ -- --include-ignored --nocapture --test-threads=1
'
lockf -k "$RESUT_GPU_LOCK" sh -ec '
  . ./tools/native/env.sh
  export RESUT_GPU_TESTS=1
  cargo test --locked -p resut-flux -p resut-z-image --test model -- --include-ignored --nocapture --test-threads=1 --skip r3_q8_paired_acceptance --skip r3_q4_paired_acceptance
'
lockf -k "$RESUT_GPU_LOCK" sh -ec '
  . ./tools/native/env.sh
  cargo build --locked --release -p resut --bins --no-default-features --features telemetry
'
lockf -k "$RESUT_GPU_LOCK" ruby build/g9d/candidate/qualify.rb
```

The acceptance harness ran the Standard CLI and its sibling daemon from
the same release build. It used `resut start --json`, blocking
`resut generate --request REQUEST --json`, `resut capabilities --json`
and `resut stop --json`. It read the BF16, 8-bit and 4-bit stores at
`build/g6a-model-store`, `build/g8b-model-store` and `build/g8c-model-store`,
respectively.

## Verification

| Tier | Check | Result |
| --- | --- | --- |
| Pure | Formatting, default and no-default-features Clippy, workspace tests | Passed. 67 tests passed and 21 opt-ins were ignored. The residency tests cover the combined ceiling, queue protection, and re-check decisions for recovery and persistent pressure. |
| Reference Mac, GPU and models | Release daemon suite | All seven tests passed, including explicit BF16 dual residency, both 2048² fits, both packed modes, cancellation and restart. The 256² BF16 PNG digests matched G6c and G8b. |
| Reference Mac, GPU and models | BF16 G3a and retained-store smoke tests | Passed. All 573 G3a rows, including 555 gated values, matched the accepted G8c replay byte for byte. Ledger SHA-256 `483e315c081683dc1e684f7641bca4e13491628cc9a188c0aae8266765f3c93d`. |

The initial implementation build `36e33d1` also passed the 36-job
physical workload. Clippy caught a nested guard and the workspace domain
test caught a model-specific match in the worker. The candidate uses a
single telemetry guard and selects model handles by their existing
registry indices. The tables below record the candidate replay.

## Acceptance epochs

Each epoch used a private daemon data and runtime root and the retained
store for its precision. The harness resized the pinned Klein and Z-Image
pear requests to 512 × 512 and kept their seed and four and nine steps
respectively. It submitted Klein, Klein, Z-Image, Z-Image three times
serially. It checked the result's pinned model, revision, effective
dimensions, steps, seed and denoiser weight precision. It hashed the stored
PNG and checked the reported model states and admissible size after
each job. Standard telemetry sampled every job with capacity 128.

The G9b native sampler polled actual macOS memory pressure and host-wide
swap, Foundation thermal state and power limits from `pmset -g therm`.
It identified the daemon through the private socket's peer PID, sampled
current RSS and recorded the lifetime physical footprint. It kept the
GPU lock through daemon stop and 60 seconds of recovery per epoch.
The epoch uses the frozen default 48 GiB budget and 40 GiB process
high-water cap. The separate explicit low-budget workloads remain in G9b.

The per-job tables use bytes. RSS is sampled after the job and footprint
is the daemon's lifetime high-water mark at that sample. “Other” gives
the residency decision and “Loads” counts successful loads of the
requested model in that daemon epoch.

All 36 jobs passed within the frozen budgets. Every measured MLX peak fit its
dispatch estimate and the 48 GiB budget. All 825 host samples read normal
pressure (level 1) and nominal thermal state, including the three recovery
windows. Power management reported no thermal or performance warning and
exposed neither a numeric CPU speed limit nor a scheduler limit.

Host swap stayed at 1,264,844,800 bytes (1,206.25 MiB) across all three
candidate epochs and their 60-second recovery windows. The post-daemon-suite
spot reading before the separate G3a replay was 50.88 MiB. Swap is host-wide,
and the epoch limits measure growth from each epoch's baseline.

Read-only SQLite integrity checks returned `ok` for all three candidate
data roots. Each contained 12 succeeded jobs and only the two expected
committed PNG objects, with hashes matching the job results. The BF16
512² hashes also matched G8a. Elevated pressure handling was exercised
with injected pure-tier inputs. Physical fault injection and instrumentation
qualification remain in G9b.

| Precision | Jobs | Active wall (s) | Samples | Max sample gap (s) | Peak RSS (bytes) | Peak footprint (bytes) | Max matched growth, MLX active / MLX cache / RSS (bytes) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 12 | 157.341 | 340 | 0.681 | 20615512064 | 22361128440 | 0 / 0 / 70352896 |
| U8 | 12 | 95.021 | 247 | 0.676 | 17489625088 | 20892023112 | 0 / 0 / 1572864 |
| U4 | 12 | 87.088 | 238 | 0.682 | 14238498816 | 15982734088 | 0 / 0 / 524288 |

| Precision | Klein PNG SHA-256 | Z-Image PNG SHA-256 |
| --- | --- | --- |
| BF16 | `ea30a005aeb5f92661b022af3609fb16c9bceb53cd80d43932051dd719d38be3` | `c7d299fe64acc9ccd864c67b10e89c03226020bf5cca24bf0ba97395f6098be8` |
| U8 | `036d762ae5e7d9046eac436e63357673216a0054990221b381f6a61c6a646dd0` | `c7efb51b9ab7791c18efdd02057e58337dca49894b4eabc0255f6cd2526b9f46` |
| U4 | `b710f0909517b21389172e08fbaad98ecb09a50603e1133cda20ce6106cb9dd6` | `eb3c48a2efa3083464602fad399f1e6360598262e51be7fe40bb428a4c605a17` |

### BF16

| Job | Model | Wall (s) | Other | Loads | MLX peak / estimate | MLX active / cache | RSS / footprint |
| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| 1 | klein | 15.053 | None | 1 | 16464968982 / 18181654982 | 14080817158 / 281804944 | 8019542016 / 9791789728 |
| 2 | klein | 3.091 | None | 1 | 16464968982 / 18181654982 | 14080817158 / 281804944 | 8019918848 / 9810827936 |
| 3 | z-image | 26.655 | Released | 1 | 22628068758 / 25423695302 | 20252043398 / 273940624 | 20464205824 / 22209150024 |
| 4 | z-image | 7.101 | None | 1 | 22628068758 / 25423695302 | 20252043398 / 273940624 | 20465041408 / 22209150024 |
| 5 | klein | 14.816 | Released | 2 | 20252043398 / 20654771654 | 14080817158 / 281804944 | 8110964736 / 22209150024 |
| 6 | klein | 2.972 | None | 2 | 16464968982 / 18181654982 | 14080817158 / 281804944 | 8111128576 / 22209150024 |
| 7 | z-image | 26.619 | Released | 2 | 22628068758 / 25423695302 | 20252043398 / 273940624 | 20545044480 / 22288104736 |
| 8 | z-image | 7.344 | None | 2 | 22628068758 / 25423695302 | 20252043398 / 273940624 | 20545159168 / 22288104736 |
| 9 | klein | 14.978 | Released | 3 | 20252043398 / 20654771654 | 14080817158 / 281804944 | 8181137408 / 22288104736 |
| 10 | klein | 3.093 | None | 3 | 16464968982 / 18181654982 | 14080817158 / 281804944 | 8181252096 / 22288104736 |
| 11 | z-image | 26.655 | Released | 3 | 22628068758 / 25423695302 | 20252043398 / 273940624 | 20615331840 / 22361128440 |
| 12 | z-image | 7.402 | None | 3 | 22628068758 / 25423695302 | 20252043398 / 273940624 | 20615512064 / 22361128440 |

### U8

| Job | Model | Wall (s) | Other | Loads | MLX peak / estimate | MLX active / cache | RSS / footprint |
| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| 1 | klein | 13.437 | None | 1 | 13014498582 / 14731211974 | 10630346758 / 281804944 | 4579819520 / 6354620592 |
| 2 | klein | 3.167 | None | 1 | 13014498582 / 14731211974 | 10630346758 / 281804944 | 4580098048 / 6354620592 |
| 3 | z-image | 24.944 | Retained | 1 | 27504682396 / 30293726028 | 25128657036 / 273940624 | 17213538304 / 20776433968 |
| 4 | z-image | 7.681 | Retained | 1 | 27504682396 / 30293726028 | 25128657036 / 273940624 | 17213833216 / 20874131784 |
| 5 | klein | 3.251 | Retained | 1 | 27512808860 / 29225227084 | 25128657036 / 281804944 | 17213652992 / 20881160544 |
| 6 | klein | 3.253 | Retained | 1 | 27512808860 / 29225227084 | 25128657036 / 281804944 | 17213800448 / 20883192136 |
| 7 | z-image | 8.006 | Retained | 1 | 27504682396 / 30293726028 | 25128657036 / 273940624 | 17214291968 / 20883192136 |
| 8 | z-image | 8.008 | Retained | 1 | 27504682396 / 30293726028 | 25128657036 / 273940624 | 17214406656 / 20883192136 |
| 9 | klein | 3.289 | Retained | 1 | 27512808860 / 29225227084 | 25128657036 / 281804944 | 17214111744 / 20891793736 |
| 10 | klein | 3.288 | Retained | 1 | 27512808860 / 29225227084 | 25128657036 / 281804944 | 17214226432 / 20892023112 |
| 11 | z-image | 7.941 | Retained | 1 | 27504682396 / 30293726028 | 25128657036 / 273940624 | 17215782912 / 20892023112 |
| 12 | z-image | 7.912 | Retained | 1 | 27504682396 / 30293726028 | 25128657036 / 273940624 | 17215979520 / 20892023112 |

### U4

| Job | Model | Wall (s) | Other | Loads | MLX peak / estimate | MLX active / cache | RSS / footprint |
| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| 1 | klein | 12.166 | None | 1 | 11174247702 / 12890960966 | 8790095878 / 281804944 | 2749972480 / 4526263128 |
| 2 | klein | 2.989 | None | 1 | 11174247702 / 12890960966 | 8790095878 / 281804944 | 2750349312 / 4526263128 |
| 3 | z-image | 22.591 | Retained | 1 | 22593414556 / 25382457292 | 20217389196 / 273940624 | 14236565504 / 15966202632 |
| 4 | z-image | 7.078 | Retained | 1 | 22593414556 / 25382457292 | 20217389196 / 273947536 | 14237450240 / 15966202632 |
| 5 | klein | 2.951 | Retained | 1 | 22601541020 / 24313958348 | 20217389196 / 281804944 | 14237270016 / 15978703624 |
| 6 | klein | 2.992 | Retained | 1 | 22601541020 / 24313958348 | 20217389196 / 281804944 | 14237417472 / 15978703624 |
| 7 | z-image | 7.156 | Retained | 1 | 22593414556 / 25382457292 | 20217389196 / 273940624 | 14237876224 / 15978703624 |
| 8 | z-image | 7.314 | Retained | 1 | 22593414556 / 25382457292 | 20217389196 / 273940624 | 14237974528 / 15978703624 |
| 9 | klein | 3.069 | Retained | 1 | 22601541020 / 24313958348 | 20217389196 / 281804944 | 14237646848 / 15978703624 |
| 10 | klein | 3.074 | Retained | 1 | 22601541020 / 24313958348 | 20217389196 / 281804944 | 14237761536 / 15982734088 |
| 11 | z-image | 7.442 | Retained | 1 | 22593414556 / 25382457292 | 20217389196 / 273940624 | 14238334976 / 15982734088 |
| 12 | z-image | 7.445 | Retained | 1 | 22593414556 / 25382457292 | 20217389196 / 273940624 | 14238498816 / 15982734088 |

### Raw evidence

The raw logs and harness are retained under ignored `build/g9d/candidate/`.

| File | SHA-256 |
| --- | --- |
| `stress-bf16-default.jsonl` | `fdd9c8af01d3af7276db176d3592825f33907e698b5cf207dc39abdda42577e5` |
| `stress-u8-default.jsonl` | `f3a1d55072083d6ed8193f29e119a3ea8cfc6ccdd74502e62362481723fb3c9a` |
| `stress-u4-default.jsonl` | `994a3af8c82061db7705fb9a4454d9a20cefe0d4a528402bca95f17549a0b5f8` |
| `qualify.rb` | `faf858d31b2d466bbdcc5d8c73b305495c06cd39be26c72411b84543e3b3f6d5` |
| `sample.m` | `e6f80b8d3b22cc9e85f33a40c5b4a7def53d91afaa338560c3281b4423cc60c9` |
