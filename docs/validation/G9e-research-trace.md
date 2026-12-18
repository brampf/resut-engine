# G9e — Complete Research traces

G9e addresses the capacity-128 stop in [G9b](G9b-restart.md#loss-checks-and-research-stop).
The [frozen budgets](G9b-budgets.md) and numerical tolerances apply unchanged.
The folding and loss accounting are specified in [ADR 0017](../adr/0017-observability-builds.md#g9e-repeated-denoising-observations).

## Capacity

Both models allow up to 50 steps. Klein starts at one and Z-Image at two.
The table gives peak trace entry counts for successful jobs with all of each
row's collectors on. It assumes a cold load with eviction, all standalone
tensor statistics available, and mixed sample availability per folded
operation. The latter costs one more entry than a fully measurable range.
`N` is the requested step count.

| Collectors | Klein entries / maximum | Z-Image entries / maximum | Guaranteed zero drops at capacity 128 |
| --- | --- | --- | --- |
| Minimal | 0 / 0 | 0 / 0 | Both models through 50 |
| Standard | 10 + N / 60 | 10 + N / 60 | Both models through 50 |
| Observable or Research with diagnostics off | 19 + 3N / 169 | 20 + 5N / 270 | Klein through 36, Z-Image through 21 |
| Research with diagnostics on | 66 + N / 116 | 96 + N / 146 | Klein through 50, Z-Image through 32 |

The Research formula is 65 entries for Klein at one step, where mixed
availability cannot occur. Above the guaranteed limits, retention still
depends on actual residency, collector switches and sample availability.
The 50-step worst case for Z-Image can require 18 more entries than the cap.
The loss counter is in original observations, so it can exceed the number
of missing entries. The fixed Standard counters (up to 14) and two collector
counters sit outside the capped list.

Standard has at most ten fixed trace entries and one duration per completed
denoising step. Profiling adds five dispatch entries, one model residence
span, and three unnumbered pipeline spans on Klein or four on Z-Image.
Without diagnostics it adds two spans per Klein step and four per Z-Image
step. With diagnostics, the per-step spans are folded with the corresponding
tensor observations. Klein has three standalone tensors of ranks 3, 4 and 4,
and two rank-3 denoising ranges. Z-Image has four standalone tensors of ranks
2, 4, 4 and 4, and four denoising ranges of ranks 4, 1, 4 and 4. Each standalone
tensor uses at most its rank plus five entries. Each range uses at most its
rank plus seven entries, including the total host span and mixed availability
count. The shapes and dtypes stay stable within each operation for the
supported BF16, 8-bit and 4-bit serving paths.

## Reference Mac runs

Apple M5 Pro, 64 GiB unified memory, macOS 27.3 (26C62). Native preflight
passed with Xcode 27.3 (27C47), SDK 27.3 and Apple Metal compiler
32023.928. Rust was 1.99.1 (58cf8f9c3), Cargo 1.99.1 (5f94df478).
The before builds came from clean `3928cde` and the after builds from
clean `0eb8002`. Both used the same locked native inputs, Cargo lockfile,
release profile and feature matrix. Each CLI ran with its own matching daemon.

Each build used the following commands at its respective revision. The
first three lines also establish the environment for the acceptance harness.

```sh
lockf -k "$RESUT_GPU_LOCK" tools/native/preflight
. tools/native/env.sh
export CARGO_TARGET_DIR=build/target
lockf -k "$RESUT_GPU_LOCK" cargo build --locked --release -p resut --bins --no-default-features
lockf -k "$RESUT_GPU_LOCK" cargo build --locked --release -p resut --bins --no-default-features --features telemetry
lockf -k "$RESUT_GPU_LOCK" cargo build --locked --release -p resut --bins --no-default-features --features diagnostics
lockf -k "$RESUT_GPU_LOCK" ruby build/g9e/measure.rb before
lockf -k "$RESUT_GPU_LOCK" ruby build/g9e/measure.rb after
ruby build/g9e/compare.rb
```

The acceptance harness retained each CLI and daemon pair before building the
next variant. It set `G9E_EXPECTED_COMMIT` to the corresponding build commit
and checked it with the variant and clean state in every result. It used
the Engine's pinned pear requests in `tests/fixtures/g5c/pear.json` and
`tests/fixtures/g6c/pear-z-image.json` with both dimensions set to 512.
The BF16 store at `build/g6a-model-store` supplied the existing conversion
through a shared read lease. A fresh daemon per model, build and capacity used
private mode-0700 runtime and data roots in ignored `build/`. The harness
launched `resutd --serve-local`, recorded its PID, and queried
`resut capabilities --json`. It submitted each job through
`resut generate --request <pear-request> --json` and verified the committed
PNG against the receipt and the pinned digest. It used `resut stop --json`
on the private socket and reaped the recorded daemon PID.

The trace sampled every dispatch. Research enabled diagnostics explicitly.
Each capacity-128 row is one cold job. Each capacity-1 row is a cold job
followed by two warm jobs in the same daemon. Host samples came from the
existing native G9b sampler during the epochs, including pressure, thermal
state, swap, RSS and lifetime physical footprint. The CLI time limit was
90 seconds per job. This is the G9e trace check. The separate G9b overhead
comparisons and physical qualification remain in G9b.

### Per-job event counts

Each triple is retained trace entries / dropped observations / collector
failures. The retained count excludes the fixed counters. A dash means
Minimal omitted the measurements member entirely. The capacity-1 triples
are in execution order.

| Model | Build | Capacity | Before | After |
| --- | --- | ---: | --- | --- |
| Klein | Research | 128 | 117/0/0 | 63/0/0 |
| Klein | Research | 1 | 1/116/0, 1/115/0, 1/115/0 | 1/116/0, 1/115/0, 1/115/0 |
| Z-Image | Research | 128 | 128/264/0 | 96/0/0 |
| Z-Image | Research | 1 | 1/391/0, 1/390/0, 1/390/0 | 1/391/0, 1/390/0, 1/390/0 |
| Klein | Standard | 128 | 13/0/0 | 13/0/0 |
| Klein | Standard | 1 | 1/12/0, 1/11/0, 1/11/0 | 1/12/0, 1/11/0, 1/11/0 |
| Z-Image | Standard | 128 | 18/0/0 | 18/0/0 |
| Z-Image | Standard | 1 | 1/17/0, 1/16/0, 1/16/0 | 1/17/0, 1/16/0, 1/16/0 |
| Klein | Minimal | 128 | 0/—/— | 0/—/— |
| Klein | Minimal | 1 | 0/—/—, 0/—/—, 0/—/— | 0/—/—, 0/—/—, 0/—/— |
| Z-Image | Minimal | 128 | 0/—/— | 0/—/— |
| Z-Image | Minimal | 1 | 0/—/—, 0/—/—, 0/—/— | 0/—/—, 0/—/—, 0/—/— |

Both Research jobs at capacity 128 kept each completed-step duration and
their text, VAE, pixel, PNG and run measurements. Klein's two operation
ranges cover steps 01 through 04, each with 1,024 sampled elements.
Z-Image's four ranges cover steps 01 through 09. Its input, denoiser and
scheduler ranges each contained 2,304 elements, and its scalar time range
contained nine. At capacity 1, the loss counts matched the before build
for every job. Standard's ordered metric, stage, source, unit, availability
and method records matched baseline. Minimal omitted the measurement payload
for every job.

All 48 measured jobs reproduced the expected PNG digests.

| Model | PNG SHA-256 |
| --- | --- |
| Klein | `ea30a005aeb5f92661b022af3609fb16c9bceb53cd80d43932051dd719d38be3` |
| Z-Image | `c7d299fe64acc9ccd864c67b10e89c03226020bf5cca24bf0ba97395f6098be8` |

Both cohorts stayed at normal memory pressure and nominal thermal state,
with no swap growth from epoch baselines. Maximum daemon lifetime footprint
was 22,207,216,712 bytes before and 22,206,086,168 bytes after. macOS did not
expose numeric CPU speed or scheduler limits to the sampler. These short
scope-specific runs supply coverage and loss evidence.

### Evidence identifiers

Raw ledgers, executable pairs and harnesses are in ignored `build/g9e/`.
The ledger inventory hashes cover one line per JSONL ledger, sorted by file
name, with the ledger SHA-256 followed by its basename.

| Evidence | SHA-256 |
| --- | --- |
| Before ledger inventory | `3a8f9e1cfd7a69ab50b600ca422e51f442766a4c17de71d1edbd3fbc62e5500e` |
| After ledger inventory | `ce1d41d48c6ea5b333dbd1c09b1ff23b9c3a90d5843e058ee5e7908f56778c64` |
| Measurement harness | `50754e852362500fe9cbf565fafe10ee2daba53e18c7356f66792769ffb0a96d` |
| Comparison script | `1c4ca907ccdacf90a2cfe2674df6940489e049a9a91a342aa5a70a2795ec9a5f` |

| Revision | Variant | CLI SHA-256 | Daemon SHA-256 |
| --- | --- | --- | --- |
| `3928cde` | research | `67551c75362f8eddc158e686761332436d2e9c5f3af66991dd63b431fa0bf212` | `24593b414dafabaace83f993f8fb09569a84510639ddc6a6fdd888a46d570830` |
| `3928cde` | standard | `c97404c2553689ce0821c4212cc5e85aa3346706b33999cf8c8aa7c586e36154` | `b50aa93b1e3f9f2f2e7020b91e19637bd2311a24286d104b7cf5d17e589434de` |
| `3928cde` | minimal | `758adcf5421cbd5099a1deafcf171ba79f04a61292b22df1ca41112033429ee6` | `ee6aa2f7eb88c8fae97405024f0b38af0c0a6c4c10150854780fb16713173462` |
| `0eb8002` | research | `4254d122303195950ebb706b8620469ff342f9888e85a5b5c1be0d194ce02864` | `384ae04e062df726dd2a3d31d89832670e995c8c4f993129973d76fb6afd931d` |
| `0eb8002` | standard | `cea47564b88151a3279640fc0510c5c72cc62bdf7e52933c35da7345a804aa42` | `6a8255c708b78cfa7a8abbff9f0e48b80e87fd1112591ecbf832d6d3c7dfdbbc` |
| `0eb8002` | minimal | `19db1c1cb1efdc44be6a04d9c36aaf717d022c1d378b99c8a2896814f342c502` | `a3a2bf7323693184b36a17ee1c21300fdd56c6176f883a3e58cecd1e7d49c193` |

## Verification

Pure tier on the candidate used the native environment and
`CARGO_TARGET_DIR=build/target` with GPU/model tests unset.

```sh
cargo fmt --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo clippy --locked --workspace --all-targets --no-default-features -- -D warnings
cargo clippy --locked --workspace --all-targets --features resut/diagnostics -- -D warnings
cargo test --locked --workspace
cargo test --locked --workspace --features resut/diagnostics
```

All passed. The diagnostics-enabled tests exercised weighted aggregation,
mixed availability, range splitting, original observation loss at forced
saturation, the full supported step ranges with synthetic CPU inputs and
the framed terminal IPC result with a full trace.

The reference-Mac daemon observability tests ran with `RESUT_GPU_TESTS=1`,
using the existing Klein BF16 store and isolated test roots. Each selected
the ignored `public_observability_variants` test once. The Research test
also validated a successful diagnostics-only, 20-step terminal JSONL
event and its revision 1 schema.

```sh
export RESUT_GPU_TESTS=1
lockf -k "$RESUT_GPU_LOCK" cargo test --locked --release -p resut --no-default-features --test daemon public_observability_variants -- --include-ignored --nocapture --test-threads=1
lockf -k "$RESUT_GPU_LOCK" cargo test --locked --release -p resut --no-default-features --features telemetry --test daemon public_observability_variants -- --include-ignored --nocapture --test-threads=1
lockf -k "$RESUT_GPU_LOCK" cargo test --locked --release -p resut --no-default-features --features diagnostics --test daemon public_observability_variants -- --include-ignored --nocapture --test-threads=1
```

All three GPU invocations passed one test each. The recorded test times were
43.07 seconds for Research, 37.11 for Standard and 13.09 for Minimal.
