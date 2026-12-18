# G10 source release, part A

Initial source candidate `7f03540`. The review follow-up candidate is
`6e82df8`. Both build as Engine 0.1.0. The CLI, IPC, generation,
lifecycle and evidence contracts are retained. The two unreleased package
trust schemas and their verification tooling were removed.

## Local verification

The build host was the M5 Pro, 64 GB, macOS 27.3 reference configuration.
Preflight reported Xcode 27.3 (27C47), SDK 27.3 and Metal 32023.928. Rust
1.99.1 and the locked dependencies were fetched into an isolated home.
Preflight, hash-verified native setup, Cargo fetch and the release-profile
Standard build passed from an empty Cargo home and target in a fresh
local clone under ignored `build/`.

| Tier | Command or check | Result |
| --- | --- | --- |
| Pure | `cargo fmt --check` | Passed. |
| Pure | `cargo clippy --locked --workspace --all-targets -- -D warnings` and the same command with `--no-default-features` | Passed with the native Metal build environment and `CARGO_TARGET_DIR=build/target`. |
| CPU-only pure | `RESUT_CPU_ONLY=1 cargo test --locked --workspace` in a separate target | 64 passed, 21 ignored. Formatting and both Clippy configurations also passed with this backend on the source candidate. |
| Metal-enabled pure | `cargo test --locked --workspace --no-fail-fast` in `build/target` | 59 passed, 5 failed, 21 ignored. Four failures report `[metal::load_device] No Metal device available`. The mapped-view test reports `MLX could not map the BF16 weight`. See below. |
| Contract | `cargo run --locked --offline -p resut-contracts --features schema --example export_schemas -- build/schema-v1` and the revision 2 equivalent | Both schema directories compared equal to the tracked versions after removal of the two release schemas. |
| Locked inputs | Native setup with a deliberately incorrect Metal C++ archive hash in a scratch copy; `cargo metadata --offline --locked --format-version 1` with a stale lockfile in a scratch clone | Both refused. The native archive was rejected before extraction. |
| Metal compile | `cargo build --locked --release --bins` for `resut` with no default features and the appropriate collector feature, with `-p resut-mcp` for Observable and Research | All four passed with a clean candidate commit, exact features, native arm64 target, release profile and matching CLI digest. Mach-O inspection confirmed arm64 and system dylibs for the rebuilt Standard CLI and daemon. MCP was present in Observable and Research only. A Standard rebuild after `cargo clean --release -p resut` passed with `cargo build --offline --locked --release -p resut --bins`. |

The five native pure failures were
`bf16_view_preserves_bits_and_lives_past_the_shard_handle`,
`packed_positions_and_schedules_match_all_three_cases`,
`serialized_small_case_noise_preserves_the_original_bf16_bits`,
`metrics_use_each_channels_reference_norm_and_linear_quantile` and
`schedule_and_small_noise_fixtures_are_bit_exact`. Each passed on the CPU-only
backend. GPU opt-in remained unset.

## Interactive source build and use

Pasted README blocks in interactive zsh over a pseudo-terminal with a
minimal environment. Used local clones in place of the public URL and
commits in place of tags. The first clone used an isolated home for rustup,
Cargo and build outputs. Used separate scratch roots to avoid touching an
existing daemon or model store. For compilation the harness limited CMake
parallelism to six jobs.

- Checked the pinned publisher URLs using 11 small downloads matched by
  SHA-256 and seven HEAD requests returning HTTP 200. Retrieved the pinned
  Apache-2.0 license. No weights were downloaded.
- Tested the exact download block against a local copy of the retained
  originals, including fetching and verifying a missing 446-byte model index.
  The normal per-user data root inside the scratch home held 30,058,708,839
  bytes of verified originals and conversion. Import, BF16 conversion
  and `resut model inspect --rehash` passed and reported `available`.
- On the private scratch endpoint, the release CLI started the daemon,
  reported ready and healthy, printed capabilities and listed jobs and
  models. Stop returned `stopped`. The client path block printed the
  absolute CLI path. The default socket location on a separate standard
  account is part of independent review.

- Built two clean commits in separate clones, stopped each daemon before
  switching the CLI path and returned to the older build. Both builds
  reported the expected commit and 0.1.0. The stored Klein conversion
  survived the switch, rollback and old build removal. The model removal
  command then removed the Engine store entry while leaving the source
  snapshot in place. Scratch data was removed separately.
- The standalone Observable README block also built and reported its
  variant from a separate target directory. The cold Standard Cargo
  release directory occupied about 1.5 GiB, in addition to the native
  inputs (275 MiB) and about 586 MiB of Rust tooling and cached Cargo inputs.

## Independent review and follow-up

The reviewer accepted the removal, CI configuration, retained contracts and
history audit on `7f03540`. Outside the sandbox, formatting and both Clippy
configurations passed, with 64 passed and 21 ignored in the Metal-enabled
workspace suite. The reviewer’s independent scan agreed with the history audit.

The follow-up corrects the README setup, version switching, removal order
and space estimate. The build identity fields are unchanged. The build script
requires the workspace root to be a Git checkout. An unpacked `git archive`
failed in `cargo check --offline --locked -p resut-daemon` with the Git clone
diagnostic. The compiled build script gave the same single sentence and exit
status 1 with the archive inside an unrelated checkout and outside Git.

Reran `cargo fmt --check`, both Clippy configurations and the workspace
suite after the build script change. Formatting, both lints and the CPU-only
suite passed (64 passed, 21 ignored). The Metal-enabled suite again had
59 passed, 5 failed and 21 ignored. The mapped-view test reported
`MLX could not map the BF16 weight`. The two Klein fixture tests for
packed positions and serialized noise, the Klein channel-metrics test
and the Z-Image schedule/noise test reported `No Metal device available`.
GPU opt-in remained unset.

In one fresh interactive zsh, pasted the README blocks in order from
native setup and build through removal. Substituted two local clones and
reviewed commits for the release tags. Used the retained Klein originals,
the default data layout inside an isolated home, and a private scratch
endpoint. Both release builds reported 0.1.0 and their expected clean
commits. The same-shell CLI setup, import, conversion, full rehash, daemon
start and health, client path, forward switch, rollback, targeted model
removal and build removal passed. The new and old daemon each reported ready
after their switch. Verified the first build directory was gone and the
original model snapshot remained. The GPU generation and its dependent
export and Preview blocks were omitted.

## Limits

The independent standard-account journey, the first source-candidate
GPU image and PNG comparison, PNG export and Preview of that image,
and a hosted CI run remain open. The hosted account limit prevented CI
from starting. No GPU opt-ins ran, and no tag, release or visibility change
was made. Build a Git clone of the reviewed release tag. GitHub's generated
source archives lack Git metadata and cannot be built. The build stops
with a diagnostic explaining the Git clone requirement.

[Publication audit](G10-publication-audit.md) · [Source-only legal audit](G10-legal-provenance.md) ·
[Draft release notes](G10-release-notes.md).
