# G9a CI and reproducible builds

Candidate `92481fb6fafe131749aaa69a035eae418c8cd982` on
`m/g9a-ci-reproducible`.

## Local environment and checks

Native arm64 macOS 27.3, Xcode 27.3 (27C47), SDK 27.3 (26C57), Metal
32023.922, Apple Clang 21.0.0, CMake 4.2.3, Rust and Cargo 1.99.1, Ruby
2.6.10, zlib 1.2.12 and bsdtar 3.5.3 (libarchive 3.7.4). OpenSSL 3.6.3
was built from the hash-verified source by `tools/release/setup-openssl`.
Local Cargo used the preinstalled toolchain reporting the pinned version.

The managed sandbox's Xcode launcher reported `cannot execute tool 'metal'
due to missing Metal Toolchain` even though the component was mounted.
Preflight failed and printed `xcodebuild -downloadComponent MetalToolchain`.
Pointing `RESUT_METAL_COMPILER` at the installed executable passed preflight
and built Metal shaders with the selected Xcode SDK. No system configuration
changes were made. In a separate empty setup directory, the setup script
fetched, hash-verified and unpacked all six locked native inputs. `cargo fetch
--locked --target aarch64-apple-darwin` completed.

| Check | Tier and result |
| --- | --- |
| `cargo fmt --check` | Pass |
| `cargo clippy --locked --workspace --all-targets -- -D warnings` | Metal-enabled compile, pass |
| `cargo clippy --locked --workspace --all-targets --no-default-features -- -D warnings` | Metal-enabled compile, pass |
| `cargo test --locked --workspace` | Pure tier with Metal-enabled MLX. The sandbox run stopped on the FLUX mapped BF16 test. A repeat with `--no-fail-fast` reported 60 passed, 5 failed and 21 ignored. |
| `RESUT_CPU_ONLY=1 cargo test --locked --workspace` | Pure tier in a separate Cargo target directory, 65 passed and 21 ignored. |
| `tools/release/check-openssl` | E2 fixture tier, all 26 labelled cases matched. The stable fixture returned `UnsupportedOs` for an explicit fixture OS of 26.0.0 and passed for 27.0.0. |

Four of the Metal-enabled test failures reported `[metal::load_device] No
Metal device available` while creating MLX arrays (FLUX exact twice, FLUX
model metrics and Z-Image exact). The FLUX library test reported `MLX could
not map the BF16 weight`. All five passed with the CPU backend. The reviewer
reruns the Metal-enabled workspace suite where MLX can initialize Metal.
`RESUT_GPU_TESTS` stayed unset throughout. No GPU or model tier ran.

## Standard archive reproduction

After loading `tools/native/env.sh`, run `tools/release/package standard`
from the clean candidate with `CARGO_TARGET_DIR` set to an unused directory
under `build/`. Move the generated `build/release/standard` directory aside
and repeat with a second unused Cargo target directory. Both local
invocations compiled the release binaries and MLX with Metal from scratch.
`diff -r` matched the entire outputs and `cmp` matched the archives. The
package includes the MLX library, CLI, daemon, schemas, notices and
`build-provenance.json`. Its fixture manifest is unsigned.

Local SHA-256 for `resut-engine-0.1.0-macos-arm64-standard.tar.gz`:
`4759e1cc1d79115780e40bd5c4e1cbf795af5d580f34ebd0ce9a3989417f663b`.

## GitHub Actions

The first run built and packaged all four variants and matched both
Standard archives. Its OpenSSL build passed, but the valid E2 fixture
returned `UnsupportedOs` because the verifier used the runner's macOS 26
version against the fixture's macOS 27 floor. The candidate sets the
fixture OS explicitly to the same 27.0.0 value as the Rust fixture test.
The release verifier still uses the real host OS and rejects the override
outside fixture mode. [Initial run](https://github.com/brampf/resut-engine/actions/runs/50257342750).

The candidate passed all five jobs on hosted arm64 macOS. The CPU job
passed formatting, both Clippy configurations, 65 workspace tests (21
ignored) and the 26 E2 fixture checks with the pinned OpenSSL. The four
Metal jobs produced unsigned fixture packages. The Standard job used two
independent build targets and matched the full package directories byte
for byte. [Passing candidate run](https://github.com/brampf/resut-engine/actions/runs/50258235718).

Standard runner provenance recorded Xcode 26.6 (17F113), SDK 26.5 (25F70),
Metal 32023.883, Apple Clang 21.0.0, CMake 4.2.3, Rust and Cargo 1.99.1,
Ruby 3.4.13, zlib 1.2.12 and bsdtar 3.5.3 (libarchive 3.7.4). Both
Standard archives on that runner had SHA-256
`c4a30a7b5d6465d3541feb0d9ad8b2a246b8a8801860b744bceb7d84209c5239`.
The local and hosted comparisons each used their own recorded toolchain.
