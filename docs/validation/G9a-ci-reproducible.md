# G9a CI and reproducible builds

## Local environment

Native arm64 macOS 27.3, Xcode 27.3 (27C47), SDK 27.3 (26C57), and
Metal 32023.922. Rust and Cargo 1.99.1, Apple Clang 21.0.0, CMake 4.2.3,
Ruby 2.6.10 and OpenSSL 3.6.3. Native source and Cargo versions are
specified by the repository lockfiles.

The managed sandbox reported `cannot execute tool 'metal' due to missing
Metal Toolchain` through the Xcode launcher even though the component was
mounted. The installed compiler reported its version when called directly.
Local builds set `RESUT_METAL_COMPILER` to that executable and use the selected
Xcode SDK. No system configuration changes were made. The local Rust stable
installation already reported the pinned 1.99.1 for Rust and Cargo.

The clean CPU-only Cargo target completed the workspace suite with
`RESUT_GPU_TESTS` unset (64 passed, 21 ignored). The GPU and model tiers
were not run.
