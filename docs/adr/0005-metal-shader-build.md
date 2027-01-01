# 0005 Metal shader compiler discovery and native build setup

> **Written for the Rust Engine.** Where it names Rust crates, Cargo or MLX, read it as history. [ADR 0038](0038-native-swift-engine.md) describes the Swift Engine.

Requirements ARC-001/006/007 and G1 follow-up 1.

Use the Xcode Metal component and matching macOS SDK. For local native
builds affected by SDK-qualified discovery, prepend the checked-in
[`tools/metal`](https://github.com/brampf/resut-engine/tree/swift-migration-evidence/tools/metal) directory to PATH for that command.
The wrapper intercepts the SDK-qualified Metal invocation used by G1. It
finds the existing compiler independently of the SDK-qualified launch,
passes the selected SDK explicitly as the sysroot and keeps Metal's module
cache under ignored `build/`. Every other `xcrun` command delegates to
`/usr/bin/xcrun` with its arguments intact. Use normal Xcode selection for both
queries. There is no installation, download, SDK patch, bundled compiler
or global configuration change in the wrapper.

```sh
PATH="$PWD/tools/metal:$PATH" xcrun -sdk macosx metal --version
PATH="$PWD/tools/metal:$PATH" xcrun -sdk macosx metal -o build/probe.metallib build/probe.metal
```

On Xcode 27.2 (27B52), SDK-qualified discovery reported a missing Metal
component. The wrapper reported Metal 32023.922 and compiled a synthetic
kernel including `metal_stdlib`.

The G5b workspace builds MLX for pure-tier commands as well as GPU runs.
Use the [README setup and test commands](../validation/engine-development.md#development-checks)
from a clean Apple Silicon checkout. The explicit setup script verifies
the SHA-256 of every archive against [the native input lock](https://github.com/brampf/resut-engine/blob/swift-migration-evidence/tools/native/inputs.lock)
before extraction. Its staging and installed directories are under ignored
`build/native/`. The lock pins Kitware CMake 4.2.3, the MLX 0.32.2
commit, {fmt} 12.1.0, nlohmann/json 3.11.3, gguflib, and metal-cpp 26.
MLX C at `a341b4925024b88b2c593468f16e12f5e17315da` is bundled in
`mlx-sys 0.7.0`, which is pinned by the registry checksum in
[Cargo.lock](https://github.com/brampf/resut-engine/blob/swift-migration-evidence/Cargo.lock). `cargo fetch --locked --target aarch64-apple-darwin`
populates the Rust cache explicitly.

The environment selects that CMake executable and passes the checked-in
`offline.cmake` through `CMAKE_TOOLCHAIN_FILE`. It forces disconnected
FetchContent and supplies the source directories from the lock's
SHA-256-addressed setup. Cargo runs offline as well. The same setup puts
the committed Metal wrapper on PATH and directs shader and temporary
output under `build/`. This replaces the earlier use of G1 build
directories and a local wrapper around CMake. Copy the built
`mlx.metallib` from the directory set by `MLX_RS_METAL_PATH` alongside the
matching executables before using or moving a source build.
