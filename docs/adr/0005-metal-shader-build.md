# 0005 Metal shader compiler discovery

Requirements ARC-001/006/007 and G1 follow-up 1.

Use the Xcode Metal component and matching macOS SDK. For local native
builds affected by SDK-qualified discovery, prepend the checked-in
[`tools/metal`](../../tools/metal/) directory to PATH for that command.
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
kernel including `metal_stdlib`. The output was identified as a macOS
MetalLib executable, version 1.2.9. The Rust workspace has no MLX or Metal
linkage in G4. When a production MLX crate arrives, use the same scoped
PATH with the pinned binding build and package the locally built library
with its matching native binary. Clean full native dependency build, GPU
execution and reproducible release packaging require later verification.
