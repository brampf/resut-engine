# Design decisions

Each file records one decision and its reasons. Older files keep their original text. They were
written while the Engine was in Rust. The rules for commands, files and models carried over to Swift.

| No. | Decision | Status |
|---|---|---|
| [0001](0001-local-ipc-and-cli.md) | Local IPC and CLI output | Applies |
| [0002](0002-paths-and-permissions.md) | Local paths, authorization and permissions | Applies |
| [0003](0003-runtime-limits.md) | Wire limits, queue bounds and deadlines | Applies |
| [0004](0004-compatibility.md) | Engine SemVer and interface revisions | Applies |
| [0005](0005-metal-shader-build.md) | Metal shader compiler discovery and native build setup | Rust details are history |
| [0006](0006-schema-conformance.md) | Rust and JSON Schema agreement | Rust details are history |
| [0007](0007-evidence-and-persistence.md) | Evidence, measurement and durable records | Applies |
| [0008](0008-lifecycle.md) | Job, model and daemon lifecycle | Applies |
| [0009](0009-offline-flux-model-store.md) | Offline FLUX model store | Import rules replaced by 0031 |
| [0010](0010-flux-bf16-pipeline.md) | FLUX BF16 pipeline and reference boundaries | Rust details are history |
| [0011](0011-local-flux-daemon.md) | Local FLUX daemon and job ownership | Applies |
| [0012](0012-flux-memory-and-seed.md) | FLUX memory admission and seed mapping | Rust details are history |
| [0013](0013-z-image-model-store.md) | Pinned Z-Image-Turbo bundle and BF16 conversion | Import rules replaced by 0031 |
| [0014](0014-z-image-bf16-pipeline.md) | ADR 0014 — Z-Image-Turbo BF16 pipeline | Rust details are history |
| [0015](0015-two-model-serving.md) | · Two-model daemon serving and residency | Applies |
| [0016](0016-klein-file-backed-weights.md) | File-backed BF16 text weights for FLUX.2 Klein | Rust details are history |
| [0017](0017-observability-builds.md) | Compile-time observability and per-job measurements | Rust details are history |
| [0018](0018-read-only-mcp.md) | Read-only MCP over stdio | Retired: no MCP server |
| [0019](0019-8-bit-qualification.md) | Gate the 8-bit profile before exposing it | Retired: full models only, see 0035 |
| [0020](0020-4-bit-qualification.md) | Share affine conversion and qualify the 4-bit profile | Retired: full models only, see 0035 |
| [0021](0021-release-manifest-and-trust.md) | Release manifest, local packaging and publisher trust | Replaced by 0024 |
| [0022](0022-ci-and-reproducible-builds.md) | Hosted CI and repeatable native builds | Rust details are history |
| [0023](0023-pressure-aware-residency.md) | Pressure-aware model residency | Applies |
| [0024](0024-source-releases.md) | Source releases | Applies |
| [0025](0025-model-management.md) | Model acquisition and installed precisions | Partly replaced by 0031 |
| [0026](0026-flux3-local-store.md) | FLUX 3 local acquisition and mixed-precision conversion | Partly replaced by 0031 |
| [0027](0027-flux3-inference.md) | FLUX 3 staged inference and admission | Partly replaced by 0028 and 0037 |
| [0028](0028-flux3-fp32.md) | Full-precision products and the FLUX 3 reference profile | Partly replaced by 0034 |
| [0029](0029-flux3-prompt-length.md) | FLUX 3 rendered prompt length and admission | Applies |
| [0030](0030-flux3-sizes.md) | FLUX 3 image dimensions and admission | Applies |
| [0031](0031-hugging-face-cache.md) | Use verified Hugging Face snapshots directly | Loading partly replaced by 0037 |
| [0032](0032-qwen-image-inputs.md) | Qwen-Image-2.1 inputs and local acquisition | Applies |
| [0033](0033-qwen-image-inference.md) | Qwen-Image-2.1 inference and discovery | Loading partly replaced by 0037 |
| [0034](0034-flux3-accelerated-products.md) | Scoped accelerated FP32 products for FLUX 3 | Applies |
| [0035](0035-full-models-only.md) | Serve full models and retain packed inventory | Applies |
| [0036](0036-qwen-image-turbo.md) | Recommend the pinned Qwen-Image-2.1-Turbo profile | Applies |
| [0037](0037-staged-direct-weight-reads.md) | Read staged weights directly into MLX buffers | Applies |
| [0038](0038-native-swift-engine.md) | Native Swift Engine for FLUX.2 Klein | Applies |
