# 0010 FLUX BF16 pipeline and reference boundaries

> **Written for the Rust Engine.** Where it names Rust crates, Cargo or MLX, read it as history. [ADR 0038](0038-native-swift-engine.md) describes the Swift Engine.

Requirements ARC-003/005, MOD-003/004, NFR-002 and G4 follow-up 3.

The `resut-flux` crate owns the pinned model mathematics, geometry, prompt
format, schedule and image boundaries. Internal modules separate the text
encoder, denoiser and VAE. Weights load through MLX's Safetensors reader
from a caller-verified G5a conversion. The reviewed R1 tensor map supplies
the active names and shapes, and the loader checks them and their BF16
storage dtype. The caller owns stream selection, residency and the store
verification lifecycle. Stage entry points support fixed-input checks.
The pipeline observer provides the actual stage outputs for trajectory
checks without holding every intermediate for the whole run.

The pipeline accepts the packed BF16 initial sample explicitly. This lets
the same compute stages replay the reference noise files exactly and lets
a caller select its own noise source. The handoff describes the distribution
and reference generator at a high level. It specifies exact realized noise
through serialization. A seed-to-bytes implementation of the reference
generator would require an additional sanitized algorithm contract.

Stage boundaries follow the R1 BF16 contract with FP32 at specified
reductions, time features, FLUX rotary operations, Euler arithmetic and
final RGB postprocessing. MLX owns dispatch and the Metal kernel
accumulator details. The profile reports observed stage-boundary dtypes
and documents explicit widenings. The checked-in tolerance file gates the
free trajectory against its FP32 witness. Teacher-forced comparisons use
the G3a BF16 output with captured inputs and report metrics for later user
approval. The test runner reports a pass within 5% of a frozen metric bar
as borderline.

Use the G1-selected `mlx-rs 0.34.0`, `mlx-sys 0.7.0` and native MLX
with Accelerate and precompiled Metal kernels. The production crate
compiled through the committed [Metal wrapper](0005-metal-shader-build.md).
No device settings or global compiler configuration are required.
Differentiation and training were outside this inference verification.
Most model math is expressed as MLX operations. Stock fused attention
and normalization require separate gradient verification before reuse
in training, with the documented equations available for composition
from differentiable primitives if needed.
