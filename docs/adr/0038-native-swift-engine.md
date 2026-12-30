# 0038 Native Swift Engine for FLUX.2 Klein

SW0 decision, 2026-12-30. [Evidence and remaining gates](../validation/SW-swift-engine.md#results).

Proceed with SW1 on Apple silicon. Build the developer pipeline in Swift 6
using system frameworks. Use MPSGraph for attention, linear projections and
convolution. Use small Metal kernels for embedding, Euler updates, unpacking
and decoder operations where fusion bounds the live working set. Exclude
the incorrect MPP convolution. Core ML and Core AI have no established
file-backed BF16 path for this checkpoint.

Map the original text and transformer shards read-only. Bind byte offsets
through shared no-copy Metal buffers and MPSNDArray. Check aliasing and
results on the reference GPU. Copy only active VAE coefficients into
aligned buffers because some start at two-byte alignment. Reuse compiled
graphs with per-layer feeds and release weights at stage boundaries.

This decision covers Klein development only. Keep the Rust control,
public interfaces and frozen quality bars unchanged. Replacement still
requires SW1 parity, image review and the SW2 time and memory comparison.
