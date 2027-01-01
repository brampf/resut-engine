# 0016 File-backed BF16 text weights for FLUX.2 Klein

> **Written for the Rust Engine.** Where it names Rust crates, Cargo or MLX, read it as history. [ADR 0038](0038-native-swift-engine.md) describes the Swift Engine.

Requirements RUN-004/005/007 and OD-08, milestone G8a.

The daemon retains Klein's BF16 text encoder, denoiser and VAE across jobs.
On the reference Mac the VAE reaches its maximum workspace while all
three are resident. Klein now uses read-only private file mappings for
its sealed text-encoder shards. MLX holds a managed buffer and a contiguous
tensor view for each checked range. The underlying file pages can stay
clean and be reclaimed without writing them to swap. No weights are
converted at runtime. The denoiser and VAE retain their existing placement.

The model store opens the shards read-only through checked directory
handles and validates tensor ranges against the pinned catalog. The daemon
holds its store read lease for the serving epoch. Each MLX buffer owns its
mapping until the last view or pending computation releases it. File
offsets are rounded down to the system page boundary, and the tensor view
skips the page prefix. A private writable conversion uses the existing
buffered loader. This preserves support for previously accepted copies
while restricting maps to sealed store files.

Darwin's process footprint and MLX allocator counters measure different
things. The admission planner keeps charging the full BF16 weights
because the mapped ranges still count in MLX and can be resident under
pressure. Klein's workspace allowance adds 5 MiB. That bounds the measured
2,310,592 bytes of prefixes by allowing a full 16 KiB page for each of the
298 mapped tensors. Both profiles share a 384 MiB allocator cache allowance.
This reduces transient footprint and preserves the existing per-area
envelopes and default-budget size boundaries. The planner still refuses
over-budget work before model allocation and rechecks it at FIFO dispatch.

[G8a measurements and numerical verification](../validation/RESULTS.md#g8a-bf16-memory-reduction)
