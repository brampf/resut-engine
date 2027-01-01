# 0012 FLUX memory admission and seed mapping

> **Written for the Rust Engine.** Where it names Rust crates, Cargo or MLX, read it as history. [ADR 0038](0038-native-swift-engine.md) describes the Swift Engine.

Requirements RUN-004/005/007 and G1/G5b follow-ups.

Count all four converted Safetensors shard byte lengths in the resident
weight estimate, including the small headers. MLX's CPU-stream reads
materialize non-file-backed memory. For width × height pixels and
`T = pixels / 256 + 512` joint tokens, the activation allowance is
`3 × 24 × T² × 4 + 128 × 3072 × T + 512 × pixels + 1 GiB` bytes. Those
terms reserve attention planes, packed token and projection workspace,
VAE transients and fixed overhead. The planner adds a 512 MiB allocator
cache allowance to the weights and activations. It persists the estimate
and headroom before allocation and reports them as estimates. The
strategy keeps the complete BF16 pipeline resident with serial generation.

The default admission budget is 75% of unified memory. An explicit
`RESUT_MEMORY_BUDGET_BYTES` may select another budget up to physical
memory, leaving the macOS pressure check active. Before admission and
at worker checkpoints, a pressure level other than normal refuses or
fails the job. The daemon applies an MLX process allocation limit and
cache limit when it first loads the model. Successful results carry
MLX active and cached bytes and macOS pressure and system swap usage
as point observations. System swap usage does not attribute bytes to
the daemon.

The serial worker resets the process-global MLX peak at the start of
each job. On a cold job it captures the model-load high-water mark
after materializing the weights and resets again for generation.
`mlx_peak_bytes` is the larger of the two measured windows on a cold job
and the measured generation high-water mark on a resident job. Cold
results also include `mlx_model_load_peak_bytes`. These counters cover
active bytes tracked by MLX. The cache counter is a separate point
observation, and macOS process footprint includes other allocations.
`estimated_peak_bytes` remains the conservative admission allowance.

In the public reference profile, parse the 16 lowercase hex digits as
one unsigned 64-bit integer and construct the explicit MLX 0.32.2 random
key from it. On the CPU stream draw standard-normal FP32 values in
contiguous packed `[1, (width / 16) × (height / 16), 128]` order, then
cast to BF16 before the FLUX pipeline. The call carries its own key and
does not consume process-global PRNG state. The public test compares
PNG hashes for independently admitted jobs with the same seed. The G3a
fixture specification supplies realized reference noise via serialized
samples but no seed-to-bytes algorithm. The public seed mapping therefore
has a deterministic-repeatability check, while the G3a numerical
acceptance replays the serialized samples under its frozen bars.

## Later memory decisions

[ADR 0015](0015-two-model-serving.md) supersedes the initial workspace
formula. P4 uses the BF16 area rate there and retains the 5 MiB allowance
for prefixes of mapped Klein text tensors. The seed mapping still applies.
