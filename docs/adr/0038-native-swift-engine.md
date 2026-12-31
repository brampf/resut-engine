# 0038 Native Swift Engine for FLUX.2 Klein

SW0 decision, 2026-12-30. [Evidence and remaining gates](../validation/SW-swift-engine.md#results).

Proceed with SW1 on Apple silicon. Build the developer pipeline in Swift 6
using system frameworks. Use MPSGraph for attention, linear projections and
convolution. Use small Metal kernels for embedding, Euler updates, unpacking
and decoder operations where fusion bounds the live working set. Exclude
the incorrect MPP convolution. Core ML and Core AI have no established
file-backed BF16 path for this checkpoint.

From SW3b, authenticate all 18 files against the pinned asset catalog.
Store and inference use the same Rust-compatible snapshot receipt under
`model-verification`. The developer option selects its private data root.
Ignore the old per-file spike receipts. Isolate only the tokenizer and
four shards needed by inference.
Reuse private verification receipts only for isolated clones of local APFS
files with matching identity. Keep the receipt directory disjoint from the
resolved snapshot and model cache. Forgery by the owner of the private
receipt directory is outside the threat model. Always hash owned bytes
and other filesystems. Retry a ctime-only change once with fresh isolation
and a full digest. Map unlinked
read-only clones of text and transformer shards, with checked reads into
owned buffers when cloning is unavailable. Bind byte offsets
through shared no-copy Metal buffers and MPSNDArray. Check aliasing and
results on the reference GPU. Copy only active VAE coefficients into
aligned buffers because some start at two-byte alignment. Reuse compiled
graphs with per-layer feeds and retain validated mappings across jobs
in a session. Explicit residency gave no warm-job benefit.

For SW1 the owner chose FP32 residual state, small products and modulation
with BF16 large products, attention and stage boundaries. Small BF16
products already matched rounded FP64 closely. Retaining modulation
results avoids an early rounding. Before the Qwen residual RMS gain correction,
this choice passed the three measured trajectories at 2.9% additional warm 512² denoiser GPU time.

On 2026-12-30, after seeing isolated results, the owner approved a
Swift-specific teacher criterion. The BF16 limits reward MLX-like rounding
even when Swift is closer to FP32. For every case and teacher stage,
Swift must match or beat Rust on mean absolute error, RMSE and cosine
distance against each of Swift32 and MLX32 on identical recorded inputs.
Report all other metrics and old BF16 ratios as diagnostics. Missing or
invalid evidence fails. Exact checks, trajectory bars and Rust limits
stay unchanged. SW1 remains open.

This decision covers Klein development only. Keep the Rust control,
public interfaces and frozen quality bars unchanged. Replacement still
requires SW1 parity, image review and the SW2 time and memory comparison.

On 2026-12-30 the decision owner superseded [ADR 0018](0018-read-only-mcp.md)
for the Swift Engine from 0.7.0. No client uses the MCP server outside its
own acceptance exercise, so Swift omits it. Rust 0.5.x retains the server.
Swift advertises an empty `mcp_tools` array and preserves the published v1
contracts, including the `mcp` feature value. MCP-005 continues to cover
the evidence bundle schemas and fixtures used for Benchmark exports.

On 2026-12-30, after seeing the results, the owner approved the Swift
trajectory criterion for Z-Image, both Qwen-Image models and FLUX 3.
Distance to a rounded reference can reward matching its errors. Z-Image
text failed despite about 1/20 of Rust’s cosine distance to FP32. At every
stage of every case require Swift to match or beat Rust in mean absolute
error, RMSE and cosine distance to the same captured FP32 witness. Report
outliers and channel metrics. Require complete, current-build evidence.
Klein reports this comparison and keeps its frozen trajectory bars.
For Swift this replaces Turbo C and leaves A and B informational. Isolated
Qwen decoder comparisons use the independent FP32 capture and its input
because Rust’s decoder is itself MLX32. Exact checks, Rust limits and
tolerance files stay unchanged.

On 2026-12-31, after seeing the results, the owner approved an exception
only for isolated `decoder/vae_decode` in both Qwen models. All three
calculations use FP32, and splitting a multiply-add changed the verdict
at mean absolute errors around 3e-7. For each of RMSE, cosine distance
and mean absolute error where a mean limit exists, Swift must match or
beat Rust or stay at or below 0.001 of the frozen gate B decoder limit
for that case and metric. Neither model has a frozen mean limit. Report
the ratios to Rust and fractions of the limits. Full-run decode and
final image, other models, Rust limits and tolerance files are unchanged.
