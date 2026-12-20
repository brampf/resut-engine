# Changelog

## 0.1.0 (unreleased)

First source release. Build it from a Git clone of the tag; there are no binaries.

### Generation

- FLUX 3 Image Klein is available for review with local import and
  FP32 inference from BF16 text and transformer weights. The decoder
  uses FP32 weights. All 260 [frozen comparisons](docs/validation/N4-flux3-inference.md)
  passed. The 16-step profile accepts up to 8,192 rendered tokens
  and charges the padded length. The Engine refuses longer requests
  without truncation.
- FLUX 3 now accepts all aligned sizes advertised by discovery, replacing
  its seven fixed pairs. All three profiles accept sides from 256 to
  2560 in steps of 16, up to 4,194,304 pixels. Check `max_image_area`
  and the side ranges. FLUX 3 admission accounts for image area and
  padded prompt length under the existing budget. [N5 evidence and limits](docs/validation/N5-flux3-sizes.md).
- Refresh the [unpublished revision 1 schemas](docs/adr/0004-compatibility.md#n4-long-prompts-before-first-publication)
  and use matching CLI and daemon builds. Discovery adds the optional
  `max_prompt_tokens` field. The request type and snapshots allow
  longer prompts within the existing byte limits. FLUX.2 and Z-Image
  retain the 16,384-scalar bound.
- The Engine selects full-precision MLX products at startup. FLUX.2
  and Z-Image retained byte-identical PNGs in the BF16, 8-bit and
  4-bit compatibility checks.
- FLUX.2 and Z-Image generated QHD in BF16 in landscape and portrait on the reference
  Mac at the default budget. The decoder releases large temporaries earlier.
  [P4 results and timing caveat](docs/validation/P4-qhd.md).
- Known limitation: Z-Image images deteriorate towards the right or bottom
  edge at QHD, as they do in the original implementation.
  [Reference comparison](docs/validation/P4-qhd.md#reference-comparison-at-qhd).
- FLUX.2 and Z-Image side limits reach 2560 with a 4,194,304-pixel area cap. Capabilities
  report optional `max_image_area`. Refresh strict revision 1 capabilities
  and server-hello schema copies before connecting to the new daemon.
- Local text-to-image generation on Apple Silicon with FLUX.2 Klein 4B and
  Z-Image-Turbo in BF16, deterministic for the same build, model conversion and request.
- Explicit 8-bit (`u8`) and 4-bit (`u4`) generation alongside BF16 in the same store.
- A per-user daemon, `resutd`, with a bounded first-in, first-out queue, live job
  events, cancellation, durable job records and recovery after a crash.
- Memory admission before allocation, an optional explicit budget, and model residency
  that responds to macOS memory pressure.
- Verified PNGs, with `resut artifact export` publishing them atomically to a chosen
  directory without overwriting.

### Models

- Offline `resut model list`, `inspect`, `import`, `convert` and `remove` for the pinned
  model snapshots. Originals are verified by SHA-256 and use APFS clones where possible.
- Explicit `resut model download` with an offline plan, read-only Hugging Face cache reuse,
  resumable HTTPS transfers and pinned digest verification. The daemon remains offline.
- `resut model download --offline` installs from verified local assets and
  reports when a transfer would be required.
- Model operation JSONL progress and cancellation, per-precision size and capability
  reporting, and removal of selected conversions, originals or staged data.

### Interfaces

- Revision 1 CLI, IPC and discovery contracts with schemas and conformance fixtures.
- Evidence bundles in revisions 1 and 2, measurement and maintenance leases.
- `resut-mcp`, an optional read-only MCP server for completed jobs and evidence, in the
  Observable and Research builds.

### Builds

- Minimal, Standard (default), Observable and Research variants. `resut --version --json`
  reports the commit, variant, features and its own binary digest.

### Known limits

- Verified on an M5 Pro with 64 GB and macOS 27.3 only.
- Refusal under deliberate physical memory pressure is not qualified.

The development history before this release is in [PLAN.md](PLAN.md) and the
[validation records](docs/validation/RESULTS.md).
