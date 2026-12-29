# Changelog

## Unreleased

- Load Qwen and FLUX 3 stages directly into MLX memory. On the reference
  Mac, four consecutive Turbo jobs at 1024×1024 took 35.7–37.1 s. The
  mapped loader took about 40 s on the first run, with a 52.6 s median
  on later jobs. Turbo took 174.1 s at 2048×2048. All reviewed PNGs
  matched the mapped loader byte for byte.
  [P7 validation](docs/validation/P7-repeat-jobs.md#final-gpu-review)

- Add Qwen-Image-2.1-Turbo as the recommended Qwen model. It uses eight
  fixed steps and runs directly from the pinned Hugging Face snapshot.
  Its BF16 decoder weights widen to FP32. The 40-step base model remains
  available. Both pins are for research and evaluation use only. Cold
  Turbo runs took 39.9 s and 40.3 s at 1024×1024 and 183.1 s at 2048×2048
  with the mapped loader on the reference Mac.
  [T1 validation](docs/validation/T1-qwen-turbo.md#measured-gpu-results)

- Serve full pinned models. Remove `model convert --q8`, `--q4` and
  `--precision u8|u4` for download and conversion. Retired private versions
  remain visible with their size in capabilities, list and inspect.
  Remove them by exact precision. Existing revision 1 documents remain
  readable.

- Use accelerated FP32 products for FLUX 3 Image Klein up to 2,088,960
  pixels (1920×1088) at any aspect ratio. Larger images use exact FP32
  products after one of three comparisons at 2560×1440 lost a fine detail
  with acceleration. [ADR 0034](docs/adr/0034-flux3-accelerated-products.md)
- Fuse BF16 SwiGLU and pair rotation in FLUX.2 Klein, Z-Image-Turbo
  and Qwen-Image-2.1. On the reference Mac, [QHD jobs](docs/validation/P5-fused-denoisers.md)
  took 4.5%, 6.9% and 6.6% less time respectively. All compared
  PNGs matched 0.4.0 byte for byte.

## 0.4.0 (2026-12-29)

[Release notes](docs/validation/0.4.0-release-notes.md) · Source only.

- Add [Qwen-Image-2.1](README.md#qwen-image-21) under
  the Qwen Research License Agreement for **research and evaluation use only**.
  The Engine ships no weights and never downloads Qwen. Download the
  full pinned revision with the Hugging Face client for direct cache use.
- Use 40 fixed steps, BF16 language and denoising, FP32 decoding and RGB
  output. Omit guidance. As with FLUX 3, clients may omit the step count
  or send the exact fixed value.
- Accept 256–2560 pixels per side in multiples of 32 up to 4,194,304
  pixels and up to 8,191 retained tokens. Refuse invalid sizes and long
  prompts without silently changing them. Earlier models keep 16-pixel alignment.
- Add an optional license notice to model summaries and capabilities.
  Strict clients should [refresh five revision 1 schemas](schemas/README.md#model-readiness-and-ownership).
- Complete [eight CLI sizes and the 8,191-token capacity check](docs/validation/Q4-qwen-image-qualification.md).
  Two qualification images missed prompt requirements for instrument
  count and cycling direction. Switching, cancellation and recovery passed.
  Regression PNGs for the three earlier models matched 0.3.0 byte for byte.
- Enforce the [frozen Qwen trajectory tolerances](docs/validation/tolerances-qwen.toml).
  In the [five reference cases](docs/validation/0.4.0-release-notes.md#verification-time-and-memory),
  1 of 325 comparisons exceeded its ceiling. The user accepted the pitcher
  step-zero cosine distance as a documented exception. The ceiling is unchanged.

## 0.3.0 (2026-12-29)

[Release notes](docs/validation/0.3.0-release-notes.md) · Source only.
This is the first tagged version.

### Models from the Hugging Face cache

- Generate directly from a verified Hugging Face snapshot of any supported
  pin. The daemon detects additions and removals. Existing Engine conversions
  keep precedence. FLUX 3 remains local-only.
- Explicit downloads for FLUX.2 and Z-Image publish verified blobs and
  snapshot links in the shared cache. Create optional U8 and U4 conversions
  without importing another copy. Removal affects only Engine files.
- Refresh the [revision 1 model contracts](schemas/README.md#model-management)
  for per-precision source and separate private and shared byte counts.

### FLUX 3 Image Klein

- Generate images with a third model in the same CLI and daemon.
  Accept the publisher's terms and download the gated snapshot yourself.
  The Engine uses a complete pinned snapshot in the Hugging Face cache
  directly. See [FLUX 3 setup](README.md#flux-3-image-klein).
- Use the `reference` profile with 16 fixed steps and no guidance.
  Text and transformer weights are stored in BF16. The Engine computes
  in FP32 and uses an FP32 decoder. Only the low 32 seed bits affect
  the image. FLUX 3 has no 8-bit or 4-bit profile.
- Describe the full scene in up to 8,192 rendered tokens, including
  chat delimiters. Longer prompts are refused before weights load.
  Short prompts give weaker results and even long scenes can lose details.
- Choose sides from 256 to 2560 in multiples of 16, up to 4,194,304
  pixels. Both QHD orientations and 2048² fit the reference Mac's
  default 48 GiB budget. Admission accounts for area and padded prompt
  length. See [times and memory](docs/validation/N5-flux3-sizes.md).

### Models and clients

- Offline and live model listings use the same catalog and page order.
  Switch between all three models in one daemon. Unsupported precision
  requests fail before acquisition or queueing.
- Use a matching CLI and daemon. Refresh [revision 1 schemas](docs/adr/0004-compatibility.md#n4-long-prompts-before-first-publication)
  for the optional `max_prompt_tokens` field and longer requests and
  snapshots. Frame byte limits still apply. FLUX.2 and Z-Image keep
  their limit of 16,384 Unicode scalars.
- The Engine selects full-precision MLX products at startup. FLUX.2
  and Z-Image retained byte-identical PNGs in the BF16, 8-bit and
  4-bit compatibility checks.

## 0.1.0

This development version was never published separately. Its features
are included in 0.3.0.

### Generation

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
