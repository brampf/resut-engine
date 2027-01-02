# Changelog

## 0.7.2 (January 2027)

[Release notes](docs/validation/0.7.2-release-notes.md) · Source only.

- **More accurate:** FLUX.2 klein and Qwen-Image-2.1 Turbo now read the prompt in 32 bits. This costs 0.5 to 0.7 seconds per picture
  with FLUX.2 klein and 0.3 to 0.4 with Turbo. The same seed gives a slightly different picture than in 0.7.1.
- **More accurate at no cost:** FLUX.2 klein uses the exact time of each step and no longer rounds the picture between steps.
  Together, its average error in finished pictures falls to about a quarter. [Results](docs/accuracy.md#what-came-out)
- FLUX.2 klein reserves at least 2.5 GiB of workspace, because reading the prompt now needs more memory. Only pictures below about 418 × 418
  are affected.
- The accuracy check now decides for all five models, no longer only for FLUX.2 klein: at every recorded point, the Engine
  must be at least as close to the exact result as the usual 16-bit program.
- `swift/Tests/accuracy.sh` checks all models with one command, runs every stage alone as well, and flags any stage that loses more than
  0.5 bits against the last release. [Commands](docs/accuracy.md#check-it-yourself)
- 30 more test pictures. With 0.7.1, FLUX.2 klein fails one of them. That is fixed by the changes above.

## 0.7.1 (January 2027)

[Release notes](docs/validation/0.7.1-release-notes.md) · Source only.

- `capabilities` now reports the largest size that fits in memory for models you have not downloaded, too. Until now it
  reported 0 for them.
- New command `resut prompt count`: how many tokens a description uses and how many the model allows.
- FLUX.2 klein and Z-Image tell you when a description was too long and its end was ignored: as a `Warning:` on the
  command line and as `prompt_truncated` in the JSON result. The pictures are unchanged.
- A generation request with an unknown revision now returns `incompatible_version` (exit code 3) and lists the
  supported revisions. Until now it returned `invalid_input` (exit code 2).
- Two more accuracy checks: the noise that FLUX.2 klein and Z-Image make from a seed, and
  `resut-dev verify --stage isolated` for the single stages of FLUX.2 klein. All of them pass.
- The Engine now also builds from the source archive on the release page. Until now it needed a Git clone.

## 0.7.0 (January 2027)

[Release notes](docs/validation/0.7.0-release-notes.md) · Source only.

- Clarify picture deletion, prompt limits, first-picture timings, memory estimates, command output and accuracy checks.
- Rewrite decisions, checks, requirements and agent instructions for the Swift Engine. Records of the Rust
  versions moved to the [archive tag](https://github.com/brampf/resut-engine/tree/swift-migration-evidence).
- Describe [how Resut was made](docs/development-process.md).
- Make CPU service tests independent of host memory and allow more time for synchronization on slow runners.
- Replace the Rust runtime with a source-built Swift package using Metal
  and MPSGraph. Ship the CLI and daemon. The MCP server remains available
  in Rust 0.5.x only. Published schemas and evidence exports are retained.
  The legacy `cargo_lock_sha256` build field now hashes `Package.swift`.
  [Build and install](docs/install.md#build)
- On the reference M5 Pro at 1024², median warm times against 0.5.1 went
  from 10.3 to 9.0 s for FLUX.2 Klein, 26.7 to 23.4 s for Z-Image-Turbo,
  36.0 to 30.1 s for Qwen-Image-2.1-Turbo, 56.2 to 51.6 s for FLUX 3 Image
  Klein and 152 to 135 s for the 40-step Qwen-Image-2.1. The first
  512² Turbo image after a start is slower, 12.7 s against 10.5 s.
  [Final comparison](docs/validation/SW-swift-engine.md#sw7--final-comparison-with-rust-051-2026-12-31)
- Render FLUX 3 images above 1920×1088 with nearly exact split products.
  2560×1440 went from 662 to 484 s. Rust used exact products there.
- In single 1024² runs (base Qwen 512²), peak system memory was lower than
  0.5.1 for Z-Image-Turbo and FLUX 3, about 1 GB higher for FLUX.2 Klein
  and 3 to 6 GB higher for both Qwen models. Reported process
  footprint omits mapped weights and cannot be compared with 0.5.x.
- Images can differ from 0.5.1 in detail and background composition for
  the same seed.
- Add a logo and an illustrated README. Installation, use, models,
  architecture, performance, accuracy and limits now have
  [pages of their own](docs/README.md).

## 0.5.1 (2026-12-30)

[Release notes](https://github.com/brampf/resut-engine/blob/swift-migration-evidence/docs/validation/0.5.1-release-notes.md) · Source only.

- Speed up Z-Image-Turbo by skipping the terminal zero-length Euler step.
  The default schedule still reports nine steps and runs eight evaluations.
- Recover from delayed APFS ctime updates during Hugging Face weight
  loading by rechecking the affected shard against its catalog digest.
- Qualify Qwen-Image-2.1-Turbo against an independent reference using
  FP32 trajectory and isolated BF16 stage checks.

## 0.5.0 (2026-12-29)

[Release notes](https://github.com/brampf/resut-engine/blob/swift-migration-evidence/docs/validation/0.5.0-release-notes.md) · Source only.

- **Breaking CLI change.** Remove 8-bit and 4-bit conversion and generation.
  Existing private versions are listed as retired and can be removed by
  precision. Use BF16 for download, conversion and generation.
- Recommend [Qwen-Image-2.1-Turbo](docs/models.md#qwen-image-21) for Qwen
  generation. It uses eight fixed steps and runs from the pinned Hub cache.
  The 40-step base model remains available. Both are for research and
  evaluation use only.
- Read Qwen and FLUX 3 weights directly into MLX memory by stage. Four
  consecutive 1024×1024 Turbo jobs took 35.7–37.1 s on the reference Mac.
  [P7 validation](https://github.com/brampf/resut-engine/blob/swift-migration-evidence/docs/validation/P7-repeat-jobs.md#final-gpu-review)
- Accelerate FLUX 3 FP32 products through 2,088,960 pixels (1920×1088).
  Larger images use exact FP32 products. [P6 validation](https://github.com/brampf/resut-engine/blob/swift-migration-evidence/docs/validation/P6-flux3-accelerated.md)
- Fuse BF16 denoiser operations for FLUX.2 Klein, Z-Image-Turbo and Qwen
  base. All compared PNGs matched 0.4.0 byte for byte.
  [P5 validation](https://github.com/brampf/resut-engine/blob/swift-migration-evidence/docs/validation/P5-fused-denoisers.md)

## 0.4.0 (2026-12-29)

[Release notes](https://github.com/brampf/resut-engine/blob/swift-migration-evidence/docs/validation/0.4.0-release-notes.md) · Source only.

- Add [Qwen-Image-2.1](docs/models.md#qwen-image-21) under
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
- Complete [eight CLI sizes and the 8,191-token capacity check](https://github.com/brampf/resut-engine/blob/swift-migration-evidence/docs/validation/Q4-qwen-image-qualification.md).
  Two qualification images missed prompt requirements for instrument
  count and cycling direction. Switching, cancellation and recovery passed.
  Regression PNGs for the three earlier models matched 0.3.0 byte for byte.
- Enforce the [frozen Qwen trajectory tolerances](docs/validation/tolerances-qwen.toml).
  In the [five reference cases](https://github.com/brampf/resut-engine/blob/swift-migration-evidence/docs/validation/0.4.0-release-notes.md#verification-time-and-memory),
  1 of 325 comparisons exceeded its ceiling. The user accepted the pitcher
  step-zero cosine distance as a documented exception. The ceiling is unchanged.

## 0.3.0 (2026-12-29)

[Release notes](https://github.com/brampf/resut-engine/blob/swift-migration-evidence/docs/validation/0.3.0-release-notes.md) · Source only.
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
  directly. See [FLUX 3 setup](docs/models.md#flux-3-image-klein).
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
  length. See [times and memory](https://github.com/brampf/resut-engine/blob/swift-migration-evidence/docs/validation/N5-flux3-sizes.md).

### Models and clients

- Offline and live model listings use the same catalog and page order.
  Switch between all three models in one daemon. Unsupported precision
  requests fail before acquisition or queueing.
- Use a matching CLI and daemon. Refresh [revision 1 schemas](https://github.com/brampf/resut-engine/blob/swift-migration-evidence/docs/adr/0004-compatibility.md#n4-long-prompts-before-first-publication)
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
  [P4 results and timing caveat](https://github.com/brampf/resut-engine/blob/swift-migration-evidence/docs/validation/P4-qhd.md).
- Known limitation: Z-Image images deteriorate towards the right or bottom
  edge at QHD, as they do in the original implementation.
  [Reference comparison](https://github.com/brampf/resut-engine/blob/swift-migration-evidence/docs/validation/P4-qhd.md#reference-comparison-at-qhd).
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
[validation records](https://github.com/brampf/resut-engine/blob/swift-migration-evidence/docs/validation/RESULTS.md).
