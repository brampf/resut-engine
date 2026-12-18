# Changelog

## 0.1.0 (unreleased)

- Documented building and using the Engine from source. Removed unreleased
  binary packaging, installation and the two release metadata schemas.
  CI builds all four source variants and verifies their build identities.
- The initial source release supports local text-to-image generation, pinned
  offline model management, durable jobs and PNG export. Observable and
  Research include optional read-only MCP evidence inspection.
- Added the fixture install and recovery journey, standalone local kit,
  dependency and provenance audit, and reference hardware support matrix.
  An independent clean-account run passed, including image generation.

- Recorded G9b's paired instrumentation and saturation runs on the reference
  Mac. Both models met the Standard overhead and collector loss budgets.
  Deliberate physical pressure refusal remains unqualified within the 8 GiB cap.

- Folded repeated denoising observations in diagnostics-enabled Research traces.
  The summaries cover explicit step ranges and retain per-step stage durations.
  The 128-entry limit and observation loss counters still apply.

- Recorded the post-G9d G9b restart. All 72 stress jobs and the disk-full,
  crash and damaged-store trials passed. Research tracing dropped 264 events
  on the first Z-Image job at capacity 128, stopping qualification. The
  bounded pressure ramp stayed at normal pressure.

- Made daemon model residency pressure-aware. The default limits dual
  residency to plans that fit in half of physical memory. The daemon
  releases idle models and rechecks memory pressure before refusing work.
  An explicit memory budget still controls dual residency where it fits.

- Recorded the G9b physical qualification stop after a BF16 model switch
  returned a macOS memory-pressure refusal. The prior job records, stored
  PNG and verified model bundles passed post-stop integrity checks.

- Added an arm64 macOS GitHub Actions workflow for the pure test tier, all four Metal build variants
  and reproducible fixture packaging. Native setup now checks the Xcode
  Metal Toolchain before building. Package provenance includes Xcode, SDK,
  compiler and archive-tool versions.

- Added revision 1 release metadata and publisher pins, an offline Ed25519
  verifier with signed acceptance fixtures, native arm64 fixture packaging,
  and a managed install and rollback contract. CLI, IPC and discovery remain
  compatible at revision 1.

- Implemented the published revision 1 `resut artifact export` command
  and `artifact_export` IPC operation. The daemon verifies PNG integrity
  and publishes atomically to the caller's authorized directory with no
  overwrite.

- Added 4-bit affine conversion for both pinned models and explicit
  `optimized` / `u4` generation when using a 4-bit store. Schema 8 adds
  fixed-input gates and free-running diagnostics. Both models passed
  the independent R3 image review.

- Recorded the user-frozen R3 8-bit ceilings in validation schema 6. The
  Klein boat qualification exceeded the frozen free-running ceilings.
- Added affine 8-bit conversion and explicit generation for both pinned
  models. Schema 7 records the approved numerical regression guards.
  The daemon reports capabilities and admission for the conversion
  installed in its configured store.

- Added `resut-mcp`, a standalone read-only stdio server for completed
  Engine job snapshots and explicitly authorized revision 1 and 2
  evidence bundles. Tools page runs, stages, measurements and verified
  output metadata. Generation remains independent of the server.

- Added revision 1 public CLI and IPC contracts, capability negotiation,
  job and model lifecycle contracts, and the portable external evidence
  bundle format. The schemas and labelled conformance fixtures can be used
  independently of the Engine.
- Added offline `resut model list`, `inspect`, `import`, `convert` and
  `remove` for the pinned FLUX.2 Klein 4B bundle, with verified originals,
  deterministic MLX-loadable Safetensors and atomic publication.
- Added strict JSON object decoding with nested duplicate-member rejection.
- Added the internal Rust/MLX BF16 pipeline for the pinned FLUX.2 Klein 4B
  conversion and fixture runners for exact, teacher-forced and trajectory
  checks. See [verification results](docs/validation/RESULTS.md) for status.
- Added the local `resutd` execution path for FLUX.2 Klein 4B, including
  bounded FIFO admission, model residency, managed PNGs, durable jobs
  and the public generation and job commands.
- Added offline Z-Image-Turbo import and conversion in the shared model
  store. The reference conversion records tensor dtypes and rounds the
  original FP32 transformer to BF16.
- Added the internal Z-Image-Turbo BF16 pipeline and its G3a numerical
  acceptance runner. Both model pipelines share MLX primitives, Qwen3
  blocks and VAE decoder blocks.
- Served both pinned BF16 models through one local daemon. Generation
  requests select the model revision, and the daemon budgets combined
  residency or unloads the other model before allocation. Job results
  include the residency plan and current and peak allocator counters.
- Added APFS copy-on-write imports with byte-copy fallback, retaining the
  store's SHA-256 checks and private sealed originals. Offline discovery
  reuses verification receipts and supports an explicit `--rehash`.
- Added evidence bundle revision 2 with Engine and external producer
  identities. Revision 1 remains supported. Both revisions have schemas
  and conformance fixtures.
- Added a connection-owned measurement lease with a TTL, visible in
  daemon status, and the idle maintenance lease for activation clients.
  Jobs can run while a measurement lease is held.
- Added `admissible_max_square` to live model capabilities, computed
  by the memory admission planner.
- Added a reference Mac measurement procedure for BF16 generation through
  the CLI, including daemon lifetime peak footprint and job MLX counters.
- Mapped the sealed FLUX.2 Klein BF16 text-encoder weights read-only to reduce
  daemon physical footprint while preserving full admission accounting.
  Reduced the shared allocator cache allowance to 384 MiB.
- Added Minimal, Standard (default), Observable and Research build variants.
  The existing build identity reports their compiled collector features.
  Successful sampled jobs carry bounded stage telemetry, host profiling
  and opt-in diagnostic summaries in the existing measurement array.
