# Changelog

## Unreleased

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
