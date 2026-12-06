# R1 block-level reference and checkpoint coverage

R1 extends the G3a stage contracts under GOV-001/002, MOD-002/004 and
NFR-002. The handoff describes single-image text-to-image execution
for the two immutable checkpoint revisions in the asset manifest.
The [shared block spec](../specs/qwen3-and-vae.md) defines Qwen3 and the
VAE decoder. The two denoiser specs add head layout, rotary pairing,
conditioning, residuals and parameter roles. [FLUX](../specs/flux2-klein-4b.md),
[Z-Image](../specs/z-image-turbo.md), [checkpoint assets](../specs/checkpoint-assets.json).

## Header audit

The audit compared each exact asset/tensor pair, stored dtype and
dimension list against the Safetensors headers. It checked one-to-one
coverage, distinct rows and a role or an explicit use disposition for
every tensor in both pinned bundles. The separate FLUX publisher
export was inspected using two bounded HTTPS byte ranges covering the
length field and header only. Its tensor roles are included as
alternate packaging. The component shards were already in the
authorized Hugging Face cache.

| Bundle | Component-layout tensors | Alternate export tensors | Active | Unused in text-to-image |
| --- | ---: | ---: | ---: | ---: |
| FLUX | 818 | 149 | 609 | 209 |
| Z-Image | 1163 | 0 | 1045 | 118 |

## Fixed-input block observations

The probe starts with the G3a pear tensors. Each component loads on
its own from the pinned cache and uses MPS with CPU fallback disabled.
Qwen inputs come from the captured tokenizer boundary. The FLUX
denoiser uses the first recorded BF16 denoiser call. For Z-Image, the
probe loads the original FP32 transformer and promotes the saved BF16
caption features to FP32 at its boundary. Each VAE takes the recorded
BF16 latent at its decoder boundary. The Z-Image native-precision
denoiser probe covers an isolated step.

The block index identifies each positional or named input, its logical
shape, dtype and tensor digest, and the expected output. Real and
imaginary lanes appear on the final stored axis for logical complex
rotary tensors. The per-component indexed files contain the full
inputs and outputs in ignored `artifacts/r1/`. The Git fixture contains
only the index. [Block fixture index](../../tests/fixtures/r1/block-inputs.json).

The pure tier checked all 2,130 checkpoint rows and every indexed artifact
member. The MPS model tier replayed 17 blocks in isolation. All outputs
matched the corresponding in-component observations byte-for-byte.

| Model | Qwen3 | Denoiser | VAE |
| --- | --- | --- | --- |
| FLUX | Block 0 and taps 8, 17, 26 | First dual and first joint block | Middle attention, first 512-to-256 residual and stage-2 upsampling |
| Z-Image | Block 0 and tap 34 | First image refiner, first caption refiner and first joint block | Middle attention, first 512-to-256 residual and stage-2 upsampling |

Both Qwen conditioning outputs and both raw VAE decodes matched the G3a
case. The FLUX denoiser output matched its first G3a call. The native
Z-Image denoiser produced finite FP32 output. Its pear caption probe
observed 23 Qwen positions and 32 aligned positions, all eligible in
attention. The nine learned alignment placeholders retained sequential
first-axis phases. The six full block artifacts total 211,603,832 bytes.
An independent regeneration matched both local manifests and all six
full block tensor files byte-for-byte.

The following commands require the isolated oracle environment,
the authorized research receipt directory, the pinned cache and
the reproduced G3a artifacts. Run them from the worktree on the
reference arm64 M5 Pro.

```sh
export TMPDIR="$PWD/build/tmp"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTORCH_ENABLE_MPS_FALLBACK=0 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD/tools/oracle"
research_dir=../research/r1
for model in flux2-klein-4b z-image-turbo; do
  build/oracle/bin/python "$research_dir/block_probe.py" "$model" || exit 1
done
build/oracle/bin/python "$research_dir/verify_maps.py" docs/specs
build/oracle/bin/python "$research_dir/assemble_fixture.py"
```

## Recommendation and limits

The research handoff is ready for independent sanitization review.
The teacher-forced numeric limits remain pending G5 measurements.
The outputs characterize the specified stock reference components and
fixed-input cases on the reference host. Optimized MLX kernels,
additional text-to-image shapes and other model variants need their
own validation. [Session record](../provenance/sessions.md).
