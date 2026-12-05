# G3 reference artifacts and proposed thresholds

The reference concerns MOD-004, NFR-002, §14.1 and AT-02. The work uses the
pinned [FLUX.2 Klein 4B distilled](../specs/flux2-klein-4b.md)
and [Z-Image-Turbo](../specs/z-image-turbo.md) Diffusers releases on the
reference arm64 Mac mini with Apple M5 Pro, 64 GB, macOS 27.2.1 (26B131).

The oracle environment passed its 36-package consistency check. Pure
preflight exercised the exact comparator and the channel-relative metrics.
GPU preflight used the PyTorch 2.10.0 arm64 build
`449b1768410104d3ed79d3bcfe4ba1d65c7f22c0` with MPS fallback disabled.
BF16 and FP32 matmul, complex indexing and multiplication, and the stock
Z-Image Euler scheduler boundary probe completed on MPS. Raw preflight
records are in `research/g3/mps-probe.log` and `oracle-preflight.log`.

The two pinned tokenizers reproduced the chat encodings in a component
probe. The pinned FLUX VAE also decoded the rectangular fixture shape on
MPS in both precisions. The independent schedule probe agreed with the
FLUX shift equation at the two fixture sequence lengths and across the
4300-token boundary. The 18 captured FLUX Euler updates agreed bit-for-bit
with the stated model-to-solver arithmetic. [FLUX spec](../specs/flux2-klein-4b.md).

## Acquisition and replay

Hub listing sizes were logged before download, at 20:47:59 UTC on
2026-12-05, in `../research/g3/acquisition.log`. The
full repository sizes and needed Diffusers layout sizes are decimal bytes.

| Pinned repository | Full repository | Files acquired for the oracle |
| --- | ---: | ---: |
| `black-forest-labs/FLUX.2-klein-4B@e7b7dc27f91deacad38e78976d1f2b499d76a294` | 23,740,007,447 | 15,980,131,745 across 18 files |
| `Tongyi-MAI/Z-Image-Turbo@f332072aa78be7aecdf3ee76d5c247082da564a6` | 32,899,667,397 | 32,848,305,533 across 19 files |

The downloads use the normal Hugging Face cache. FLUX's standalone export
duplicates parameters already available in the Diffusers components. Cards,
examples and optional alternative packaging are outside the acquisition
filter. All generation runs read the pinned cache snapshots offline.
The asset audit checked each selected file's size and either the publisher's
LFS SHA-256 or the Hub Git blob ID. The audited file digests and Safetensors
header dtype counts are in `artifacts/reference/flux2-klein-4b-assets.json`
and `artifacts/reference/z-image-turbo-assets.json`. Transfers used Hub
Xet and checksum-verified HTTP ranges for stalled shards. Transfer logs and
the range recovery helper are in `research/g3/`.

From the Engine worktree root, use uv 0.13.13 to provision a Python 3.12.12
virtual environment and install the pinned package set. The recorded setup
keeps the interpreter and dependency cache under ignored `build/`.

```sh
mkdir -p build/tmp
export TMPDIR="$PWD/build/tmp"
export UV_CACHE_DIR="$PWD/build/uv-cache"
export UV_PYTHON_INSTALL_DIR="$PWD/build/python"
export UV_PYTHON_BIN_DIR="$PWD/build/bin"
uv venv --python 3.12.12 build/oracle
uv pip sync --python build/oracle/bin/python tools/oracle/requirements.txt
```

With explicit acquisition authorization, fetch the two pinned layouts.

```sh
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
build/oracle/bin/hf download black-forest-labs/FLUX.2-klein-4B \
  --revision e7b7dc27f91deacad38e78976d1f2b499d76a294 \
  --include model_index.json 'scheduler/*' 'text_encoder/*' 'tokenizer/*' 'transformer/*' 'vae/*'
build/oracle/bin/hf download Tongyi-MAI/Z-Image-Turbo \
  --revision f332072aa78be7aecdf3ee76d5c247082da564a6 \
  --include model_index.json 'scheduler/*' 'text_encoder/*' 'tokenizer/*' 'transformer/*' 'vae/*'
```

Run the model tier from the research context on the reference Mac. Each
case uses a fresh seeded CPU generator, and each precision run starts with
a fresh pipeline process. The FP32 witness receives each BF16 run's exact
realized noise values, promoted to FP32 as needed. This controls the
initial sample even when RNG algorithms choose different sequences by dtype.

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_ENABLE_MPS_FALLBACK=0 TOKENIZERS_PARALLELISM=false
for model in flux2-klein-4b z-image-turbo; do
  for run in bf16 repeat fp32; do
    build/oracle/bin/python tools/oracle/reference.py "$model" "$run" || exit 1
  done
done
build/oracle/bin/python tools/oracle/summarize.py
```

To compare a fresh regeneration with a checked-in candidate, use a
separate output path with `reference.py --out artifacts/reference/replay`.
The following command summarizes the replay in ignored paths.

```sh
build/oracle/bin/python tools/oracle/summarize.py \
  --artifacts artifacts/reference/replay --fixtures build/replay-fixtures \
  --tolerances build/replay-tolerances.toml
diff -r tests/fixtures/reference build/replay-fixtures
diff -u docs/validation/tolerances-proposed.toml build/replay-tolerances.toml
```

## Verification contract

- Exact checks cover the captured token IDs, attention masks, initial noise,
  shape derivation, model-boundary time values and position IDs where
  exposed, plus scheduler timestep and sigma arrays. Verify dtype, shape
  and data bytes on BF16 replay. BF16 model-boundary time can differ from
  FP32 where the reference casts it before time normalization.
- Model fixtures cover a square 256 × 256 case and a 320 × 256 landscape
  case. Each model records text conditioning, a set of transformer and
  scheduler checkpoints, the VAE input and raw output, and a normalized
  final RGB image. Inputs, stage axes, dtypes, shapes, samples, channel
  norms and byte digests are recorded in the fixture JSON. Raw noise is
  little-endian contiguous bytes interpreted with its dtype and shape.
- For a tensor pair, check layout and finiteness before computing metrics.
  Compute maximum absolute error, global RMSE and global cosine distance
  (`1 − cosine`) on FP64 host values. For each channel compute
  `||observed − witness||₂ / max(||witness||₂, 10⁻¹²)` and report its max
  and linear 99th percentile across channels. Channel indices use the
  feature/packed-channel dimension for FLUX and text, the latent channel
  for Z, and RGB for pixel tensors. BF16 repeat metrics use the first
  BF16 output as the target and are recorded independently of witness
  distances.
- The freeze candidate uses a separate maximum per model, stage and
  metric across the two reference cases. Each selected denoiser and
  scheduler step has its own bounds. Each proposed bar is 1.25 times its
  observed BF16-to-FP32
  maximum. All metrics must pass for the applicable stage. Higher-precision
  outputs are end-to-end witness trajectories, so later-stage differences
  include error propagated from earlier stages. A future tensor comparison
  uses the corresponding FP32 tensor as target and enforces the observed
  BF16 boundary dtype before promoting values for metric evaluation.
- Image validity requires finite normalized RGB at the requested dimensions,
  with values in [0,1] and a nonconstant image. Visual review uses the
  prompt and reference image together. The pear case requires a recognizable
  green pear and pale plate, and the boat case requires a recognizable red
  paper boat on the water. Check for gross geometry corruption, repeated
  tiling artifacts, and clipped or missing channels. Numeric metrics and
  visual checks both apply to the two BF16 reference cases.

| Fixture | Prompt | Seed | Output |
| --- | --- | ---: | --- |
| Pear | A green pear on a white ceramic plate, side view, soft daylight. | 42 | 256 × 256 |
| Boat | A red paper boat on still water, with a reflection and a gray sky. | 8675309 | 320 × 256 |

FLUX uses four evaluations, with observations at zero-based steps 0, 2 and
3. Z-Image uses nine, with observations at 0, 4, 7 and 8. The Z-Image
checkpoint at step 8 records the final zero-length scheduler update.
All 24 captured Z-Image velocity signs and Euler updates matched the
stated contract, including an unchanged latent at step 8.

| Model | Checkpoint storage | BF16 reference boundaries |
| --- | --- | --- |
| FLUX | BF16 text encoder, transformer and VAE floating tensors | BF16 conditioning, noise, denoiser output, returned scheduler update and raw decode. Timesteps, sigmas and final normalized RGB are FP32. |
| Z-Image | BF16 text encoder and VAE, FP32 transformer | BF16 conditioning, denoiser output and raw decode. Noise, scheduler velocity and update, timesteps, sigmas and final normalized RGB are FP32. |

Both FP32 runs use FP32 parameters, including promoted values for tensors
shipped in BF16. They share the BF16 run's realized initial values. Model
execution and all probed compute boundaries run on MPS. Tokenization and
noise generation use the host, and final normalized arrays are copied to it.

Full tensors and PNGs stay in ignored `artifacts/reference/`. The primary
manifest identifies 44 files totaling 98,362,520 bytes, with byte counts
and SHA-256 values for tensors, images, per-run environment and invocation
records, and measurements. The two asset audit files sit alongside that
manifest. The [small fixtures](../../tests/fixtures/reference) contain two
JSON manifests and four serialized noise tensors. Raw transfer, wheel and
research receipts stay under the separate `research/g3/` directory.
The clean-room process governs reviewer access and the approved handoff.
[Session record](../provenance/sessions.md).

## Measured results

Pure, GPU and model tiers ran. All four BF16 image and tensor-file pairs
matched byte-for-byte across the two reference processes. The exact
observations also matched the FP32 witness inputs where applicable.
All tensors were finite and all output images had the requested dimensions.
Visual inspection passed for the two subjects and their settings in
both model precisions. The boat shows a reflection in both models.
An independent regeneration in `artifacts/reference/replay/` matched the
six small fixture files, the tolerance TOML, all 12 full tensor files and
all 12 PNGs byte-for-byte.

The table gives the largest BF16-to-FP32 observation in each family
before the 25% margin. The proposal keeps separate bounds for each
sampled denoiser and scheduler step. [Proposed tolerance file](tolerances-proposed.toml).

| Model | Stage family | Max absolute | RMSE | Cosine distance | Max channel relative L2 | P99 channel relative L2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| FLUX | Text conditioning | 135.746 | 0.211378 | 0.00007103 | 0.238005 | 0.194963 |
| FLUX | Denoiser | 3.51735 | 0.160593 | 0.00906103 | 0.223771 | 0.197779 |
| FLUX | Scheduler | 2.81820 | 0.137712 | 0.0112099 | 0.224642 | 0.224377 |
| FLUX | VAE decode | 0.921409 | 0.0528678 | 0.00376393 | 0.0986455 | 0.0983534 |
| FLUX | Final RGB | 0.460704 | 0.0264546 | 0.000582664 | 0.0430725 | 0.0428562 |
| Z-Image | Text conditioning | 249.465 | 1.03813 | 0.00001819 | 0.0518767 | 0.0372347 |
| Z-Image | Denoiser | 4.78388 | 0.554154 | 0.0782316 | 0.771102 | 0.757961 |
| Z-Image | Scheduler | 1.79377 | 0.160007 | 0.00793972 | 0.319352 | 0.307276 |
| Z-Image | VAE decode | 1.72145 | 0.0561533 | 0.00319662 | 0.0920653 | 0.0917330 |
| Z-Image | Final RGB | 0.860725 | 0.0281006 | 0.000633847 | 0.0448705 | 0.0446136 |

Z-Image's largest denoiser channel-relative error was 77.1% at step 8 on
the pear case. That prediction has zero weight in the final Euler update.
The model's observed step-0 maximum was 2.74%. The explicit step bounds
preserve the distinction. The larger pixel maximum errors are local
differences. The largest global RGB RMSE was 0.0265 for FLUX and 0.0281
for Z-Image on the normalized scale. Across the four model/case pairs,
between 0.48% and 1.21% of pixels had any channel differ by more than 0.1.

| Model | Run | Pear / boat seconds | Highest sampled MPS driver allocation, GB | Process peak RSS, GB |
| --- | --- | ---: | ---: | ---: |
| FLUX | BF16 | 9.67 / 4.07 | 18.48 | 1.41 |
| FLUX | BF16 repeat | 3.93 / 3.71 | 18.51 | 1.32 |
| FLUX | FP32 witness | 81.33 / 92.33 | 35.28 | 23.74 |
| Z-Image | BF16 | 30.20 / 6.64 | 22.60 | 8.58 |
| Z-Image | BF16 repeat | 4.74 / 3.95 | 22.61 | 18.79 |
| Z-Image | FP32 witness | 157.40 / 162.26 | 43.69 | 20.73 |

These are synchronized oracle case times with observation overhead and
potential warmup and memory pressure. MPS recommended a working-set size
of 55.66 GB. Each reported row stayed below that value at sampled driver
allocation boundaries. Driver allocations and process RSS have different
counting rules and can overlap.

## Recommendation

Use the case-specific references in the numerical comparison of the matching
BF16 pipelines after Claude's sanitization review and the decision owner's
tolerance freeze. The proposed eligibility is limited to the recorded
prompts, resolutions, step counts, schedules and original-weight execution
paths. A qualifying comparison must pass the exact and numeric stage checks
and visual review together. The tolerance file remains proposed in
[PLAN](../../PLAN.md).

## Limits

These are small, single-image, text-to-image cases. The evidence applies to
this host, operating-system build, dependency set and pinned model pair.
Captured dtypes describe observable execution boundaries. Kernel-internal
accumulators beyond the tested solver arithmetic are unverified. The
Engine's admission plan and low-level MLX counters are future runtime
verification. Quantized models, editing, batch generation, other hosts,
throughput targets and cross-backend bitwise equality are outside these
measurements.
