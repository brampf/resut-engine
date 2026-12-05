# G3 reference artifacts and proposed thresholds

Status under [PLAN](../../PLAN.md). The reference concerns MOD-004, NFR-002,
§14.1 and AT-02. The work uses the pinned [FLUX.2 Klein 4B distilled](../specs/flux2-klein-4b.md)
and [Z-Image-Turbo](../specs/z-image-turbo.md) Diffusers releases on the
reference arm64 Mac mini with Apple M5 Pro, 64 GB, macOS 27.2.1 (26B131).

The oracle environment passed its 36-package consistency check. Pure
preflight exercised the exact comparator and the channel-relative metrics.
GPU preflight used the PyTorch 2.10.0 arm64 build
`449b1768410104d3ed79d3bcfe4ba1d65c7f22c0` with MPS fallback disabled.
BF16 and FP32 matmul, complex indexing and multiplication, and the stock
Z-Image Euler scheduler boundary probe completed on MPS. Raw preflight
records are in `research/g3/mps-probe.log` and `oracle-preflight.log`.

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

From the Engine worktree root, provision a Python 3.12.12 virtual environment
and install the package set. For the recorded setup, put the interpreter and
the dependency cache under ignored `build/`.

```sh
mkdir -p build/tmp
export TMPDIR="$PWD/build/tmp"
export UV_CACHE_DIR="$PWD/build/uv-cache"
export UV_PYTHON_INSTALL_DIR="$PWD/build/python"
export UV_PYTHON_BIN_DIR="$PWD/build/bin"
uv venv --python 3.12.12 build/oracle
uv pip sync --python build/oracle/bin/python tools/oracle/requirements.txt
```

With explicit acquisition authorization, fetch the two pinned layouts:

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
Then summarize without modifying the tracked candidate:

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
- The freeze candidate uses a separate maximum per model, stage family
  and metric, across the two reference cases and all recorded steps in that
  family. Each proposed bar is 1.25 times that observed BF16-to-FP32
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

Full tensors and PNGs stay in ignored `artifacts/reference/`, accompanied by
per-run environment and invocation records and a manifest of bytes and SHA-256
values. Raw transfer, wheel and research receipts stay under the separate
`research/g3/` directory. Only the sanitized specs, permitted fixtures and
provenance records are candidates for the clean-room handoff. Candidate
implementation and publication require the applicable G0 reviews and
decision-owner approval.

## Limits

These are small, single-image, text-to-image cases. The evidence applies to
this host, operating-system build, dependency set and pinned model pair.
Kernel-internal accumulator behavior is not inferable from captured tensor
dtypes alone. MPS driver allocation samples at stage boundaries and process
peak RSS describe the oracle, with different meanings and potential overlap.
The Engine's admission plan and low-level MLX counters are future runtime
verification. Quantized models, editing, batch generation, other hosts,
throughput targets and cross-backend bitwise equality are outside these
measurements.
