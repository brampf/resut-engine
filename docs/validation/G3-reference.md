# G3 reference artifacts and G3a tolerance proposal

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
separate output path with `reference.py --out artifacts/g3a/replay`.
The following command summarizes the replay in ignored paths.

```sh
build/oracle/bin/python tools/oracle/summarize.py \
  --artifacts artifacts/g3a/replay --fixtures build/g3a-replay-fixtures \
  --tolerances build/g3a-replay-tolerances.toml
diff -r tests/fixtures/reference build/g3a-replay-fixtures
diff -u docs/validation/tolerances.toml build/g3a-replay-tolerances.toml
```

## Verification contract

- Exact checks cover the captured token IDs, attention masks, initial noise,
  shape derivation, model-boundary time values and position IDs where
  exposed, plus scheduler timestep and sigma arrays. Verify dtype, shape
  and data bytes on BF16 replay. BF16 model-boundary time can differ from
  FP32 where the reference casts it before time normalization.
- Model fixtures cover 256 × 256, 320 × 256 and 1024 × 1024.
  Each model records text conditioning, a set of transformer and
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
- The freeze candidate keys each bar by model, case and stage, including
  the sampled denoiser and scheduler step indices. Each metric's proposed
  bar is 1.25 times that case's observed BF16-to-FP32 distance at the
  corresponding stage. All metrics must pass for a gating stage. Z-Image denoiser
  step 8 is informational because its Euler multiplier is zero. Its
  per-case values remain available for diagnosis. The historical two-case
  values remain in `diagnostics.z-image-turbo.denoiser_08.g3_two_case`. Higher-precision
  outputs are end-to-end witness trajectories, so later-stage differences
  include error propagated from earlier stages. A future tensor comparison
  uses the corresponding FP32 tensor as target and enforces the observed
  BF16 boundary dtype before promoting values for metric evaluation.
- Image validity requires finite normalized RGB at the requested dimensions,
  with values in [0,1] and a nonconstant image. Visual review uses the
  prompt and reference image together. The pear case requires a recognizable
  green pear and pale plate. The boat case requires a recognizable red paper
  boat on the water. The pitcher case checks the blue vessel, lemons and
  window lighting. Check geometry, repeated tiling and clipped channels.

| Fixture | Prompt | Seed | Output |
| --- | --- | ---: | --- |
| Pear | A green pear on a white ceramic plate, side view, soft daylight. | 42 | 256 × 256 |
| Boat | A red paper boat on still water, with a reflection and a gray sky. | 8675309 | 320 × 256 |
| Pitcher | A blue ceramic pitcher beside three lemons on a wooden table, with a sunlit window behind. | 20261206 | 1024 × 1024 |

FLUX uses four evaluations, with observations at zero-based steps 0, 2 and
3. Z-Image uses nine, with observations at 0, 4, 7 and 8. The Z-Image
checkpoint at step 8 records the final zero-length scheduler update.
All 24 captured Z-Image velocity signs and Euler updates matched the
stated contract, including an unchanged latent at step 8.

| Model | Checkpoint storage | BF16 reference boundaries |
| --- | --- | --- |
| FLUX | BF16 text encoder, transformer and VAE floating tensors | BF16 conditioning, noise, denoiser output, returned scheduler update and raw decode. Timesteps, sigmas and final normalized RGB are FP32. |
| Z-Image | BF16 text encoder and VAE, FP32 transformer | BF16 transformer parameters cast from the original weights. Conditioning, denoiser output and raw decode are BF16. Noise, scheduler velocity and update, timesteps, sigmas and final normalized RGB are FP32. |

Both FP32 runs use FP32 parameters, including promoted values for tensors
shipped in BF16. They share the BF16 run's realized initial values. Model
execution and all probed compute boundaries run on MPS. Tokenization and
noise generation use the host, and final normalized arrays are copied to it.

The G3a fixture index uses revision 3, records the reference parameter dtypes
and points into ignored `artifacts/g3a/`.
The 1024 × 1024 initial noise stays in those full tensors with its shape,
dtype and digest in Git. The four smaller noise files remain in Git.
The historical G3 tensors and PNGs stay in ignored `artifacts/reference/`. Its
manifest identifies 44 files totaling 98,362,520 bytes, with byte counts
and SHA-256 values for tensors, images, per-run environment and invocation
records, and measurements. The two asset audit files sit alongside that
manifest. The [small fixtures](../../tests/fixtures/reference) contain two
JSON manifests and four serialized noise tensors. Raw transfer, wheel and
research receipts stay under the separate `research/g3/` directory.
The clean-room process governs reviewer access and the approved handoff.
[Session record](../provenance/sessions.md).

## Teacher-forced stage checks

The fixture JSON's `teacher_forced` entries map semantic input names and
the expected output to members of each case's `reference_tensor_file`.
Resolve that path from `artifacts/g3a/`, verify the file SHA-256, then
validate tensor shape, dtype and finiteness. Run each stage with the fixed
recorded boundary tensors in isolation. Use the recorded BF16 reference
output as the comparison target. The end-to-end FP32 witness retains its
separate role in deriving the trajectory bounds.

| Stage | Feed | Compare |
| --- | --- | --- |
| Text-encoder conditioning | Recorded token IDs and tokenizer mask, with implicit monotonically increasing positions and an empty cache. | FLUX's concatenated layers 9, 18 and 27 over all positions. Z-Image's penultimate hidden state selected by its mask. |
| Denoiser at step `i` | Actual pre-call latent and text conditioning, model-facing time and, for FLUX, text and image position IDs. Z-Image stores the single image and caption tensors without their length-one list containers. Use the recorded case's positive-only guidance contract. | Raw prediction at the same step, before Z-Image's cast, negation and frame squeeze. |
| Scheduler at step `i` | Actual solver sample and velocity, recorded time (a length-one tensor encoding the scalar), full timesteps and sigmas, and explicit step index `i`. Seed the step index directly so prior updates are unnecessary. | The corresponding post-update sample. At Z-Image step 8 it equals the input sample. |
| VAE decode | Actual decoder latent after the model-specific layout and normalization transforms. | Raw NCHW decoder output before pixel normalization and layout conversion. |

Teacher-forced numeric limits are `pending-g5` in the tolerance proposal.
G5 derives them from the Engine's measured BF16 deviation at each fixed
boundary. Z-Image denoiser step 8 remains informational.

## FLUX shift boundary

The 1024 × 1024 image yields a 64 × 64 packed grid and 4096 image tokens,
204 below the inclusive 4300-token boundary. The four-step schedule
matched the independent scheduler probe byte-for-byte at 4096.
The probe also tested both sides without running denoising at the
boundary. Its receipt is `research/g3a/shift-probe.log`.

| Packed tokens | Example or probe | Shift |
| ---: | --- | ---: |
| 4096 | 1024 × 1024 | 2.2911798941 |
| 4288 | 1072 × 1024 geometry, schedule only | 2.3074605308 |
| 4300 | Synthetic length, schedule only | 2.3084780705 |
| 4301 | Synthetic length, schedule only | 1.1846969300 |
| 4352 | 1088 × 1024 geometry, schedule only | 1.1933297000 |

## G3a measurements

The primary MPS sweep completed all 18 cases across BF16, BF16 repeat
and FP32 witness. All six BF16 repeat tensor files and PNGs matched the
first BF16 run byte-for-byte. The four large-case images inspected in
BF16 and FP32 show the blue pitcher, three lemons and window lighting.
The [proposed TOML](tolerances.toml) applies a 25% margin to each
case's own stage distances. For example, the FLUX final RGB
maximum channel-relative L₂ bars are about 0.054 for pear and 0.133 for pitcher.
An independent full replay matched all six tracked fixture files, the
proposed TOML, all 18 full tensor files and all 18 PNGs byte-for-byte.

| 1024 × 1024 case | BF16 seconds | BF16 repeat seconds | FP32 witness seconds | Sampled peak MPS driver GB, BF16 / FP32 |
| --- | ---: | ---: | ---: | ---: |
| FLUX | 23.91 | 21.71 | 136.79 | 32.46 / 50.91 |
| Z-Image | 95.79 | 98.16 | 842.08 | 40.23 / 65.42 |

The Z-Image FP32 witness exceeded the 55.66 GB MPS recommended
working-set size at a sampled boundary. It completed on the reference
Mac with CPU fallback disabled. Its independent replay took 151.49 s,
which illustrates the timing variability. These measurements describe the
research oracle. They provide no production admission estimate or
throughput guarantee. The large-case normalized RGB RMSE was 0.0553
for FLUX and 0.1098 for Z-Image. Z-Image's informational terminal
denoiser maximum channel-relative L₂ value with the margin was
0.991411 for pitcher. The historical two-case maximum with the margin
was 0.963877. The captured final scheduler output matched its input
exactly in each run.

`artifacts/g3a/manifest.json` indexes 62 files totaling 689,127,147
bytes. The two tracked case manifests record each teacher-forced
tensor role and bind it to a checksummed full tensor file.

## Historical G3 measurements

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
sampled denoiser and scheduler step. [Proposed tolerance file](tolerances.toml).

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

## Decision: Z-Image reference precision

Use the BF16-cast transformer as the MOD-004 reference. Load the original
pinned FP32 checkpoint tensors and round them once to BF16. Use BF16
parameters for the text encoder and VAE as shipped. The G3a runs verified
the loaded parameter dtypes. Keep the recorded FP32 noise, solver sample,
velocity and schedule, and FP32 rotary phase and rotation arithmetic.
The all-FP32 run remains the matched-noise witness.

At 1024 × 1024 the tested BF16 pipeline peaked at 40.23 GB of sampled MPS
driver allocation. The all-FP32 witness peaked at 65.42 GB against a
55.66 GB recommended working set. The witness also promotes the encoder
and VAE, so these peaks describe the complete profiles. The normalized RGB
RMSE was 0.1098 and the largest channel-relative RGB distance was 0.2226.
Both images contained the blue pitcher, three lemons and window lighting,
with differences in arrangement. The BF16 trajectory and image reproduced
exactly on the reference Mac. Together these results favor BF16 as the baseline
for the default resolution. RUN-004 still requires Engine-side admission
estimates and verification against the configured budget.

The FP32-to-BF16 cast is a measured precision change under OPT-002. It defines
the reference profile for this pinned checkpoint. MOD-005 keeps 8-bit and
4-bit conversion behind validation of that reference and requires its own
quality, numerical and resource evidence.

## Recommendation

Freeze the G3a trajectory proposal for the recorded prompts, resolutions,
step counts and precision profiles after the handoff review and the
decision owner's approval. A qualifying comparison must pass exact checks,
gating numeric checks and visual review together. The teacher-forced limits
remain pending G5 measurements. The Z-Image gates apply to the selected
BF16 reference profile.
[Milestone status](../../PLAN.md).

## Limits

These are three fixed, single-image, text-to-image cases. The evidence applies to
this host, operating-system build, dependency set and pinned model pair.
Captured dtypes describe observable execution boundaries. Kernel-internal
accumulators beyond the tested solver arithmetic are unverified. The
Engine's admission plan and low-level MLX counters are future runtime
verification. Quantized models, editing, batch generation, other hosts,
throughput targets and cross-backend bitwise equality are outside these
measurements.

## Milestone records

Moved verbatim from `PLAN.md` on 2026-12-07 (last full version at commit
`c5b8643`); only heading levels and relative links were adjusted. Requirement
IDs, decisions, candidates and review wording are unchanged.

### G3 — Reference artifacts and proposed thresholds

- **Status:** done (tolerances frozen by the user 2026-12-06) · **Role:** Codex research session ·
  **Branch:** `spike/g3`
- **Outcome:** sanitized, independently runnable reference fixtures for both models and a
  proposed tolerance file, following [the verification strategy](verification-strategy.md).
- **Do:** pin immutable revisions of both model repos; build an isolated Python oracle in
  `tools/oracle/` (venv under `build/`) that runs the pinned independent reference as a
  black box; for a small fixed prompt set record token IDs, serialized noise, timestep/
  sigma schedules, guidance semantics, dtypes, and fingerprints of text-encoder output,
  denoiser output at chosen steps, scheduler update and VAE decode; repeat runs and an
  FP32 witness to measure self-variation and the BF16 baseline. Write sanitized
  functional/mathematical specs per model in `docs/specs/` (no code, no source excerpts).
- **Deliver:** `docs/specs/flux2-klein-4b.md`, `docs/specs/z-image-turbo.md`,
  `tests/fixtures/reference/` (small), full tensors in `artifacts/reference/` with a
  manifest, `docs/validation/tolerances.toml`, `docs/validation/G3-reference.md`.
- **Acceptance:** fixtures regenerate deterministically from the documented command;
  exact stages are identical across repeat runs; specs pass Claude's sanitization review;
  tolerances set to `needs-user` for freezing.
- **Inputs allowed:** model cards, configs, papers, public docs, black-box runs of the
  reference; reading reference source is permitted for this research role only and is
  recorded in `docs/provenance/sessions.md`.
- **Result:** [G3 reference report](G3-reference.md) and
  [proposed tolerances](tolerances.toml), candidate
  `56c889d0f318b6d00049b40c662bfaa58e501f69`. Pure, GPU and model tiers ran
  on the reference Mac. The two BF16 runs per model and the separate BF16
  and FP32 regeneration matched the recorded reference data byte-for-byte.
  The G3 sanitization review approved the candidate, which was merged.
  The tolerance freeze is tracked under G3a.
- **Claude review (2026-12-06), candidate `56c889d` (+ `5ac8f74`):** sanitization **approved**
  for implementation use. Specs are functional/mathematical (no code, no source excerpts);
  `tools/oracle/` is original hook-based observation of the public Diffusers API; source
  reads stayed in `research/g3` and are registered. Reviewer re-verified all 44 entries of
  `artifacts/reference/manifest.json` and the byte-for-byte replay of fixtures and tolerances.
  Findings for the freeze decision and G5:
  1. Bars compare end-to-end trajectories, so mid-pipeline bars are loose (FLUX denoiser
     steps 2–3 ≈ 27% channel-relative). Proposal: add teacher-forced per-stage checks
     (feed the recorded reference inputs to one stage, compare its output) with tighter bars
     derived at G5, alongside these end-to-end bars.
  2. `z-image-turbo.denoiser_08` has zero weight in the final update (bar ≈ 0.96 channel-
     relative); make it informational, not gating.
  3. Coverage is 256×256 and 320×256 only; P0 requests default to 1024×1024. Add one
     1024×1024 case per model before G5 acceptance.
  4. The Z-Image checkpoint stores its transformer in FP32; the original-weight reference
     therefore runs it in FP32 (MOD-004). A BF16 transformer would be a precision change
     with its own validation (MOD-005/OPT-002).
  5. Specs define stage boundaries, schedules and layouts, not block-internal math
     (attention/modulation/norm/MLP and weight-name mapping). A research follow-up must
     deliver block-level specs before G5 implementation.

### G3a — Tolerance amendments before freeze

- **Status:** done (frozen by the user 2026-12-06) · **Role:** Codex research session (same G3 context) ·
  **Branch:** `spike/g3a` (worktree `../worktrees/resut-engine-g3`)
- **Decision (user, 2026-12-06):** freeze with amendments 1–3 from the G3 review.
- **Do:**
  1. Mark `z-image-turbo.denoiser_08` informational (non-gating) in the tolerance file,
     with the reason; keep its numbers.
  2. Add one 1024×1024 case per model to the fixtures (BF16, BF16 repeat, FP32 witness),
     regenerate summaries and bars with the same method, and check FLUX's shift near the
     4300-token boundary at that size.
  3. Define the teacher-forced per-stage check format: which recorded reference input
     feeds each stage (text encoder, one denoiser step, scheduler update, VAE decode) and
     which output it is compared with. Record the inputs needed in the fixtures/artifacts.
     Bars for these checks are set at G5 from the Engine's own measured BF16 deviation;
     state them as `pending-g5` in the file, not invented numbers.
- **Deliver:** updated fixtures, `docs/validation/tolerances.toml` (schema version
  bump if needed), `docs/validation/G3-reference.md`, sessions entry with handoff hashes.
- **Acceptance:** deterministic replay still byte-identical; status `needs-user` for the
  freeze; sanitization rules unchanged.
- **Candidate:** `d606bde860b9ae2db9fc76e59a9ee61ee2e57594`.
  The review revision selects the Z-Image BF16-cast reference and derives
  each proposed trajectory bar from its own model, case and stage.
  Pure regeneration over the two independent MPS sweeps matched the two
  indexes, four noise fixtures and the TOML byte-for-byte. The archived
  sweeps match all 18 tensor and PNG pairs. All 57 gating stage tables,
  three informational stage tables and 18 `pending-g5` entries were checked.
  The tolerance freeze awaits the decision owner.

- **Claude review (2026-12-06), candidate `ce9c36e`:** amendments 1–3 done; re-review of the
  fix pass confirmed per-case bars (e.g. FLUX final image: pear 0.054, boat 0.029, pitcher
  0.133; previously pooled 0.133 for all) and the documented Z-Image precision decision
  (BF16-cast transformer as the MOD-004 reference, all-FP32 run as witness; rationale in
  `G3-reference.md`). Replay byte-identical. Approve; freeze is the user's decision.
