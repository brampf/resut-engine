# Q1 · Qwen-Image-2.1 reference

**CPU research candidate, 2026-12-20.** No trained inference or GPU run. Sanitization, model measurements, image review and owner decisions remain open. No tolerances proposed numerically or frozen. [Functional contract](../specs/qwen-image-2.1.md) · [cache inventory](../specs/qwen-image-2.1-assets.json) · [tensor roles](../specs/qwen-image-2.1-tensor-roles.tsv) · [inputs](../../tests/fixtures/reference/qwen-image-2.1-inputs.json) · [rights](../provenance/license-inventory.md#q1--qwen-image-21).

## Scope and pins

This extends [G3a](G3-reference.md) and [N1](N1-flux3-reference.md) for a fourth model, targeting MOD-004, RUN-007, NFR-002, §14.1 and AT-02. Use only `Qwen/Qwen-Image-2.1@d26bb61231c349cf6b7896fa83353113880e1ba3`. One prompt per invocation, 40 updates, true CFG 1, no negative branch, default prefix cache, direct BF16 noise, BF16 language and denoiser, original FP32 VAE. This preserves decoder precision even though a blanket BF16 load in the publisher example could lower it. The witness widens the same trained weights. No compilation, editing, rewrites, model substitution or MPS fallback.

| Case | Seed | W × H | Rendered / retained text | Image tokens |
| --- | ---: | --- | ---: | ---: |
| pear | 42 | 256 × 256 | 37 / 23 | 256 |
| boat | 8675309 | 320 × 256 | 38 / 24 | 320 |
| pitcher | 20261206 | 1024 × 1024 | 42 / 28 | 4096 |
| repairs | 8675309 | 1024 × 1024 | 177 / 163 | 4096 |
| native | 20261206 | 2048 × 2048 | 42 / 28 | 16384 |

The first three are the exact G3a inputs. Repairs is project caption N0 C6 with the N1 seed. Native repeats the pitcher request at the published square size to isolate the size choice. Changing shape changes the realized noise. Earlier image comparisons used another runtime and supply no numerical evidence here.

The [oracle](../../tools/oracle/qwen_image_21.py) and [52-wheel lock](../../tools/oracle/requirements-q1.txt) are separate research tooling. CPython 3.12.16 on arm64 macOS 27.3, Diffusers 0.43.0, Transformers 5.27.1, PyTorch 2.10.0 build 2 (`449b1768410104d3ed79d3bcfe4ba1d65c7f22c0`), torchvision 0.25.0, Accelerate 1.16.0, Tokenizers 0.23.3, Safetensors 0.8.0, NumPy 2.5.5. Wheel hashes, names and archive sizes are in the lock, totaling 140,346,662 bytes. Reused the N1 cache, uv 0.14.0 (14,868,923-byte wheel) and CPython 3.12.16+20261215 (22,754,654-byte archive per N1). Offline install. No new weights or software downloads. Public Hub metadata for the base and PE pins, PE license and card totaled 33,962 bytes (9,126 + 12,004 + 7,831 + 5,001). Research cache and environment together occupied under 2 GiB at preflight.

## CPU preparation

Run in a research context from the worktree root. The prepared environment starts at the second group. For a fresh install use the pinned interpreter and uv, setting Q1_CACHE to a research-only dependency cache. A populated cache also permits `--offline` on all three uv commands.

```sh
export UV_CACHE_DIR="${Q1_CACHE:?set a research-only cache}"
export UV_PYTHON_INSTALL_DIR="$PWD/build/oracle-q1/python"
export UV_PYTHON_BIN_DIR="$PWD/build/oracle-q1/bin"
uv venv --python 3.12.16 build/oracle-q1/env
uv pip sync --python build/oracle-q1/env/bin/python --only-binary :all: --require-hashes tools/oracle/requirements-q1.txt
uv pip check --python build/oracle-q1/env/bin/python
```

```sh
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTORCH_ENABLE_MPS_FALLBACK=0 TOKENIZERS_PARALLELISM=false
P=build/oracle-q1/env/bin/python
Q=tools/oracle/qwen_image_21.py
"$P" "$Q" verify
"$P" "$Q" self-test
```

The script selects the pinned snapshot under the normal Hub cache, disables implicit credentials and points token lookup at an unused path. Missing files fail verification. It never requests access or downloads models. `verify` streams file hashes and regenerates all three deterministic input files in ignored `build/q1-inputs/`. It uses the actual processor, scheduler and pipeline with a zero-velocity observer. `self-test` creates fresh miniature weights and captures in ignored `build/q1-test-*`. It never loads trained parameters.

The input JSON contains literal requests, unbatched ID, validity and absolute-position arrays, retained lengths, per-case FP32 timesteps and sigmas, BF16 model times represented as numbers and two SHA-256 digests per case. Position bytes are little-endian contiguous int64 [T+S,3] in text then image order. Noise is little-endian contiguous BF16 [1,S,64]. The [pear](../../tests/fixtures/reference/qwen-image-2.1-pear.bf16) and [boat](../../tests/fixtures/reference/qwen-image-2.1-boat.bf16) binaries contain the latter directly. Other draws regenerate from the recorded seeds. These inputs derive from project text, public tokenization and seeded noise. Keep weights, trained outputs and raw observations out of Git. Review fixture rights before distribution.

## Completed checks

- The isolated hash-pinned sync and package consistency check passed. The [Hub listing](https://huggingface.co/api/models/Qwen/Qwen-Image-2.1/revision/d26bb61231c349cf6b7896fa83353113880e1ba3?blobs=true) matched all 27 cached files by byte count and Git blob or LFS identity. Each file was independently hashed. The only other upstream path is a promotional image. The eight large-file snapshot names match LFS identities even where a second shared-cache link has another name.
- Both weight indexes agree with names, shard placement and payload totals. Seven Safetensors headers have contiguous shape-sized ranges ending at EOF. Rereading the headers matched 1,285 unique table entries, shapes, dtypes, use flags and populated roles. Empty-parameter model skeletons built from the three configs matched **every** state name and shape (750 language/vision, 297 transformer, 238 VAE). No trained network was materialized.
- Independent literal rendering plus the bundled low-level tokenizer matched processor IDs and masks. Extra probes covered empty and space input, whitespace, Unicode, reserved tokens and a 9,231-token rendering without truncation. Image and video placeholder literals without media failed. The system-only count was 14. Coordinate-labelled library tables matched every independently enumerated signed rotary coordinate. Boundary probes confirmed aliasing at retained 8192 and 9215 and rejection at 9216. These probes ran without long-context inference.
- Independent scalar FP32 arithmetic matched all 41 sigmas and 40 times for each case. BF16 model inputs, slot masks and packed BF16 samples matched exactly. An additional 2560 × 1632 grid matched, and 272 × 288 floored to 256 × 288. Counts 2, 8 and 50 gave finite schedules. One step produced NaN. All three fixture files regenerated byte-for-byte.
- The miniature suite uses 36 small language blocks, two denoiser blocks with 128-wide heads, 64 latent features and all five decoder stages. It runs boat and repairs at 64 × 32 through primary, repeat and witness. All six captures had 53 entries and 13 numeric stages. Every repeat distance was zero. All 30 sampled Euler updates matched independent arithmetic including BF16 rounding of the left-hand scalar multiplier. The reverse operand order changed some CPU results.
- Ordinary miniature loaders and direct pipeline execution confirmed pre-terminal-RMS text selection and exact staged embeddings. On fixed inputs the ordinary and bounded decodes matched exactly. The largest observed absolute prediction difference against uncached full attention was zero in BF16 and 3.5762786865234375 × 10⁻⁷ in FP32. Final RGB differences against the ordinary pipeline were zero in BF16 and at most 2.086162567138672 × 10⁻⁶ in FP32. Query partitioning and cached versus full evaluation can change rounding. Miniature test assertions are regression checks only.
- Research-side probes independently verified the four stage shortcut channel mappings with labelled inputs and both padded and unpadded convolution strips against full convolutions. Mutations of token IDs, model time, sigma, joint position, prediction, update, VAE input and RGB were rejected for each miniature capture. No GPU or trained numerical comparison has run.

## Staging and costs

Run one case at a time. For each pass and case the supervisor starts a fresh trajectory process, waits for exit, then starts a fresh CPU decoder. This releases shape-specific Metal resources before decode and before another case. The intermediate tensor file stays in the evidence directory. Execution is deterministic-mode PyTorch with eight host threads on model runs and one in the miniature test.

- Build model skeletons without materializing unused weights. Load the token table and final norm, stage each of the 36 language blocks just for its forward call and release it after synchronization. No visual tower or logits weights. The pipeline selects pre-norm features. Drop the language model and release cached allocations before loading the transformer.
- BF16 keeps 13.25 GiB of transformer weights resident. Whole FP32 weights alone would take 26.51 GiB before working memory. Keep only the small boundary maps plus one promoted block at a time for the witness. Each block has 218,104,064 elements, about 0.81 GiB promoted. This reads **558,346,403,840 logical BF16 block bytes per case** across 40 forwards, about 2.79 TB over five cases. Physical reads depend on file caching. No promoted weight copy is written to disk. Synchronization and promotion recur 1,280 times per case.
- Use default prefix caching. Run the installed complex rotary operations on CPU with explicit transfers in both profiles. Other denoiser math stays on MPS. Split unmasked SDPA into at most 256 query rows with the complete key/value sequence. A dense 32-head FP32 native image score array would exceed 32 GiB. One score slice is about 0.50 GiB. These sizes exclude workspace. Repeated dispatch and transfers cost time. Text's causal attention remains intact.
- Decode separately in FP32 on CPU. A single native 288-channel full-resolution map takes 4.5 GiB. Avoid accumulating feature history for nonexistent future frames. Keep full spatial context, applying the installed convolutions in 32-output-row bands with exact one-pixel halos for 3 × 3 filters. This bounds matrix expansion without independent image tiles, seams or blending. Spatial attention also slices queries. The largest CPU operations and MPS kernel coverage remain untested at full scale.
- Each trajectory sets a 32 GiB MPS allocator limit. Workers poll peak RSS every 0.1 s and abort at 44 GiB. Stage samples stop at 48 GiB for RSS or a Metal reading. Audit **each worker's** peak physical footprint with the emitted time reports. Driver memory and RSS overlap. Sampling and allocator caps cannot guarantee physical peak. Require an observed peak **below 48 GiB** throughout, with no missing reports. Stop and investigate failure, memory pressure or nonfinite values. Do not raise the cap or change precision to obtain a pass.

## Follow-up commands and planning estimates

Use the M5 Pro, 64 GB reference Mac with the GPU lock, a fresh output directory and private research logs. Run the CPU group first. Keep the same environment, worktree bytes and output root across all commands. Preserve failures and use a new root for another attempt. The model commands repeat verification before any workers. The parent and its sequential workers emit separate time reports. The log directory must be outside Git.

```sh
set -e
OUT=artifacts/q1-attempt1
LOG="${Q1_LOG:?set a fresh research log directory}"
mkdir -p "$LOG"
lockf -k "${RESUT_GPU_LOCK:?set the project GPU lock}" /usr/bin/time -l "$P" "$Q" bf16 --out "$OUT" >"$LOG/bf16.log" 2>&1
lockf -k "$RESUT_GPU_LOCK" /usr/bin/time -l "$P" "$Q" repeat --out "$OUT" >"$LOG/repeat.log" 2>&1
lockf -k "$RESUT_GPU_LOCK" /usr/bin/time -l "$P" "$Q" fp32 --out "$OUT" >"$LOG/fp32.log" 2>&1
/usr/bin/time -l "$P" "$Q" summarize --out "$OUT" >"$LOG/summary.log" 2>&1
```

**Budgets for planning, not measurements.** Time ranges are broad allowances based on the N1 1024 runs, 40 versus 16 steps, four times as many native image tokens, quadratic attention, CPU decode, transfers and witness staging. Neither per-kernel throughput nor native feasibility is established.

| Command | Wall allowance | Estimated peak per process | Additional disk allowance |
| --- | ---: | ---: | ---: |
| Provisioning group, if needed | 1–10 min | < 2 GiB | 2 GiB including dependency cache |
| verify | 0.5–3 min | 1–3 GiB | 1 MiB |
| self-test | 0.5–3 min | 1–3 GiB | 0.1 GiB |
| bf16 | 1.5–5 h | 20–40 GiB | 0.5 GiB |
| repeat | 1.5–5 h | 20–40 GiB | 0.5 GiB |
| fp32 | 2.5–8 h | 16–40 GiB | 0.75 GiB |
| summarize | 1–5 min | 1–5 GiB | 0.1 GiB |

Allow **5.5–18 hours and 2 GiB** for the three model passes and summary beyond the prepared environment and original cache. Predicted tensor payloads including retained intermediate files are 381,542,104 bytes per BF16 pass and 575,102,780 for the witness. Headers, receipts, images, logs and summary are extra. Check progress after pear and boat and inspect the first large-case report before relying on native feasibility.

## Evidence and proposed tolerance method

Resolve paths from `--out`. Under `qwen-image-2.1/` each pass records its environment, each case its trajectory, receipt, final Safetensors and RGB PNG. The summary creates `fixtures.json`, `measurements.json`, `proposal.json` and a relative-path SHA-256 `manifest.json`. Check all file hashes, execution profiles, complete 40-step counts, finite values, dimensions, exact input bytes and device records. Review primary against repeat independently of the witness. Investigate any repeat variability before a freeze.

| Boundary | Fixed primary inputs for isolated replay | Primary output |
| --- | --- | --- |
| Text | int64 IDs, validity, absolute positions, no history | BF16 [1,T,4096] |
| Denoiser 00, 10, 20, 30, 39 | Actual packed input, caption, model time, joint positions, compact slot mask and image shape. Rebuild the text prefix from those inputs or evaluate uncached. No latent history | BF16 image velocity [1,S,64] |
| Scheduler at each selected step | Sample, raw velocity, length-one time, full FP32 schedule and explicit zero-based index | BF16 updated sample [1,S,64] |
| Decode | FP32 [1,64,1,h,w] after inverse normalization | FP32 [1,4,H,W] after VAE clamp and before pixel normalization |
| Whole request | Identical realized noise and request | Normalized FP32 RGB [1,H,W,3] |

Use the [G3a method](G3-reference.md#verification-contract) on all **13** stages per case. For each metric propose **1.25 × that model, case and stage's BF16-to-FP32 distance**, without pooling or an added minimum. The FP32 witness follows its own trajectory from the promoted primary draw. Compare future trajectories to the FP32 target after enforcing primary boundary dtypes. Teacher-forced comparisons use the recorded primary inputs and primary output. Isolated limits await Engine measurements and a separate decision.

Compute in host FP64 the maximum absolute difference, global RMSE, one minus clamped cosine similarity, maximum and linearly interpolated 99th percentile across channels of ‖observed−target‖₂ / max(‖target‖₂,10⁻¹²). Use the same norm-product floor for cosine and zero distance for identical tensors. Use final feature axis except axis 1 for raw RGBA. Require all five metrics, including at step 39. The shared FP32 decoder receives different trajectory inputs. No frozen file is changed.

Visually inspect both precisions and repeats at requested sizes. Check the pear and pale plate, red boat and reflection, pitcher, three lemons and window light at both sizes. For repairs check the two adults, apron, bell, coat, umbrella, stools, clock, bicycle, cat and exact sign. Record scene omissions separately from numerical drift, clipping, alpha behavior, seams, geometry and realism. No pass establishes publication rights, a tolerance decision or model acceptance on its own.
