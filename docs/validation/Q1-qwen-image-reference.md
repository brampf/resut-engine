# Q1 · Qwen-Image-2.1 reference

**User decision, 2026-12-29.** The [frozen trajectory tolerances](tolerances-qwen.toml)
use the [corrected run](#attempt-2-corrected-reference) exactly as proposed.
In [Q3](https://github.com/brampf/resut-engine/blob/swift-migration-evidence/docs/validation/Q3-qwen-image-inference.md#native-2048-and-overall-result), 1 of
325 comparisons exceeded its ceiling. The user accepted the pitcher
step-zero cosine distance as a documented exception up to its recorded
value. The ceiling is unchanged. Teacher-forced limits remain pending.

**Research follow-up, 2026-12-21.** [Attempt 1 BF16 is invalid](#causal-attention-finding). [Functional contract](../specs/qwen-image-2.1.md) · [cache inventory](../specs/qwen-image-2.1-assets.json) · [tensor roles](../specs/qwen-image-2.1-tensor-roles.tsv) · [inputs](../../tests/fixtures/reference/qwen-image-2.1-inputs.json) · [rights](../provenance/license-inventory.md#q1--qwen-image-21).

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

## Initial CPU checks · 2026-12-20

- The isolated hash-pinned sync and package consistency check passed. The [Hub listing](https://huggingface.co/api/models/Qwen/Qwen-Image-2.1/revision/d26bb61231c349cf6b7896fa83353113880e1ba3?blobs=true) matched all 27 cached files by byte count and Git blob or LFS identity. Each file was independently hashed. The only other upstream path is a promotional image. The eight large-file snapshot names match LFS identities even where a second shared-cache link has another name.
- Both weight indexes agree with names, shard placement and payload totals. Seven Safetensors headers have contiguous shape-sized ranges ending at EOF. Rereading the headers matched 1,285 unique table entries, shapes, dtypes, use flags and populated roles. Empty-parameter model skeletons built from the three configs matched **every** state name and shape (750 language/vision, 297 transformer, 238 VAE). No trained network was materialized.
- Independent literal rendering plus the bundled low-level tokenizer matched processor IDs and masks. Extra probes covered empty and space input, whitespace, Unicode, reserved tokens and a 9,231-token rendering without truncation. Image and video placeholder literals without media failed. The system-only count was 14. Coordinate-labelled library tables matched every independently enumerated signed rotary coordinate. Boundary probes confirmed aliasing at retained 8192 and 9215 and rejection at 9216. These probes ran without long-context inference.
- Independent scalar FP32 arithmetic matched all 41 sigmas and 40 times for each case. BF16 model inputs, slot masks and packed BF16 samples matched exactly. An additional 2560 × 1632 grid matched, and 272 × 288 floored to 256 × 288. Counts 2, 8 and 50 gave finite schedules. One step produced NaN. All three fixture files regenerated byte-for-byte.
- The miniature suite uses 36 small language blocks, two denoiser blocks with 128-wide heads, 64 latent features and all five decoder stages. It runs boat and repairs at 64 × 32 through primary, repeat and witness. All six captures had 53 entries and 13 numeric stages. Every repeat distance was zero. All 30 sampled Euler updates matched independent arithmetic including BF16 rounding of the left-hand scalar multiplier. The reverse operand order changed some CPU results.
- Ordinary miniature loaders and direct pipeline execution confirmed pre-terminal-RMS text selection and exact staged embeddings. On fixed inputs the ordinary and bounded decodes matched exactly. The largest observed absolute prediction difference against uncached full attention was zero in BF16 and 3.5762786865234375 × 10⁻⁷ in FP32. Final RGB differences against the ordinary pipeline were zero in BF16 and at most 2.086162567138672 × 10⁻⁶ in FP32. Query partitioning and cached versus full evaluation can change rounding. Miniature test assertions are regression checks only.
- Research-side probes independently verified the four stage shortcut channel mappings with labelled inputs and both padded and unpadded convolution strips against full convolutions. Mutations of token IDs, model time, sigma, joint position, prediction, update, VAE input and RGB were rejected for each miniature capture. These were CPU preparation checks only.

## Staging and costs

Run one case at a time. For each pass and case the supervisor starts a fresh trajectory process, waits for exit, then starts a fresh CPU decoder. This releases shape-specific Metal resources before decode and before another case. The intermediate tensor file stays in the evidence directory. Execution is deterministic-mode PyTorch with eight host threads on model runs and one in the miniature test.

- Build model skeletons without materializing unused weights. Load the token table and final norm, stage each of the 36 language blocks just for its forward call and release it after synchronization. No visual tower or logits weights. The pipeline selects pre-norm features. Drop the language model and release cached allocations before loading the transformer.
- BF16 keeps 13.25 GiB of transformer weights resident. Whole FP32 weights alone would take 26.51 GiB before working memory. Keep only the small boundary maps plus one promoted block at a time for the witness. Each block has 218,104,064 elements, about 0.81 GiB promoted. This reads **558,346,403,840 logical BF16 block bytes per case** across 40 forwards, about 2.79 TB over five cases. Physical reads depend on file caching. No promoted weight copy is written to disk. Synchronization and promotion recur 1,280 times per case.
- Use default prefix caching. Run the installed complex rotary operations on CPU with explicit transfers in both profiles. Other denoiser math stays on MPS. Split unmasked SDPA into at most 256 query rows with the complete key/value sequence. A dense 32-head FP32 native image score array would exceed 32 GiB. One score slice is about 0.50 GiB. These sizes exclude workspace. Repeated dispatch and transfers cost time. Text's causal attention remains intact.
- Decode separately in FP32 on CPU. A single native 288-channel full-resolution map takes 4.5 GiB. Avoid accumulating feature history for nonexistent future frames. Keep full spatial context, applying the installed convolutions in 32-output-row bands with exact one-pixel halos for 3 × 3 filters. This bounds matrix expansion without independent image tiles, seams or blending. Spatial attention also slices queries. The model runs below test this schedule on the five fixtures.
- Each trajectory sets a 32 GiB MPS allocator limit. Workers poll peak RSS every 0.1 s and abort at 44 GiB. Stage samples stop at 48 GiB for RSS or a Metal reading. Audit **each worker's** peak physical footprint with the emitted time reports. Driver memory and RSS overlap. Sampling and allocator caps cannot guarantee physical peak. Require an observed peak **below 48 GiB** throughout, with no missing reports. Stop and investigate failure, memory pressure or nonfinite values. Do not raise the cap or change precision to obtain a pass.

## Full regeneration and original planning estimates

Use the M5 Pro, 64 GB reference Mac with the GPU lock, a fresh output directory and private research logs. Run the CPU group first. Keep the same environment, worktree bytes and output root across all commands. Preserve failures and use a new root for another attempt. The model commands repeat verification before any workers. The parent and its sequential workers emit separate time reports. The log directory must be outside Git.

```sh
set -e
OUT=artifacts/q1-fresh-run
LOG="${Q1_LOG:?set a fresh research log directory}"
mkdir -p "$LOG"
lockf -k "${RESUT_GPU_LOCK:?set the project GPU lock}" /usr/bin/time -l "$P" "$Q" bf16 --out "$OUT" >"$LOG/bf16.log" 2>&1
lockf -k "$RESUT_GPU_LOCK" /usr/bin/time -l "$P" "$Q" repeat --out "$OUT" >"$LOG/repeat.log" 2>&1
lockf -k "$RESUT_GPU_LOCK" /usr/bin/time -l "$P" "$Q" fp32 --out "$OUT" >"$LOG/fp32.log" 2>&1
/usr/bin/time -l "$P" "$Q" summarize --out "$OUT" >"$LOG/summary.log" 2>&1
```

**Original planning estimates.** Time ranges are broad allowances based on the N1 1024 runs, 40 versus 16 steps, four times as many native image tokens, quadratic attention, CPU decode, transfers and witness staging. Use the measured runs below for these particular fixtures.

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

Use the [G3a method](G3-reference.md#verification-contract) on all **13** stages per case. Each frozen ceiling is **1.25 × that model, case and stage's BF16-to-FP32 distance**, without pooling or an added minimum. The FP32 witness follows its own trajectory from the promoted primary draw. Compare future trajectories to the FP32 target after enforcing primary boundary dtypes. Teacher-forced comparisons use the recorded primary inputs and primary output. Isolated limits require a separate decision.

Compute in host FP64 the maximum absolute difference, global RMSE, one minus clamped cosine similarity, maximum and linearly interpolated 99th percentile across channels of ‖observed−target‖₂ / max(‖target‖₂,10⁻¹²). Use the same norm-product floor for cosine and zero distance for identical tensors. Use final feature axis except axis 1 for raw RGBA. Require all five metrics, including at step 39. The shared FP32 decoder receives different trajectory inputs. No frozen file is changed.

Visually inspect both precisions and repeats at requested sizes. Check the pear and pale plate, red boat and reflection, pitcher, three lemons and window light at both sizes. For repairs check the two adults, apron, bell, coat, umbrella, stools, clock, bicycle, cat and exact sign. Record scene omissions separately from numerical drift, clipping, alpha behavior, seams, geometry and realism. No pass establishes publication rights, a tolerance decision or model acceptance on its own.

## Causal attention finding

The first run used oracle SHA-256 `dd82f594d91075de5678950a2d4e37725d71ce4c66ebe614049bd2c3cc67be70` at candidate `6c9d62c`. Checked all 81 entries against its original manifest. All five BF16 captures and repeats matched byte-for-byte for the trajectory, final tensors and PNGs. Yet the 1024 pitcher showed a dining table and chairs without the pitcher, and the original review reported a bowl of fruit at 2048. The FP32 witness followed the pitcher prompt. Repetition alone did not establish correctness. **Reject attempt 1 BF16, repeat and derived proposals.** Preserve them unchanged for diagnosis. Its FP32 trajectory is independent except for the verified common noise draw.

Distances here come from measured tensors or `measurements.json`. Values in `proposal.json` already include the 1.25 multiplier. For example, the original boat text maximum was 1281.7324 and its proposed ceiling was 1602.1655. The original measured text cosine distances ranged from 0.482015 to 0.581561.

### Localization on the reference Mac

Under the project GPU lock, replayed only the staged language model on pear and boat. Observed the embedding, normalized and rotated Q/K, expanded V, attention result before the output map, projected attention, MLP and residual stream. Reproduced the saved FP32 and original BF16 final conditioning exactly. The same rendered IDs, validity, positions, 14-token removal and final pre-RMS tap were used throughout. The following entries are **cosine distance to the corresponding FP32 run**. Block numbers start at zero. Intermediate comparisons include all rendered positions, while conditioning excludes the system prefix.

| Language boundary | Pear original | Pear corrected | Boat original | Boat corrected |
| --- | ---: | ---: | ---: | ---: |
| Embedding | 0 | 0 | 0 | 0 |
| Block 0 Q | 7.047e-6 | 7.047e-6 | 6.901e-6 | 6.901e-6 |
| Block 0 K | 3.845e-6 | 3.845e-6 | 3.948e-6 | 3.948e-6 |
| Block 0 V | 2.580e-6 | 2.580e-6 | 2.547e-6 | 2.547e-6 |
| **Block 0 scaled dot-product attention** | **0.0576651** | **1.025e-5** | **0.0527225** | **1.050e-5** |
| Block 0 attention projection | 0.0188554 | 3.756e-6 | 0.0167678 | 3.782e-6 |
| Block 0 MLP | 0.0713600 | 7.676e-6 | 0.0724152 | 9.147e-6 |
| Block 0 output | 0.0448293 | 7.073e-6 | 0.0447161 | 7.746e-6 |
| Block 1 output | 0.140124 | 7.245e-6 | 0.145910 | 7.617e-6 |
| Block 6 output | 0.971624 | 1.501e-7 | 0.971597 | 1.535e-7 |
| Block 15 output | 0.944443 | 1.487e-6 | 0.944666 | 1.495e-6 |
| Block 31 output | 0.716370 | 2.720e-5 | 0.715331 | 2.800e-5 |
| Block 35 pre-norm | 0.702572 | 0.00138343 | 0.685243 | 0.00138090 |
| Retained conditioning | 0.581561 | 0.00369865 | 0.549583 | 0.00362533 |

The large channels amplify the failure later. For pear the largest absolute block 6 feature was 13139.68 in FP32, 36 in the original BF16 run and 13440 after the fix. The first large discrepancy had already occurred in block 0.

### Fixed-input controls

Held the actual pear block 0 BF16 Q, K and V fixed and compared attention alone with an independent CPU FP32 scaled dot product, explicit lower triangle, softmax and value reduction. There were 32 heads of width 128 and 37 positions. The scale was 1/√128, with no dropout.

| MPS operation on those inputs | Cosine distance | RMSE | Maximum absolute error |
| --- | ---: | ---: | ---: |
| BF16 with implicit causality | 0.05762892 | 0.00594192 | 0.24373353 |
| Same with contiguous inputs | 0.05762892 | 0.00594192 | 0.24373353 |
| BF16 with explicit boolean mask | 1.155e-6 | 0.00002699 | 0.00092459 |
| BF16 with explicit additive mask | 1.155e-6 | 0.00002699 | 0.00092459 |
| FP32 attention rounded back to BF16 | 1.155e-6 | 0.00002699 | 0.00092459 |

The unmasked BF16 control matched its own unrestricted CPU target to 1.300e-6 cosine distance. The implicit causal BF16 first row was 0.404610 from its causal target. The explicit mask restored it exactly. At lengths 38, 42 and 177 the same fixed-input test reduced the block 0 discrepancy from 0.0526964, 0.0500772 and 0.0258379 to 1.159e-6, 1.194e-6 and 1.298e-6 respectively.

A weight-free control isolated the problem from Qwen. Set Q and K to zero and every component of V at slot j to j. For length 37, implicit causal BF16 MPS attention produced 1.5 four times, then 3.5 four times, then 5.5 twice in the first ten rows. Correct outputs advance by 0.5 from zero. This demonstrates future-token leakage consistent with rounding the visible range up to a group of four. Maximum row error was 1.5 at lengths 32, 37, 38, 42, 64, 128, 177 and 256, and zero at 16. The implicit FP32 control had zero error at all those lengths. This identifies the faulty observable path in the pinned PyTorch 2.10.0 MPS stack. No claim about its internal source, other releases or MLX follows.

### Correction and scope

The oracle now supplies the exact lower triangle as a boolean visibility mask and disables implicit causality only during MPS BF16 language encoding. It checks all 36 calls and runs the 37-position analytical control before each BF16 trajectory. Q, K, V, attention output, linear maps and residuals remain BF16. The explicit mask preserves the intended precision. Widening SDPA alone was a diagnostic control. No denoiser attention, schedule, noise, decode, text rendering, weights or FP32 execution changed.

The [specification](../specs/qwen-image-2.1.md#language-network) already required key j ≤ query i. It now explicitly rules out shared visibility across query groups and gives a deterministic test including discarded system positions. Engine implementations that already enforce exact per-row visibility need no mathematical change. Check the actual backend with the ramp and compare against the new evidence before changing any implementation.

The revised CPU verification and miniature self-test passed. Text-only preflight with the actual checkpoint matched all reference token IDs, attention masks and positions. Independent ordinary CPU BF16 language execution gave cosine distances 0.00301059 on pear and 0.00264126 on pitcher, with maximum errors 218.4293 and 218.4298. That places the remaining explicit-mask MPS deviations in context. No blanket BF16 tolerance follows.

### Solver precision check

A separate replay exposed an ambiguity in the original CPU-only wording. Compared the exact saved BF16 post-update values with three host calculations using the recorded sample, velocity and FP32 sigma difference. In attempt 1 all 25 sampled MPS updates matched rounding the FP32 product to BF16 **before** adding it to the widened sample and rounding again. Rounding the scalar first as on miniature CPU differed at 114,759 elements across 22 updates. Retaining full precision until after addition differed at 271,879 elements across all 25 updates. All sampled FP32 updates matched ordinary FP32 multiplication then addition. The spec now states the MPS product boundary explicitly. No change was made to the library scheduler or the recorded trajectory. This difference occurs downstream of the text failure.

Repeated the arithmetic check on attempt 2. In each of the two BF16 passes, all 25 observed updates matched the product-rounding rule exactly. Pre-rounding the scalar changed 117,270 elements across 22 updates. Skipping product rounding changed 279,795 elements across all 25. Check this boundary with teacher-forced inputs separately from any text correction.

## Attempt 2 corrected reference

The evidence root is `artifacts/q1-attempt2/qwen-image-2.1/`. The corrected oracle SHA-256 is `3b4ed5a381030726481affb507d86cb62a0b9c54f0e92306b57ed9671d558092`. The language-only fix leaves every FP32 operation and input unchanged. The fixed attempt 1 manifest SHA-256 is `a84c23e1311e1be4be8f843370d0be7506b2010b4751c65619eebf6d5d2980c2`. The reuse command verifies all 26 witness files against that manifest, copies them to a new directory, preserves the original environment receipt and verifies the copy. Summary checks the pinned manifest and files again, requires the original FP32 oracle digest and matches the remaining FP32 environment to the same pinned stack. The BF16 runs require the revised oracle digest and explicit mask profile. A fresh three-pass run can still use the full regeneration commands above.

Use a new evidence root for any further attempt. The commands below record the order actually used with the preparation environment, P and Q above. Both full passes stopped during native CPU decode. After each stop, inspection of the failure and saved trajectory preceded a separate recovery driver. Each driver ran under `nohup` with standard input closed and output redirected to a separate private log. The launching shell waited for its exit. No GPU jobs overlapped.

```sh
OUT=artifacts/q1-attempt2
LOG="${Q1_LOG:?set a fresh research log directory}"
"$P" "$Q" self-test
"$P" "$Q" verify
"$P" "$Q" reuse-fp32 --out "$OUT"
# First driver
lockf -k "${RESUT_GPU_LOCK:?set the project GPU lock}" /usr/bin/time -l "$P" -u "$Q" bf16 --out "$OUT" >"$LOG/bf16.log" 2>&1
# Recovery driver, only for this completed trajectory with no decode output
lockf -k "$RESUT_GPU_LOCK" /usr/bin/time -l "$P" -u "$Q" bf16 --out "$OUT" --worker decode native >"$LOG/redecode.log" 2>&1
lockf -k "$RESUT_GPU_LOCK" /usr/bin/time -l "$P" -u "$Q" repeat --out "$OUT" >"$LOG/repeat.log" 2>&1
# Second recovery driver, same prerequisite for repeat
lockf -k "$RESUT_GPU_LOCK" /usr/bin/time -l "$P" -u "$Q" repeat --out "$OUT" --worker decode native >"$LOG/redecode-repeat.log" 2>&1
/usr/bin/time -l "$P" "$Q" summarize --out "$OUT" >"$LOG/summary.log" 2>&1
```

### Completion and memory

Both 40-step native trajectories finished. Each initial native CPU decode reached the 44 GiB RSS guard (worker exit 77) before writing any decode output. Peak RSS was 45.19 and 44.06 GiB respectively. In each case the saved trajectory was intact. Its SHA-256 in both passes was `2b51ef2ca86b04ff3017291ffc35dd7b677c4b3344bae923dfabe8d7c67b2db3`. Each fresh decode process verified its environment and trajectory hash before reading the saved final sample. Both retries succeeded with identical settings, precision and guards. The variation in RSS is unexplained. A single unattended pass may still hit the guard.

| Command or boundary | Elapsed seconds | Peak physical footprint, GiB |
| --- | ---: | ---: |
| BF16 through stopped decode | 6843.05 | 44.21 |
| BF16 native trajectory alone, included above | 5110.43 | 24.22 |
| BF16 native decode retry | 77.22 | 38.06 |
| Repeat through stopped decode | 6872.13 | 42.98 |
| Repeat native trajectory alone, included above | 5152.19 | 24.22 |
| Repeat native decode retry | 77.45 | 38.24 |
| Summary | 6.02 | 1.84 |
| Original FP32 pass, reused | 9872.45 | 45.09 |

Physical peaks are the largest per-process footprints reported by the time utility, distinct from RSS. All were below 48 GiB. Attempt 2 totals 1,365,739,570 logical bytes including the copied witness. Rehashed all 81 attempt 1 entries and all 82 attempt 2 entries. In each of the five corrected pairs the trajectory, completed tensor file and PNG matched byte-for-byte. The summary verified the device and dtype profiles, 40-step receipts, exact inputs and common noise.

All five corrected BF16 language results matched the text-only preflight by SHA-256. Compared with attempt 1, IDs, validity, absolute and joint positions, slot masks, image shapes, initial noise, timesteps and sigmas matched exactly. **Keep the full conditioning in comparisons.** The largest remaining absolute difference in each case is at retained position zero (the user opening marker), channel 1838, where the sign differs. That one element accounts for 40.7–57.0% of squared error. As a diagnostic only, omitting the first row reduces text cosine distance to 0.000246–0.000291. The large residual maximum merits separate inspection in any Engine comparison. The independent CPU BF16 control also had its largest error at this coordinate in both tested prompts.

### Visual and output checks

- The corrected pear is upright on a pale plate. The FP32 pear lies on its side. This is the largest remaining RGB distance. The red paper boat, reflection and gray sky closely match the witness.
- At **both 1024 and 2048** the corrected output shows the blue ceramic pitcher with three yellow lemons on a wooden table in window light. This resolves the original subject omission at both sizes.
- The repair shop preserves the two figures, green apron and bell, red coat and folded blue umbrella, clock, bicycle, stools, cat and exact word REPAIRS. Both precisions place the lettering on the left window and the cat in front of the stool. The request asked for lettering on the door and the cat under the stool. Those composition errors remain.
- No obvious strip seams in the corrected images. Across the ten primary and witness captures, at most 2.612% of RGB channel values were exactly zero and at most 1.493% exactly one per capture. Normalized alpha reached 1 but was not uniformly opaque. Its lowest value occurred in repairs (0.721 BF16 trajectory, 0.677 FP32 trajectory). The RGB comparison excludes alpha without compositing. The decode comparison includes it.

### Measured trajectory distances

Cosine distance to the FP32 witness, original → corrected. Values are measured distances before the proposal multiplier. Every step number is zero-based.

| Boundary | Pear | Boat | Pitcher | Repairs | Native |
| --- | ---: | ---: | ---: | ---: | ---: |
| text_encoder | 0.581561 → 0.00369865 | 0.549583 → 0.00362533 | 0.553628 → 0.00327986 | 0.482015 → 0.000793662 | 0.553628 → 0.00327986 |
| denoiser_00 | 0.17707 → 0.000136052 | 0.138499 → 4.39509e-05 | 0.105217 → 5.26391e-05 | 0.0753335 → 5.88169e-05 | 0.0778015 → 4.65016e-05 |
| scheduler_00 | 0.000129478 → 1.53804e-06 | 9.63597e-05 → 1.43328e-06 | 5.09877e-05 → 1.41957e-06 | 4.40107e-05 → 1.42103e-06 | 1.55552e-05 → 1.38574e-06 |
| denoiser_10 | 0.384321 → 0.0557722 | 0.323313 → 0.000130305 | 0.195232 → 0.0121216 | 0.14872 → 0.000180915 | 0.104413 → 0.00935 |
| scheduler_10 | 0.0334762 → 0.00175491 | 0.0318233 → 3.39794e-05 | 0.0139751 → 0.000372917 | 0.00969203 → 3.33168e-05 | 0.00250084 → 0.000119837 |
| denoiser_20 | 0.405644 → 0.0655308 | 0.325776 → 0.000198652 | 0.205631 → 0.01236 | 0.152832 → 0.000244273 | 0.10741 → 0.00970558 |
| scheduler_20 | 0.214834 → 0.0228338 | 0.19239 → 9.23035e-05 | 0.0921486 → 0.00390511 | 0.0661866 → 8.89441e-05 | 0.0207779 → 0.0014091 |
| denoiser_30 | 0.426597 → 0.0696481 | 0.352072 → 0.000325676 | 0.229578 → 0.0139491 | 0.167473 → 0.000808679 | 0.112524 → 0.010374 |
| scheduler_30 | 0.484041 → 0.0616035 | 0.456981 → 0.000164748 | 0.249625 → 0.0119735 | 0.186381 → 0.000227951 | 0.0982907 → 0.00760531 |
| denoiser_39 | 0.583268 → 0.0922068 | 0.563224 → 0.0033016 | 0.331376 → 0.0227163 | 0.256244 → 0.00445001 | 0.173228 → 0.0174972 |
| scheduler_39 | 0.567777 → 0.0767435 | 0.542714 → 0.000253678 | 0.312119 → 0.0159539 | 0.236124 → 0.00049845 | 0.161619 → 0.0134829 |
| vae_decode | 0.248382 → 0.0622163 | 0.46249 → 0.000163686 | 0.193709 → 0.0099197 | 0.238715 → 0.000973732 | 0.184452 → 0.0101443 |
| final_image | 0.0765632 → 0.0209976 | 0.208377 → 4.92472e-05 | 0.0896528 → 0.00418105 | 0.153912 → 0.000638471 | 0.0832306 → 0.00472306 |

Corrected distances at the conditioning and RGB boundaries. Relative L₂ columns report the maximum and 99th percentile over channels. All figures use every retained position or pixel.

| Case | Boundary | Max absolute | RMSE | Cosine distance | Max relative L₂ | P99 relative L₂ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| pear | text_encoder | 248.42932 | 1.0722683 | 0.0036986478 | 0.3177324 | 0.16360666 |
| pear | final_image | 0.79703379 | 0.14445076 | 0.020997578 | 0.26295584 | 0.2613573 |
| boat | text_encoder | 248.42932 | 1.0549237 | 0.0036253284 | 0.34575131 | 0.16215874 |
| boat | final_image | 0.38344425 | 0.0062411616 | 4.9247249e-05 | 0.011632043 | 0.011628037 |
| pitcher | text_encoder | 248.42978 | 0.98348428 | 0.0032798561 | 0.32849826 | 0.14397246 |
| pitcher | final_image | 0.73203316 | 0.056240191 | 0.0041810463 | 0.10206263 | 0.10181791 |
| repairs | text_encoder | 248.42783 | 0.47635949 | 0.00079366156 | 0.1378808 | 0.071862244 |
| repairs | final_image | 0.63728166 | 0.018148934 | 0.00063847142 | 0.036870788 | 0.036845296 |
| native | text_encoder | 248.42978 | 0.98348428 | 0.0032798561 | 0.32849826 | 0.14397246 |
| native | final_image | 0.80707002 | 0.056051561 | 0.0047230559 | 0.11253816 | 0.1122126 |

All 325 repeat distances were zero. Verified all 325 proposed ceilings against 1.25 times the corresponding measurement. The [frozen file](tolerances-qwen.toml) preserves all 325 values. Full precision for all stages remains in the private evidence.

- `manifest.json` SHA-256 `f28c2904fc50f6954dc38f8d54ccc49b024fd9c26b74d96028ec00b66ed70614`
- `measurements.json` SHA-256 `ce05d2ce02a3002e4cd91a65e3219198d53c90aa076f7a80da1c7c421e7c052c`
- `proposal.json` SHA-256 `1218c4965d1b0e70e7c94a9cdb9449b9420143e908a1d117d6a2f651e996365c`
- `fixtures.json` SHA-256 `7baff73409d10b75aa8f024e18fca4d8e7017e3ddb9b2444e7e99bc6e1ef82ea`
