# N1 · FLUX 3 Image Klein reference

**Specification and sanitization accepted. Full MPS rerun complete. Tolerances frozen by the user on 2026-12-19.** [Results](#full-mps-rerun--2026-12-19).
This is a research handoff for MOD-004, RUN-007, NFR-002, §14.1 and AT-02.
[Contract](../specs/flux3-image-klein.md) · [Tensor inventory](../specs/flux3-image-klein-tensor-roles.tsv) ·
[Assets](../specs/flux3-image-klein-assets.json) · [CPU inputs](../../tests/fixtures/reference/flux3-image-klein-inputs.json) ·
[Rights](../provenance/license-inventory.md#n1--flux-3-image-klein).

## Evidence and scope

The cached Diffusers layout is `black-forest-labs/flux-3-image-klein@3b767ff9b5261d71645e2ec49d87d298d955238d`.
The original [G3a method](G3-reference.md) supplies the case definitions and metric primitives. N1 calls the installed distilled text, core denoising and decode blocks directly. It supplies the configured scheduler and image processor, omitting prompt expansion and reference conditioning. No adaptation of either existing oracle or frozen table. One request at a time, no batching, cache reuse, rewriting, guidance, compilation, alternate weights or inference fallback.

| Case | Seed | Width × height | Valid / padded tokens | Packed image tokens |
| --- | ---: | --- | ---: | ---: |
| pear | 42 | 256 × 256 | 23 / 80 | 256 |
| boat | 8675309 | 320 × 256 | 24 / 80 | 320 |
| pitcher | 20261206 | 1024 × 1024 | 28 / 80 | 4096 |
| repairs | 8675309 | 1024 × 1024 | 163 / 240 | 4096 |

The input JSON contains the literal prompts. The first three are the G3a requests. The fourth uses the project's N0 C6 repair-shop caption, with seed 8675309 chosen for this suite. It exercises a longer description with multiple objects, spatial relations and text. It is not a context-limit stress test. N0 used a different runtime and is not numerical evidence here.

## Environment and regeneration

Research context only. CPython 3.12.16 on arm64 macOS 27.3. The old Diffusers 0.37.1 environment predates this model. Use the separate [52-package lock](../../tools/oracle/requirements-n1.txt) and [oracle](../../tools/oracle/flux3.py). The wheel names, sizes and SHA-256 pins are in the lock. Diffusers 0.43.0, Transformers 5.27.1, PyTorch 2.10.0 build 2 (revision `449b1768410104d3ed79d3bcfe4ba1d65c7f22c0`), torchvision 0.25.0, Tokenizers 0.23.3, Safetensors 0.8.0, NumPy 2.5.5 and Accelerate 1.16.0. Download accounting by archive metadata gives 140,346,662 bytes for wheels, 14,868,923 for the uv 0.14.0 arm64 wheel and 22,754,654 for the stripped CPython 3.12.16+20261215 archive. Small metadata and public documentation are additional. The environment and research cache together occupied under 1.4 GiB at preflight. No new model downloads. The issuer's inference repository was unnecessary.

The prepared environment starts at the second command group below. For clean provisioning, use uv 0.14.0 in the research context, with `N1_CACHE` set to a research-only dependency cache. Keep wheels, source-bearing logs and raw notes outside Git. Run from the Engine worktree root.

```sh
export UV_CACHE_DIR="${N1_CACHE:?set the research-only cache}"
export UV_PYTHON_INSTALL_DIR="$PWD/build/oracle-n1/python"
export UV_PYTHON_BIN_DIR="$PWD/build/oracle-n1/bin"
uv venv --python 3.12.16 build/oracle-n1/env
uv pip sync --python build/oracle-n1/env/bin/python --only-binary :all: --require-hashes tools/oracle/requirements-n1.txt
uv pip check --python build/oracle-n1/env/bin/python
```

All model access uses the pinned local snapshot in the normal Hub cache. The oracle disables implicit login, telemetry, network model resolution and MPS fallback. It never requests model access or fetches missing files. If the authorized snapshot is absent, stop. The following commands need no GPU.

```sh
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTORCH_ENABLE_MPS_FALLBACK=0 TOKENIZERS_PARALLELISM=false
P=build/oracle-n1/env/bin/python
"$P" tools/oracle/flux3.py verify
"$P" tools/oracle/flux3.py self-test
```

`verify` streams all asset hashes, then regenerates the JSON and two small binary fixtures under ignored `build/n1-inputs/`. It uses the actual tokenizer and preparation blocks with a synthetic text observer. No trained network runs. Compare with `tests/fixtures/reference/flux3-image-klein-*`. JSON stores IDs, masks and Qwen positions without the singleton batch axis, 16 FP32 times, 17 FP32 sigmas and 17 BF16 model times including zero. Position digests cover contiguous little-endian FP32 [S,4] and [T,4]. Noise digests and the pear/boat binaries cover contiguous little-endian BF16 [1,S,128] after packing. Large noise is regenerated, then retained in the private full captures. These are deterministic research inputs from project captions and seeded noise. No weight, template body, reference image or trained activation is in Git. Review the fixture handoff and publication rights before distribution.

`self-test` writes fresh ignored `build/n1-test-*` evidence with miniature random checkpoints and captures. It preserves 36 language blocks and the eight taps at small width, one early block per mode, one joint block, the flow-map head, 32 latent channels and all four VAE scales. It reloads each component via the same loaders used by the full run. Its 48 × 32 boat and repairs cases exercise both caption lengths and separate FP32 processes. Never import miniature distances as tolerance evidence.

## Checks completed on CPU

- Package consistency passed. Re-resolving the hash-locked environment in dry-run mode found the same 52 packages. The [Hub listing](https://huggingface.co/api/models/black-forest-labs/flux-3-image-klein/revision/3b767ff9b5261d71645e2ec49d87d298d955238d?blobs=true) matched all 26 audited files by Git blob ID or LFS SHA-256. Full streamed file hashes are recorded separately from local cache link names. Both shard indexes agree with names, membership and payload sizes. All five Safetensors headers have contiguous, shape-sized ranges ending at the file boundary.
- Independent header reread matched 1323 unique asset/name rows including dtype, shape, use and a nonempty role. Reconstructed the transformer shapes from dimensions for all 359 tensors and all 315 vision shapes from the vision config. Language and VAE shape checks used the shared tables, with the VL language prefix and VAE dtype changes. Compared all 251 VAE entries individually against `black-forest-labs/FLUX.2-klein-4B@e7b7dc27f91deacad38e78976d1f2b499d76a294`. The two file digests differ. All values match after conversion to the older storage types.
- Independent literal rendering plus the low-level bundled BPE matched the processor and distilled text block exactly for all four cases, including all IDs, masks and padding positions. Additional probes covered empty input, Unicode, whitespace, a literal special token, lengths 79/80/81, 8160/8161, 8192, 8193 and beyond. The right edge including the assistant suffix can be cut. A miniature forward hook checked the causal/key-validity mask including padded queries and exact concatenation of the eight selected block outputs.
- Independent row/column and slot enumeration matched every position. A misaligned 255-pixel side was rejected. An independent FP32 scalar calculation with rounding after each operation reproduced the scheduler's entire sigma and time arrays. An independent host draw and index permutation matched all packed BF16 samples. All three regenerated tracked files compared byte-for-byte.
- The complete miniature BF16, repeat and FP32 run, serialization and summary passed. All five repeat distances were zero at all 13 measured stages. Independent arithmetic reproduced 15 observed Euler results and three unpacked decoder inputs and RGB outputs. Corruptions of times, token data, predictions, decoder input and RGB were rejected. A loader warning during promotion asks for FP32 Q/K gains. The oracle explicitly checks every parameter, including these gains, and the Qwen rotary frequency dtype. Only the FP32 witness promotes all parameters.
- The research session ran CPU checks only. The coordinator supplied the following full-model evidence separately.

## First MPS attempt · 2026-12-19

The coordinator ran the reviewed oracle on the M5 Pro, 64 GB, macOS 27.3. Evidence remains under `artifacts/n1-attempt1/flux3-image-klein/` with separate research console logs. The recorded script SHA-256 was `a933b03c7f3e4a59fa20abc948b4f29baea5f3ba571c2c512fe11e5806c3f08b`. All 11 completed tensor files and PNGs matched their receipts. The BF16 and repeat files matched byte-for-byte in every case.

| Pass | Wall seconds | Peak process footprint, bytes | Result |
| --- | ---: | ---: | --- |
| BF16 | 219.99 | 28,636,514,296 | Four complete |
| Repeat | 215.31 | 28,630,943,640 | Four complete |
| FP32 | 242.40 | 45,514,984,880 | Boat, pear and pitcher complete. Repairs failed in joint attention before its first update. |

The FP32 allocation failure reported 23.02 GiB of allocator heaps and 14.81 GiB of other Metal allocations against the 37 GiB cap. The next 50.81 MiB request matches the size of one [1,4336,3072] FP32 tensor. The two reported categories already sum to about 37.83 GiB. Metal framework allocations can raise total usage above the allocator's limit before its next allocation check. The observed peak footprint stayed below 48 GiB. The oracle separately checks sampled driver allocation, live buffers and peak RSS.

### What persisted between cases

The following synchronized samples are in GiB. Each pair is live PyTorch buffers / total Metal driver allocation. The driver figure includes allocator caches and framework memory. Subtracting the two readings also includes idle allocator capacity, so it overstates the error's “other allocations” category when capacity is idle. See the [PyTorch 2.10 live memory](https://docs.pytorch.org/docs/2.10/generated/torch.mps.current_allocated_memory.html) and [driver memory](https://docs.pytorch.org/docs/2.10/generated/torch.mps.driver_allocated_memory.html) contracts.

| Pass and case | Transformer loaded | After update 0 | After update 15 | VAE loaded after cache release |
| --- | ---: | ---: | ---: | ---: |
| FP32 pear | 20.677 / 21.166 | 20.678 / 22.233 | 20.679 / 22.155 | 0.321 / 1.155 |
| FP32 pitcher | 20.677 / 21.196 | 20.687 / 32.376 | 20.692 / 33.943 | 0.327 / 9.814 |
| BF16 pitcher | 10.338 / 11.140 | 10.341 / 23.107 | 10.342 / 23.107 | 0.318 / 10.318 |
| BF16 repairs | 10.344 / 20.756 | 10.347 / 28.673 | 10.348 / 28.673 | 0.324 / 15.831 |

At the pinned PyTorch revision, the failure counter subtracts all PyTorch MPS allocator heaps from Metal's process allocation. Reusable buffers in those heaps are counted on the allocator side. Before raising this error the allocator synchronizes, releases cached buffers and retries. This places the 14.81 GiB outside the reusable PyTorch buffer cache. The MPS attention path for these lengths uses a process-wide graph cache keyed in part by tensor shape. The two joint sequences have 4176 and 4336 tokens. A single dense FP32 score array for 24 heads would occupy 1.56 and 1.68 GiB respectively.

The FP32 pitcher driver total was constant from zero-based update 1 through 15. After releasing its transformer and clearing the cache, driver usage still exceeded live buffers by 9.49 GiB at VAE load. In BF16, nearly identical live transformer sizes started repairs with 9.62 GiB more driver memory than pitcher. This supports prior-case retention plus new shape-specific working memory as the likely cause. There is no saved FP32 repairs receipt. The logs cannot apportion the 14.81 GiB among prior graph resources, current workspaces and other driver allocations. No leak or graph-specific byte count is established.

### Remedy and CPU regression checks

The FP32 pass now starts one fresh interpreter per case, sequentially. Exit releases process-scoped Metal state before the next case. A release after the first update would come too late for repairs. BF16 and repeat retain their original execution pattern. No attention slicing, chunking, dtype, solver, observation or metric changes. Every worker sets the same 37 GiB allocation limit and keeps the 48 GiB stop check. It verifies its environment, including script digest, against the parent before loading a model. A failed worker stops the pass. Summary still requires all cases and matching environments across the three passes, allowing only the prescribed precision change.

The revised `verify` and `self-test` passed on CPU. Regenerated inputs matched all three tracked files byte-for-byte. Six miniature captures contained 67 tensors each, with zero repeat distances. Boat tensors and PNGs matched the previous script byte-for-byte for all three passes. Negative probes rejected a mismatched worker digest and mixed summary inputs for script, Python version and PyTorch revision. No revised MPS result is claimed.

## Follow-up on the reference Mac

Rerun all three passes from the worktree root on the reference Mac under the project GPU lock. Preserve attempt 1. Use the same fresh output root for all commands. Each pass verifies assets and exact inputs once. Save console output including stderr in research-only logs. FP32 prints one internal `time -l` report per worker in addition to the outer command's report. Inspect each worker's peak footprint and per-step samples separately. The parent alone cannot establish the worker peak. Compare the 11 previously completed tensor files and PNGs against the rerun before accepting it. Investigate any divergence. Do not combine passes across attempts.

```sh
set -e
P=build/oracle-n1/env/bin/python
OUT=artifacts/n1-attempt2
for pass in bf16 repeat fp32; do
  lockf -k "${RESUT_GPU_LOCK:?set the project GPU lock}" /usr/bin/time -l "$P" tools/oracle/flux3.py "$pass" --out "$OUT"
done
"$P" tools/oracle/flux3.py summarize --out "$OUT"
for old in artifacts/n1-attempt1/flux3-image-klein/*/*; do
  [ -d "$old" ] || continue
  for file in tensors.safetensors image.png; do
    cmp "$old/$file" "$OUT/${old#artifacts/n1-attempt1/}/$file"
  done
done
```

**Planning estimates only.** Allow 14–23 minutes for the three passes and summary. The FP32 estimate adds a second large case to the partial run (pitcher took 180.62 s) and allows for four cold interpreter starts. FP32 memory estimates refer to the largest worker. Isolated repairs feasibility and numerical equivalence on MPS remain unverified.

| Command | Wall time | Peak memory budget estimate | Additional disk allowance |
| --- | ---: | ---: | ---: |
| Provision environment | 1–5 min | 1–3 GiB | 1.6 GiB including cache |
| verify | 15–90 s | 1–3 GiB | 1 MiB |
| self-test | 20–90 s | 1–3 GiB | 25 MiB |
| bf16 | 3.5–5 min | 25–30 GiB | 0.30 GiB |
| repeat | 3.5–5 min | 25–30 GiB | 0.30 GiB |
| fp32 | 7–11 min | 35–46 GiB | 0.50 GiB |
| summarize, CPU | 15–120 s | 2–5 GiB | 0.10 GiB |

Allow 1.2 GiB for one evidence set beyond the installed environment and cache. Expected tensor payloads by shape are 235,584,432 bytes per BF16 pass and 411,909,120 for FP32. PNGs, headers and JSON are extra. The largest model stage is the 5,548,681,984-parameter transformer, about 20.67 GiB promoted. The oracle loads original BF16 parameters on the host and transfers to the requested device precision without a full host FP32 duplicate. It releases each component and clears the MPS cache before the next, retaining only boundary data. There is a per-process 37 GiB MPS allocator cap and a 48 GiB sampled stop check. Driver allocation and RSS can overlap. Neither the cap nor boundary sampling proves total peak footprint. Require observed peak below 48 GiB, investigate any failure or missing peak evidence, and keep the result unverified until then. Never increase the cap or change a precision to obtain a pass without a new assessment.

## Full MPS rerun · 2026-12-19

The coordinator ran the revised oracle at `f72f4cc` on the M5 Pro, 64 GB. All three passes and the summary completed. Evidence is under the ignored `artifacts/n1-attempt2/flux3-image-klein/`. Statements above that call the rerun pending describe the state before it.

| Process | Wall seconds | Peak process footprint, bytes |
| --- | ---: | ---: |
| BF16, four cases | 214.01 | 28,635,105,200 |
| Repeat, four cases | 214.25 | 28,638,250,928 |
| FP32 pear and boat workers, larger of the two | 22.37 | 26,481,560,720 |
| FP32 pitcher worker | 185.77 | 40,672,463,728 |
| FP32 repairs worker | 197.47 | 41,204,091,784 |

Every process stayed below 48 GiB, with both limits unchanged. Every repeat distance is zero in all four cases. All 11 tensor files and PNGs completed in attempt 1 are byte-identical in the rerun, including the three FP32 cases, so process isolation did not change results.

The user approved the ceilings at 1.25 times the BF16-to-FP32 distance on 2026-12-19. They are frozen in [tolerances-flux3.toml](tolerances-flux3.toml). The reference manifest and tensors stay outside Git because publication rights for model-derived values are unreviewed. Selected RMSE and cosine-distance ceilings, rounded for reading only:

| Case | Text RMSE | Denoiser 15 RMSE | Final image RMSE | Final image cosine distance |
| --- | ---: | ---: | ---: | ---: |
| pear | 0.248 | 0.0700 | 0.00831 | 0.0000852 |
| boat | 0.232 | 0.0464 | 0.00669 | 0.0000414 |
| pitcher | 0.232 | 0.236 | 0.0238 | 0.000635 |
| repairs | 0.136 | 0.182 | 0.0193 | 0.00139 |

Claude compared the BF16 and FP32 images visually. Pear, boat and pitcher meet their prompts, with one of the three lemons shown cut in half. Repairs shows both adults with their objects, the clock, stools, bicycle and sign. The cat lies in front of the left stool instead of below it, and the sign appears in the doorway instead of on the door. Both precisions show the same content and the same two misses, so these belong to the model and seed, not to the precision.

```text
af58d09f8d47de5330a256db8295f374ff8a0b084d5dd1fcfca4c804f69572c6  fixtures.json
fc907a78d6a5598c79c85a32e7924bea24280ab891ecbadab0b719097055bc9b  manifest.json
9d8a23859630073c1b135fe4472afe5fafaa024ba67debbdd71b39d23c3a5362  measurements.json
5bd454367f1ad707fd8412bf79767c5dee135738ff02ea1143fde791777975c9  proposal.json
```

## Evidence contract and proposed tolerances

The rerun writes `artifacts/n1-attempt2/flux3-image-klein/`. Each run has environment metadata and one directory per case with checksummed Safetensors, PNG and invocation receipt including times, devices and memory samples. Summarization writes `fixtures.json`, `measurements.json`, `proposal.json` and a relative-path SHA-256 manifest. Resolve fixture tensor paths from the selected `--out` root. The N1 proposal is isolated JSON. It never edits the frozen TOML. Retain the checked hashes and command environment with the subsequent session record.

| Stage | Fixed BF16-run inputs for isolated replay | Expected boundary |
| --- | --- | --- |
| Text | int64 token IDs, attention mask and explicit Qwen positions, empty history | [1,T,20480] BF16 |
| Denoiser 00, 04, 08, 12, 15 | Recorded packed sample, caption features, both FP32 position matrices and both model-facing times | [1,S,128] BF16 velocity |
| Scheduler at each selected step | Sample, raw velocity, scalar time stored as [1], complete FP32 timesteps and sigmas, explicit index | [1,S,128] BF16 updated sample |
| Decode | Actual unpacked FP32 [1,32,H/8,W/8] after inverse normalization | [1,3,H,W] FP32 before postprocessing |
| End-to-end RGB | Whole request from the same realized noise | [1,H,W,3] FP32 normalized RGB |

Check shapes, dtypes, devices, finiteness, invocation identity and exact inputs first. All 16 updates must occur. The FP32 witness starts at the promoted BF16 noise and follows its **own** trajectory. Never teacher-force the witness when deriving trajectory distances. The independent stage replays use the recorded primary inputs and compare to their recorded primary outputs. Their limits remain pending separate Engine measurement and decision, as in G3a.

For each model/case/stage/metric propose **1.25 × the observed BF16-to-FP32 distance** with no extra floor on the ceiling. All 13 stages gate, including step 15. Use FP64 host comparisons for max absolute error, global RMSE, one minus clamped cosine, maximum and linearly interpolated 99th percentile of per-channel L₂ error divided by max(target channel L₂, 10⁻¹²). Use the last feature axis except axis 1 for raw decode. Report repeat versus primary separately. Investigate variation before proposing any freeze. A shared FP32 decoder still sees different trajectory inputs. No tolerance numbers have been measured for the full model.

Require finite, nonconstant RGB in [0,1] at each requested size. Review primary and witness images against the prompts, including pear and plate, boat and reflection, pitcher, lemons and window light. For repairs check the two adults and their assigned objects, stools, clock, bicycle, cat and exact sign. Record failures, artifacts, geometry, clipping and repeat differences. Keep model adherence separate from numerical agreement. No model acceptance, rights clearance or freeze is implied by a successful capture.
