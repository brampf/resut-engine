# N1 · FLUX 3 Image Klein reference

**CPU evidence complete. Full-model MPS measurements, independent review and tolerance approval pending.**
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

`self-test` writes fresh ignored `build/n1-test-*` evidence with miniature random checkpoints and captures. It preserves 36 language blocks and the eight taps at small width, one early block per mode, one joint block, the flow-map head, 32 latent channels and all four VAE scales. It reloads each component via the same loaders used by the full run. Its 48 × 32 boat is a mechanics test. Never import miniature distances as tolerance evidence.

## Checks completed on CPU

- Package consistency passed. Re-resolving the hash-locked environment in dry-run mode found the same 52 packages. The [Hub listing](https://huggingface.co/api/models/black-forest-labs/flux-3-image-klein/revision/3b767ff9b5261d71645e2ec49d87d298d955238d?blobs=true) matched all 26 audited files by Git blob ID or LFS SHA-256. Full streamed file hashes are recorded separately from local cache link names. Both shard indexes agree with names, membership and payload sizes. All five Safetensors headers have contiguous, shape-sized ranges ending at the file boundary.
- Independent header reread matched 1323 unique asset/name rows including dtype, shape, use and a nonempty role. Reconstructed the transformer shapes from dimensions for all 359 tensors and all 315 vision shapes from the vision config. Language and VAE shape checks used the shared tables, with the VL language prefix and VAE dtype changes. Compared all 251 VAE entries individually against `black-forest-labs/FLUX.2-klein-4B@e7b7dc27f91deacad38e78976d1f2b499d76a294`. The two file digests differ. All values match after conversion to the older storage types.
- Independent literal rendering plus the low-level bundled BPE matched the processor and distilled text block exactly for all four cases, including all IDs, masks and padding positions. Additional probes covered empty input, Unicode, whitespace, a literal special token, lengths 79/80/81, 8160/8161, 8192, 8193 and beyond. The right edge including the assistant suffix can be cut. A miniature forward hook checked the causal/key-validity mask including padded queries and exact concatenation of the eight selected block outputs.
- Independent row/column and slot enumeration matched every position. A misaligned 255-pixel side was rejected. An independent FP32 scalar calculation with rounding after each operation reproduced the scheduler's entire sigma and time arrays. An independent host draw and index permutation matched all packed BF16 samples. All three regenerated tracked files compared byte-for-byte.
- The complete miniature BF16, repeat and FP32 run, serialization and summary passed. All five repeat distances were zero at all 13 measured stages. Independent arithmetic reproduced 15 observed Euler results and three unpacked decoder inputs and RGB outputs. Corruptions of times, token data, predictions, decoder input and RGB were rejected. A loader warning during promotion asks for FP32 Q/K gains. The oracle explicitly checks every parameter, including these gains, and the Qwen rotary frequency dtype. Only the FP32 witness promotes all parameters.
- No full model was instantiated with trained weights. No GPU or Engine tests ran. CPU checks cannot establish MPS determinism, memory, full-case feasibility, quality or numerical limits.

## Follow-up on the reference Mac

Use a fresh output root on the M5 Pro, 64 GB, with the CPU environment above. Set the existing project GPU lock variable. Each precision command starts a fresh process, verifies the assets and exact inputs, and runs all four cases. Save console output in research-only logs. On macOS, `time -l` reports process resource use. Review peak footprint as well as the per-step MPS samples. The script refuses an existing run directory. For a replay give **all four** commands the same fresh `--out` directory under ignored artifacts. Preserve any partial evidence.

```sh
set -e
P=build/oracle-n1/env/bin/python
lockf -k "${RESUT_GPU_LOCK:?set the project GPU lock}" /usr/bin/time -l "$P" tools/oracle/flux3.py bf16
lockf -k "$RESUT_GPU_LOCK" /usr/bin/time -l "$P" tools/oracle/flux3.py repeat
lockf -k "$RESUT_GPU_LOCK" /usr/bin/time -l "$P" tools/oracle/flux3.py fp32
"$P" tools/oracle/flux3.py summarize
```

**Planning estimates only**, including component reloads. Times extrapolate from G3a's 1024² FLUX.2 timings, four times as many evaluations, more joint blocks and two large cases. Allocator behavior and FP32 throughput can change these ranges substantially.

| Command | Wall time | Peak memory budget estimate | Additional disk allowance |
| --- | ---: | ---: | ---: |
| Provision environment | 1–5 min | 1–3 GiB | 1.6 GiB including cache |
| verify | 15–90 s | 1–3 GiB | 1 MiB |
| self-test | 10–60 s | 1–3 GiB | 20 MiB |
| bf16 | 5–12 min | 18–32 GiB | 0.30 GiB |
| repeat | 5–12 min | 18–32 GiB | 0.30 GiB |
| fp32 | 20–60 min | 28–45 GiB | 0.50 GiB |
| summarize, CPU | 15–120 s | 2–5 GiB | 0.10 GiB |

Allow 1.2 GiB for one evidence set beyond the installed environment and cache. Expected tensor payloads by shape are 235,584,432 bytes per BF16 pass and 411,909,120 for FP32. PNGs, headers and JSON are extra. The largest model stage is the 5,548,681,984-parameter transformer, about 20.67 GiB promoted. The oracle loads original BF16 parameters on the host and transfers to the requested device precision without a full host FP32 duplicate. It releases each component and clears the MPS cache before the next, retaining only boundary data. There is a per-process 37 GiB MPS allocator cap and a 48 GiB sampled stop check. Driver allocation and RSS can overlap. Neither the cap nor boundary sampling proves total peak footprint. Require observed peak below 48 GiB, investigate any failure or missing peak evidence, and keep the result unverified until then. Never increase the cap or change a precision to obtain a pass without a new assessment.

## Evidence contract and proposed tolerances

Default evidence root is `artifacts/n1/flux3-image-klein/`. Each run has environment metadata and one directory per case with checksummed Safetensors, PNG and invocation receipt including times, devices and memory samples. Summarization writes `fixtures.json`, `measurements.json`, `proposal.json` and a relative-path SHA-256 manifest. Resolve fixture tensor paths from `artifacts/n1/`. The N1 proposal is isolated JSON. It never edits the frozen TOML. Retain the checked hashes and command environment with the subsequent session record.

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
