# Session register

Record one entry per context. Include the date and session identifier, role, gate,
branch and base or candidate, actual inputs and revisions, effective access boundary,
outgoing or received artifacts with SHA-256, exposure and disposition. Use stable
source identifiers. Keep source expression and raw incident evidence outside Git.

## G0 research session, 2026-12-05 UTC

- **Session ID** `g0-research-2026-12-05` (project register identifier).
- **Role and scope** Codex researcher / specifier. G0 clean-room workflow and
  license evidence only. No product code, reference runs or model acquisition.
- **Engine inputs** User assignment and supplied AGENTS.md instructions.
  Repository baseline `a6801270fcf916458d56632d637c53ea0bf5cedc`.
  Read README, PLAN, repository license, project rules for provenance,
  the requirements sections on governance, models and release, and the proposed
  verification strategy. Read the local brampf-research-sources skill.
- **External inputs** Hugging Face model metadata, cards, license files and
  configuration metadata for FLUX.2 Klein 4B, Z-Image-Turbo and Qwen3-4B, plus
  the FLUX.1-schnell Hub listing. Read the BFL public README for the
  autoencoder statement, the Tongyi source repository license, the Z-Image paper's
  public abstract and license texts or metadata for the candidate software.
  The [inventory](license-inventory.md) records upstream versions and primary
  evidence. Search previews of third-party conversions and commentary served as
  leads only. No target implementation file or test was opened for reading.
- **Access boundary** The host attached the Engine and
  `../research` workspaces. The latter was empty at entry and
  is outside a Git working tree. Raw receipts, license-file copies and
  metadata comparison tooling are in its `g0/` directory. No research corpus
  was inherited from an earlier session.
- **Incidental source-bearing response** GitHub's commit endpoint included
  patch fields in four metadata responses. The collector used the revision
  field and did not display the patches. Those responses stayed in the
  research workspace and were reduced to commit identifiers and locators.
  No patch bytes were included in Engine files or shared with an
  implementation context. Future requests should use revision-only metadata.
- **Prior exposure** No other prior target-source exposure observed or declared
  in this session. Prior training exposure is unknown.
- **Disposition** Draft delivered for decision-owner approval. Independent
  review and implementation receipt are pending. The intended branch is
  `spike/g0`. The managed sandbox blocked the ref write and the escalation
  request failed, so the candidate is identified by file hashes at the
  recorded baseline.

### Outgoing candidate SHA-256

| Repository-relative file | SHA-256 |
| --- | --- |
| `docs/provenance/clean-room-process.md` | `073517b9728c5b1df1db21aea221614fc497ed85a927365acd4d75b63d5f37b9` |
| `docs/provenance/license-inventory.md` | `a414d2f5be4bc8210243fa4ec3f87540aa5e0ec96412b76735208897607fec18` |
| `docs/validation/G0-clean-room-licensing.md` | `d551f7491bbffe2e4dbff00b38aa37713ab368bfff675b89998b4ab2efe78246` |

This entry is the manifest for the three handoff files. Project status is tracked
in [PLAN.md](../../PLAN.md).

## 2026-12-05 — Claude orchestration session (setup and G0 review)

- **Role and scope.** Claude setup/orchestration and milestone reviewer. Wrote the
  repository workflow files and `docs/validation/verification-strategy.md`; reviewed G0.
- **Inputs relevant to provenance.** A summary of the public Siliconed engine
  documentation (REF-02, `docs/ENGINE.md` on GitHub, read 2026-12-05) produced by a
  fetch sub-agent. No Siliconed source code was read. The verification strategy adopts
  concepts only (per-channel relative error, exact vs. toleranced stages, bar relative
  to a precision baseline, test tiers, memory-plan check); no text or implementation.
- **Outgoing artifact.** `docs/validation/verification-strategy.md` (in commit
  `a680127`). It was read by the G1 implementation session before this entry existed.
  Disposition: concept-level input permitted by the requirements (§4: concepts from
  Splash and Siliconed are inspirational); recorded here for completeness.
- **G0 review.** Candidate = the three G0 files with the SHA-256 values above,
  re-verified; Hugging Face license tags re-queried at both pinned revisions; Engine
  files scanned for source expression; research receipts checked for stripped patch
  fields. Disposition: approve, no blocking findings. Decision owner approved G0 on
  2026-12-05.

## 2026-12-05 — G1 implementation session

- **Role and scope.** Codex implementer/tester for G1 Rust/MLX feasibility.
  Baseline `a6801270fcf916458d56632d637c53ea0bf5cedc`. Candidate on
  `spike/g1` in the isolated local checkout `build/g1-review`.
- **Inputs read.** AGENTS.md, PLAN.md, README.md, targeted requirements,
  verification strategy, .gitignore, and `docs/provenance/clean-room-process.md`.
  Used the local project development, Rust and Cargo skills, public mlx-rs and
  mlx-sys API/build documentation, Safetensors format documentation, Apple
  Xcode and Metal interface documentation, and shell/build/test results. Public
  references and observed dependency versions are in the G1 findings.
- **Dependencies.** mlx-rs 0.34.0 and mlx-sys 0.7.0 from crates.io. The native
  versions are mlx-c 0.7.0 (`a341b4925024b88b2c593468f16e12f5e17315da`) and
  MLX 0.32.2 (`1f8e74e3f12f31365464a6867c6579f0e9b29d85`). Cargo and CMake
  compiled general-purpose dependencies as build inputs.
- **Research handoffs and handoff hashes.** None. Fixtures are synthetic and
  the test constructs them locally.
- **Boundary and exposure.** The session had repository and general filesystem
  read access, so corpus isolation relied on input selection. No research
  corpus, other provenance notes, target model/engine source, or client source
  was opened. No accidental restricted exposure observed.

### 2026-12-05 — G1 unsandboxed continuation

- **Role and scope.** Same Codex implementation session, limited to G1. The
  decision owner disabled the Codex sandbox for physical GPU verification.
  Primary checkout branch `spike/g1` starts at
  `5c3610ee0c1a790940600e08f12f2a40a4605169`. The current G1 candidate is
  recorded in PLAN.md.
- **Inputs read.** G1 plan, project instructions, draft, prior G1 evidence,
  Xcode toolchain skill, public MLX and Apple interface references, and local
  tool, diagnostics and test results. The dependency tuple above was retained.
- **Research handoffs and handoff hashes.** None. Both fixture sets were
  generated by the draft from synthetic data.
- **Boundary and exposure.** This run was unsandboxed with full filesystem
  capability. Work was limited to the Engine workspace, local tool invocations
  and Cargo's normal cache. No system settings were changed. No research
  corpus, other provenance notes, target model/engine source or client source
  was opened. No accidental restricted exposure observed.

## G3 research session, 2026-12-05 UTC

- **Session ID** `g3-research-2026-12-05` (project register identifier).
- **Role and scope.** Codex researcher / specifier on `spike/g3`, starting
  at `5c3610ee0c1a790940600e08f12f2a40a4605169`. G3 oracle and reference
  evidence for two pinned text-to-image models, plus the G0 reference-stack
  license inventory follow-up. No Engine product implementation or approval.
- **Engine inputs.** User assignments and AGENTS.md, README, PLAN, approved
  G0 clean-room process, G0 inventory and session register, verification
  strategy, and relevant requirements in governance, models, numerical
  validation and release. Read the local brampf-research-sources skill.
- **External inputs.** Hub listings, model cards, configs and license metadata
  for the two G0 model revisions. Versioned Diffusers public pipeline and
  scheduler documentation, the Z-Image paper, and package/release metadata
  and license texts. Bounded source reads at Diffusers
  `ad3a3afc3a4d3068bbb12f58129c855087ffc6d6` covered the Klein and Z-Image
  text-to-image pipeline boundaries, FLUX and Z-Image transformer position
  handling and layout, and the shared Flow Match Euler scheduler. The six-file
  source receipt, including the downloaded transformer and autoencoder files, remains
  under `../research/g3`. The two model acquisitions
  use the resolved G0 revisions and the normal Hugging Face cache.
- **Effective access boundary.** Preparation began with managed filesystem
  restrictions. The user explicitly resumed the same research assignment
  **unsandboxed** on `spike/g3` so MPS could be used. The operating system
  then permitted broader account access. Work remained scoped to this
  worktree and its Git metadata, `research/g3`, and the authorized
  Hugging Face cache. No system settings or global configuration changed.
  The Python environment and tool caches are under ignored `build/`.
- **Incidental observations and exposure.** A cache transfer diagnostic
  showed the executable path of a concurrently running client process.
  No client files, requirements, source or outputs were consulted. Target
  source reads occurred only in this research context. No source was passed
  to an implementation context. Other prior exposure is unknown, including
  training exposure.

### Local evidence

The reusable oracle runs installed reference packages on the physical
M5 Pro Mac. The two BF16 and FP32 primary reference sets, precision and
timing receipts, and PNGs are ignored under `artifacts/reference/`.
The published Hub LFS SHA-256 values or immutable Git blob identities
were checked for all selected files before inference. The Hub log records
both model sizes before acquisition. The wheel receipt binds the arm64
PyTorch build to its PyPI digest.

| Ignored local evidence | SHA-256 |
| --- | --- |
| `artifacts/reference/manifest.json` | `ceffb34fad840af0aa0d504fd2f3c2f05ab7f42147228c35cd9d53e5d4ae2aac` |
| `artifacts/reference/flux2-klein-4b-assets.json` | `ed313bde2a26c1fa843c9f5770c3b010963077fd3e7aa8dfbeb7b11e3c5e7c95` |
| `artifacts/reference/z-image-turbo-assets.json` | `0418328fb7a127806311211f621601652685f710f7eafc2de5b63ccfd55cdc8a` |
| `torch-2.10.0-2-cp312-none-macosx_11_0_arm64.whl` | `13ec4add8c3faaed8d13e0574f5cd4a323c11655546f91fbe6afa77b57423574` |

### Outgoing candidate SHA-256

Candidate commit `56c889d0f318b6d00049b40c662bfaa58e501f69` on
`spike/g3`. Independent regeneration matched all six small fixture files,
the proposed tolerance file, and all 12 full tensor files and 12 PNGs.
Claude's independent sanitization review and the decision owner's
tolerance freeze are pending. The applicable approvals govern
implementation receipt. Raw evidence and external source receipts
remain in the research and ignored evidence locations recorded above.

| Repository-relative file | SHA-256 |
| --- | --- |
| `docs/provenance/license-inventory.md` | `f9fb6105b4ff165199260c5fdccbaa48a1ac621804545e33d265272207aa2bed` |
| `docs/specs/flux2-klein-4b.md` | `0f5002807c579a8e7b8c03ef9d038d09e43ebb477731adddfb5c0d77ec53582a` |
| `docs/specs/z-image-turbo.md` | `a8358a5352fcde16c6599ca20469a7c3fed7ed6661e597c63863b6ecec9bd4ab` |
| `docs/validation/G3-reference.md` | `60d1bad60dd7e07c642a00621521503337414cd791c01fae3b0c90cb66bd78e0` |
| `docs/validation/tolerances-proposed.toml` | `91f3cb1e4de2fbdf41aaf34ae02185f3cbc391a2461c18ecfad852cdba2106b7` |
| `tests/fixtures/reference/flux2-klein-4b-boat-noise.bin` | `ea0d57ffb95dd205c3610161bc662af0780ef4fe605333c723f94e739b4b44e1` |
| `tests/fixtures/reference/flux2-klein-4b-pear-noise.bin` | `ef1ba1f71a12d91908eb4a468d34b22ee1ad022544bd36ab6e9c6adbfc61b0c3` |
| `tests/fixtures/reference/flux2-klein-4b.json` | `72bc94d85d499a5ac78147cf0b087cb3e52f493b32beefdfea9eae84ce509899` |
| `tests/fixtures/reference/z-image-turbo-boat-noise.bin` | `0d20d13e0a1a31f8460e882bbe61124f0b8a784adb0241a386d3a2f4c4ed834c` |
| `tests/fixtures/reference/z-image-turbo-pear-noise.bin` | `b036cb82761f36fd7740602c68a95d14cb302087ea3cc8088fe30d5bb481c83a` |
| `tests/fixtures/reference/z-image-turbo.json` | `4121f1a86f4449f550f55134925c60b79c92b950707019012efe43b4b2f556bc` |
| `tools/oracle/reference.py` | `5b74ad15076179f10cea75ce1276621d3df3f53c522019111cf86009f29efc7c` |
| `tools/oracle/requirements.txt` | `16871e25c2d9a74ca04895fbfa74e0648dcdcaef469063670cc14996a11df580` |
| `tools/oracle/summarize.py` | `eac5d93b23523391a99285e516e092c7e07e6d1a870a062cdb0effad36727f0e` |

## 2026-12-06 — G3a research amendment

- **Session ID.** `g3a-research-2026-12-06`, continuing the G3 research context.
- **Role and scope.** Researcher/specifier on `spike/g3a` from
  `e4d40d43c6334fd7f59b31fb68f306d88e4b33fe`. The user authorized
  G3 review amendments 1–3 and unsandboxed MPS execution. The output
  covers three-case reference evidence, explicit stage inputs and a
  revised tolerance proposal for the decision owner.
- **Inputs.** User direction, AGENTS.md, PLAN and recorded G3 review,
  the approved clean-room process, the G3 oracle/model specs and
  verification strategy, and the local research skill. Reused the
  G3 cached checkpoints at their recorded revisions, Diffusers
  `0.37.1` at `ad3a3afc3a4d3068bbb12f58129c855087ffc6d6`,
  Transformers `4.57.6`, and the audited PyTorch `2.10.0` arm64 build.
  The scheduler probe compared the pinned public scheduler with the
  existing sanitized shift equations. Earlier target-source access
  is recorded in G3. R1 preparatory source and header reads belong
  to the R1 record.
- **Effective access and exposure.** The host was unsandboxed throughout
  G3a. Writes stayed within this worktree and its Git metadata, the
  `research` workspace and the authorized cache scope. All reference runs
  used the existing local snapshots offline. System settings and global
  configuration were untouched. No new incidental exposure was observed.
- **Local evidence.** `artifacts/g3a/manifest.json` SHA-256
  `7996601d271a67878815cf21d20ccc17ab1d14c7ef2cba6c1d338c466c8b6aba`
  binds the primary run. The original G3 evidence remains separately
  identified above. The boundary probe and stock-process diagnostic
  receipts remain in `research/g3a/`.

### G3a outgoing candidate SHA-256

Candidate `614ad227d061720e15d2e5d86550c9496c794c37`. The full independent replay matched the six
tracked fixture files, the proposed tolerance file, and all 18 data
and image pairs. Renewal of the applicable approvals is pending.

| Repository-relative file | SHA-256 |
| --- | --- |
| `docs/validation/G3-reference.md` | `fae1e0ae7e35e4a4b3eaddc29ba635aa40b8fe8fdf21faf9224232672c3f2d62` |
| `docs/validation/tolerances-proposed.toml` | `23c897477c7dd8b18f1210b63402da63214fc55f6d10f92e9f55e5cc8974f877` |
| `tools/oracle/reference.py` | `3814695d40cea5bcdf6ebb0684cbc9e60a8a36dbf3b999abf403afba97541705` |
| `tools/oracle/summarize.py` | `26eca44cad759d0f92a59aa67318738f5c432ae6929af8030aacde7e1ccde099` |
| `tests/fixtures/reference/flux2-klein-4b-boat-noise.bin` | `ea0d57ffb95dd205c3610161bc662af0780ef4fe605333c723f94e739b4b44e1` |
| `tests/fixtures/reference/flux2-klein-4b-pear-noise.bin` | `ef1ba1f71a12d91908eb4a468d34b22ee1ad022544bd36ab6e9c6adbfc61b0c3` |
| `tests/fixtures/reference/flux2-klein-4b.json` | `0345fa0449b8b39cecb3e8c5149f3458617dc2a091f1218da483fd34d078a830` |
| `tests/fixtures/reference/z-image-turbo-boat-noise.bin` | `0d20d13e0a1a31f8460e882bbe61124f0b8a784adb0241a386d3a2f4c4ed834c` |
| `tests/fixtures/reference/z-image-turbo-pear-noise.bin` | `b036cb82761f36fd7740602c68a95d14cb302087ea3cc8088fe30d5bb481c83a` |
| `tests/fixtures/reference/z-image-turbo.json` | `c7bc38e71e664dde516b8e7c255f0d1eb073b8f3f69788818e9359f535498fe6` |

## 2026-12-06 — R1 block contracts

- **Session ID.** `r1-research-2026-12-06`, continuing the G3a research context.
- **Role and scope.** Researcher/specifier on `spike/r1` from the completed
  G3a status commit `30485c9dcb0a0ce6585ab9aa5ab5fa84f4a9ff41`.
  The work describes both checkpoints' text-to-image block contracts,
  audits checkpoint headers and captures fixed-input block evidence.
- **Inputs.** User direction, AGENTS.md, PLAN, approved clean-room process,
  G3/G3a sanitized specs, verification strategy and G3a pear observations.
  External inputs were the two pinned Hub metadata and configuration sets,
  their Safetensors headers, the pinned Z-Image paper landing page and
  bounded reference-source reads in the research context. The source
  reads covered Diffusers transformer blocks, rotary/time and normalization
  operators, VAE decoder residual/attention/upsampling, FLUX single-file
  conversion, and pipeline stage calls at `ad3a3afc3a4d3068bbb12f58129c855087ffc6d6`
  and Qwen3 block/tap definitions at Transformers `4.57.6`.
  The source receipt is `research/r1/source-inputs.sha256`, digest
  `5c936e8d576f0b6d421847111e319f594a5771fc92a2d186f8b6e10d4e0986ec`.
- **Effective access and exposure.** Unsandboxed by the user's decision for
  the MPS runs. Writes stayed in the worktree and its Git metadata,
  `research` and the authorized cache scope. All weights used by the
  probes were read offline from the existing pinned snapshots. The
  separate publisher FLUX header was retrieved in bounded ranges with
  no weight payload downloaded. System settings and global configuration
  were untouched. No new incidental exposure was observed. Source
  materials and the research observer stay in the research context.
- **Local evidence.** `artifacts/r1/flux2-klein-4b/manifest.json` digest
  `6e721de3317f379dd12db0c277b85a36e4b69784251aae91a83f3ea5a65a9cfa` and
  `artifacts/r1/z-image-turbo/manifest.json` digest
  `5a77192e9b02fedb70094f552f148109bcd5489021c07f3af5a2a621631994e9`
  bind the six ignored block tensor files. The serialized header and
  source receipts and probe logs are under `research/r1/`.

### R1 outgoing candidate SHA-256

Candidate `98dd4fa6b5766ae42d5b220994902d0567157446`. Header coverage and
fixed-input MPS checks passed. Independent regeneration matched both
block manifests and all six full block tensor files. Claude's independent
sanitization review and implementation receipt are pending.

| Repository-relative file | SHA-256 |
| --- | --- |
| `docs/specs/checkpoint-assets.json` | `25ade4f23161eb7f3299696bd73bb1037fc31e20c85e3455dece3b98a3592d26` |
| `docs/specs/flux2-klein-4b-tensor-roles.tsv` | `febc5e45e49c6aa8e9412f00665712cf783fed0d73ffc5a31ea2ab5d464d52bb` |
| `docs/specs/flux2-klein-4b.md` | `c86edfdcc3b5b0d24dfffec331ead0c3f7f598299bf18052587d9731f0858c2d` |
| `docs/specs/qwen3-and-vae.md` | `f3eb9ef2365315b0a78bb205aa576e3fb771a876ea661b018141be15d9d0d5ea` |
| `docs/specs/z-image-turbo-tensor-roles.tsv` | `6a2b6a82f4b753e2e36dc92307744029498c2513d8e5d1f0c043d478bc88e538` |
| `docs/specs/z-image-turbo.md` | `3f2393fca28d37742d2dec92a14aaef669db891c8b7cf09ba37aeecc8910ef4a` |
| `docs/validation/R1-block-reference.md` | `ee3a9fe10d93fecac1762fadba6a5f0c0ce5e61a0790de32d8275998f709a94c` |
| `tests/fixtures/r1/block-inputs.json` | `46b1d5b33b54bb3b8b9357d894277018c9171229a638820cd56e5891669652cd` |

## 2026-12-06 — G3a review revision

- **Session and role.** `g3a-r1-review-revision-2026-12-06`, continuing
  the research/specifier context on `spike/g3a` from
  `30485c9dcb0a0ce6585ab9aa5ab5fa84f4a9ff41`.
- **Inputs.** User and reviewer directions, AGENTS.md, PLAN, approved
  clean-room process, MOD-004/005, OPT-002, RUN-004, verification strategy,
  and the pinned G3a oracle's existing captures and image review. No new
  upstream source or model assets were acquired for G3a.
- **Effective access and exposure.** The run was unsandboxed by user
  decision. Writes stayed within the worktree and its Git metadata and
  the authorized research directory. No system settings changed. No
  additional target-source access or accidental exposure was observed.
- **Replay.** Pure regeneration over the primary and independently
  regenerated MPS observations reproduced the per-case TOML and all six
  tracked fixture files byte-for-byte. Both 62-file manifests were checked
  and all 18 tensor and PNG pairs matched. Primary manifest SHA-256
  `7996601d271a67878815cf21d20ccc17ab1d14c7ef2cba6c1d338c466c8b6aba`,
  replay manifest SHA-256
  `2f35b67b566b322ca77f7de223eabfa32f5a5b91fe4adbae117e205bc2481264`.
  The per-case verification receipt is in `research/g3a/`.

### G3a revised outgoing candidate SHA-256

Candidate `d606bde860b9ae2db9fc76e59a9ee61ee2e57594`. The user delegated the reference precision
decision. The tolerance proposal remains pending the user's freeze.

| Repository-relative file | SHA-256 |
| --- | --- |
| `docs/specs/z-image-turbo.md` | `19854cc273f0e5098a9fc99c349637a5da37092477520410a63a67e717dea1fd` |
| `docs/validation/G3-reference.md` | `a290c93c9231eb23c5c71019e830ab17ae5bd9b4f1151cfdb508044b7a5f0ccb` |
| `docs/validation/tolerances-proposed.toml` | `b8a9ee7c909e91c4969c82a89971fa5cadd05768ae5d6b4aeb3b660972431143` |
| `docs/validation/verification-strategy.md` | `ff407cc6be0398df7fa672cd0ccfe26285c890feabaae11c2f7a1573fb278ee0` |
| `tools/oracle/reference.py` | `3814695d40cea5bcdf6ebb0684cbc9e60a8a36dbf3b999abf403afba97541705` |
| `tools/oracle/summarize.py` | `bb098f713c7dc5c01ede089e785cdd721823a1145f59d33dd5c0dc87fd0ea9c6` |
| `tests/fixtures/reference/flux2-klein-4b-boat-noise.bin` | `ea0d57ffb95dd205c3610161bc662af0780ef4fe605333c723f94e739b4b44e1` |
| `tests/fixtures/reference/flux2-klein-4b-pear-noise.bin` | `ef1ba1f71a12d91908eb4a468d34b22ee1ad022544bd36ab6e9c6adbfc61b0c3` |
| `tests/fixtures/reference/flux2-klein-4b.json` | `139e76e99d2e383565cc1825380ce8792f5ad50f550b2c0a8af6830e1183adb4` |
| `tests/fixtures/reference/z-image-turbo-boat-noise.bin` | `0d20d13e0a1a31f8460e882bbe61124f0b8a784adb0241a386d3a2f4c4ed834c` |
| `tests/fixtures/reference/z-image-turbo-pear-noise.bin` | `b036cb82761f36fd7740602c68a95d14cb302087ea3cc8088fe30d5bb481c83a` |
| `tests/fixtures/reference/z-image-turbo.json` | `a3403885cbc5c12ca337508116d4de86f53c1e4ba6ad0579c88098b26835a838` |

## 2026-12-06 — R1 review revision

- **Session and role.** `g3a-r1-review-revision-2026-12-06`, continuing
  the research/specifier context on `spike/r1`. The candidate merges
  revised G3a head `ce9c36e` into the prior R1 head `3ef93c6`.
- **Inputs.** User and reviewer directions, AGENTS.md, PLAN, approved
  clean-room process, the revised G3a report and pear observations,
  prior R1 research probes and checkpoint header receipts, and the same
  pinned local model snapshots and oracle environment. No new upstream
  source inspection or download was needed.
- **Effective access and exposure.** The MPS probe ran unsandboxed by
  user decision, with CPU fallback disabled and the cache read offline.
  Writes stayed in the worktree and its Git metadata and the research
  directory. No system settings changed. The target-source pointer
  flagged in the prior Z-Image handoff was removed. No additional
  accidental exposure was observed.
- **Local evidence and replay.** Under `artifacts/r1-bf16/`, the retained
  FLUX manifest SHA-256 is
  `6e721de3317f379dd12db0c277b85a36e4b69784251aae91a83f3ea5a65a9cfa`
  and the revised Z-Image manifest SHA-256 is
  `06d89b77d40b68da57a998b073d8a53d4d7b2722d9a66979b88fea7fa8820e25`.
  These manifests bind the six block tensor files. The independent runs
  matched both manifests and all six files. Auditing the replay files
  reproduced the tracked index byte-for-byte. The updated probes and
  Z-Image replay logs are in `research/r1/`.

### R1 revised outgoing candidate SHA-256

Candidate `801c161467baa823f9ed887b19a83f79a982b6f8`. The revised R1 spec hash below supersedes the
G3a Z-Image stage spec hash for this branch. Other inherited G3a handoff
hashes apply unchanged. Renewed sanitization review is pending.

| Repository-relative file | SHA-256 |
| --- | --- |
| `docs/specs/checkpoint-assets.json` | `25ade4f23161eb7f3299696bd73bb1037fc31e20c85e3455dece3b98a3592d26` |
| `docs/specs/flux2-klein-4b-tensor-roles.tsv` | `febc5e45e49c6aa8e9412f00665712cf783fed0d73ffc5a31ea2ab5d464d52bb` |
| `docs/specs/flux2-klein-4b.md` | `c86edfdcc3b5b0d24dfffec331ead0c3f7f598299bf18052587d9731f0858c2d` |
| `docs/specs/qwen3-and-vae.md` | `f3eb9ef2365315b0a78bb205aa576e3fb771a876ea661b018141be15d9d0d5ea` |
| `docs/specs/z-image-turbo-tensor-roles.tsv` | `6a2b6a82f4b753e2e36dc92307744029498c2513d8e5d1f0c043d478bc88e538` |
| `docs/specs/z-image-turbo.md` | `0e6fa05e0c07129f7af340e12d71a1b73c4aa73d8b5143e0f894d8a61a73833d` |
| `docs/validation/R1-block-reference.md` | `ad1f5f3aea0196f3e1238588af33dc6d1a6dc23ccdf8fd290842a251a3019d9c` |
| `tests/fixtures/r1/block-inputs.json` | `6eed4f582521d0eb6da14143e2f11ee2d8abb23577a6f9d6b2d13acf8bdf2c68` |

## 2026-12-06 — Tolerance freeze (decision owner)

- The user froze the G3/G3a tolerance proposal (candidate `ce9c36e`, merged in `6c6e245`).
  The file was renamed to `docs/validation/tolerances.toml` with `status = "frozen"`; gating
  values are unchanged from the reviewed candidate (only the header comment, `status` and
  `decision` lines differ). Earlier hash rows above refer to the pre-freeze filename.
- `tools/oracle/summarize.py` now writes regenerated candidates to
  `build/tolerances-candidate.toml` by default so a replay cannot overwrite the frozen file.

## 2026-12-06 — G4 public contracts (IMPLEMENTATION)

- Session: Codex G4 implementation and verification on `m/g4-contracts`,
  based on `12f60028e18f26fec9b51c8c65ac7f94bbefe926`. The candidate is
  identified in the G4 entry in [PLAN.md](../../PLAN.md).
- Inputs read: repository instructions, README, PLAN, CHANGELOG, requirements
  and verification strategy, G1 findings and standalone Cargo manifest,
  provenance process, session register and license inventory. Consulted the
  G1 local tool wrappers and public Schemars and JSON Schema validator API
  documentation. Used Cargo registry declarations and Cargo lock/metadata for
  versions and license expressions. Used installed Xcode/Rust tool outputs.
- Research handoffs and handoff hashes: none consumed. G4's schemas and
  fixtures are original implementation artifacts with synthetic fixture data
  and hashes. The candidate commit pins artifact bytes.
- Exposure: none observed. No Resut client, research workspace, reference
  implementation source, model assets, or source-derived research notes were
  accessed. The host grants broad filesystem read capability. Isolation was
  maintained by input selection.
- Scope: public contracts, native pure-tier conformance and state-machine
  checks, local Metal compiler build probe and license reconciliation.

## 2026-12-06 — G5a FLUX model store (IMPLEMENTATION)

- Session: Codex G5a implementation and verification on `m/g5a-model-store`,
  based on `e1621df1ed4a8063c4db453494267f7f17b55af7`. The candidate is
  identified under G5a in [PLAN.md](../../PLAN.md).
- Inputs: repository instructions, README, PLAN, CHANGELOG, requirements,
  G4 contracts, schemas, fixtures and ADRs, the license inventory, clean-room
  process, verification strategy, G1 and G3 findings, and reviewed R1
  handoffs below. Used Cargo registry API declarations and metadata to
  check general-purpose Rust APIs, versions and license expressions.
- Model data: read the pinned FLUX.2 Klein 4B snapshot at revision
  `e7b7dc27f91deacad38e78976d1f2b499d76a294` in the user's Hugging Face
  cache, plus its cached Hub tree metadata. The catalog matches approved
  LFS SHA-256 for the four source weight files and the Hub LFS SHA-256 or
  Git blob ID for each ancillary asset. The implementation receipt at
  `crates/model-store/src/flux-assets.json` has SHA-256
  `2edaefdcda6cb3216487abb8f67d60b7cfb319c4da95585a53cbe51c4c6119bf`.
- Effective access: workspace-write sandbox on the reference Apple Silicon Mac.
  The cache was opened read-only. Store and acceptance evidence were created
  under ignored `build/`. No Metal execution, model downloads, research
  workspace reads, target implementation source reads or client repository
  reads. Exposure incidents: none observed.

| Approved input | Verified SHA-256 |
| --- | --- |
| `docs/specs/checkpoint-assets.json` | `25ade4f23161eb7f3299696bd73bb1037fc31e20c85e3455dece3b98a3592d26` |
| `docs/specs/flux2-klein-4b-tensor-roles.tsv` | `febc5e45e49c6aa8e9412f00665712cf783fed0d73ffc5a31ea2ab5d464d52bb` |
| `docs/specs/flux2-klein-4b.md` | `c86edfdcc3b5b0d24dfffec331ead0c3f7f598299bf18052587d9731f0858c2d` |
| `docs/specs/qwen3-and-vae.md` | `f3eb9ef2365315b0a78bb205aa576e3fb771a876ea661b018141be15d9d0d5ea` |
| `docs/validation/R1-block-reference.md` | `ad1f5f3aea0196f3e1238588af33dc6d1a6dc23ccdf8fd290842a251a3019d9c` |

The same implementation context addressed the G5a independent review
finding about positional JSON arrays in nested structs. Inputs for this
follow-up were the reviewer reproduction, G4 contracts and fixtures,
and G5a code, tests and retained acceptance store. The access boundary
and exposure record above apply.

## 2026-12-06 — G5b FLUX BF16 pipeline (IMPLEMENTATION)

- Codex implementation on `m/g5b-flux-pipeline` from G5a merge `722222d`.
  Ran unsandboxed on the reference Mac to access Metal. Work and generated
  evidence stayed in the Engine checkout, with normal Cargo cache access.
- Read project instructions, plan, requirements, ADR 0005 and the G5a store
  interfaces, provenance records, the G1, G3a and R1 verification reports,
  the frozen strategy and tolerance file, and the FLUX R1 spec, shared
  Qwen3/VAE spec, tensor mapping and tracked FLUX fixtures. Consulted Cargo
  registry metadata and MLX Rust binding API declarations for backend use.
  Read the retained G5a converted weights and bundled tokenizer assets.
- Model source was `build/g5a-model-store`, opened read-only at the pinned
  G5a revision. No model downloads, target or reference implementation source,
  research workspace, reference tooling source, or client repository access.
  No accidental exposure observed. Full G3a and R1 tensor artifacts were
  absent from this checkout when work started.
- Used the committed Metal compiler wrapper and the G1 native dependency
  inputs already retained under this checkout's ignored `build/`.

| Approved input | Verified SHA-256 |
| --- | --- |
| `docs/specs/flux2-klein-4b.md` | `c86edfdcc3b5b0d24dfffec331ead0c3f7f598299bf18052587d9731f0858c2d` |
| `docs/specs/qwen3-and-vae.md` | `f3eb9ef2365315b0a78bb205aa576e3fb771a876ea661b018141be15d9d0d5ea` |
| `docs/specs/flux2-klein-4b-tensor-roles.tsv` | `febc5e45e49c6aa8e9412f00665712cf783fed0d73ffc5a31ea2ab5d464d52bb` |
| `docs/validation/G3-reference.md` | `1dee5f3df86b44de7a58552d1595ed107408a0941a5449df8ea609a2d02f3bd8` |
| `docs/validation/R1-block-reference.md` | `ad1f5f3aea0196f3e1238588af33dc6d1a6dc23ccdf8fd290842a251a3019d9c` |
| Original schema 3 `docs/validation/tolerances.toml` (historical input) | `aeff5b4b3bf4b7db3ad9051c8fb10ad5b00d278c49b07dc2c5d5f81e48697d25` |
| `docs/validation/verification-strategy.md` | `ff407cc6be0398df7fa672cd0ccfe26285c890feabaae11c2f7a1573fb278ee0` |
| `tests/fixtures/reference/flux2-klein-4b.json` | `139e76e99d2e383565cc1825380ce8792f5ad50f550b2c0a8af6830e1183adb4` |

The coordinator staged the approved G3a output in this checkout under
`artifacts/g3a/`. The implementation session rechecked the primary
manifest SHA-256
`7996601d271a67878815cf21d20ccc17ab1d14c7ef2cba6c1d338c466c8b6aba`
and verified the six FLUX tensor files and six FLUX PNGs used against the
manifest. Tensor and visual checks ran unsandboxed on the same reference
Mac. The implementation consumed only the staged outputs and tracked
handoffs within this checkout. See [G5b results](../validation/RESULTS.md).

For the independent build finding, the same implementation context
read the local G1 CMake release checksum and native configure receipts
and fetched the pinned CMake and native source archives explicitly into
ignored `build/`. The tracked `tools/native/inputs.lock` binds those
bytes. Fresh-target checks used the installed Rust and Xcode tools,
the verified local native inputs and the existing Cargo cache on the
reference Mac. The model comparison was compiled with the workspace
tests. No further model comparison was run.

### G5b tolerance decision and rerun

On 2026-12-06 the user, as decision owner, approved amending only the FLUX
pear `vae_decode.cosine_distance` trajectory bound from 0.004704911586340815
to 0.0061 and freezing the proposed FLUX teacher-forced bounds, including
zero at the scheduler steps. The new pear bound rounds 1.25 times the
measured 0.0049132967742. The bounded investigation found no documented
precision departure and observed drift accumulating from text conditioning
through denoising. All other trajectory values retained their original bytes.

The active schema 4 `docs/validation/tolerances.toml` has SHA-256
`a3845c574b124396498e89dc1b060bf6a72556f45299ac13645939a8f35024b2`.
The same implementation context reran the pure, synthetic GPU and model
acceptance tiers with the documented native setup on the reference Mac.
It used the verified G5a model store and approved G3a handoff from the
same checkout. The pipeline and distance calculations were held fixed.
All trajectory and teacher-forced checks passed for the three FLUX cases.
[Results](../validation/RESULTS.md).

## 2026-12-06 — G5c local daemon and CLI (IMPLEMENTATION)

- Session `g5c-daemon-cli-2026-12-06`, branch `m/g5c-daemon-cli` from
  `eb78cd2`. Implemented the public FLUX generation path and ran its own
  tests. Independent milestone review remains with Claude.
- The user authorized unsandboxed operation on the reference Apple M5 Pro
  Mac for Metal access. Project writes used this checkout and temporary
  test roots under `build/`. The retained G5a model store and G3a handoff
  were inputs. The session used the pinned native setup and offline Cargo
  builds. No model downloads occurred.
- Inputs read or exercised were AGENTS.md, README, PLAN, the requirements,
  ADRs 0001–0010, public schemas and conformance fixtures, verification
  and provenance records, existing Engine source and tests, native
  setup and public binding API signatures, the G1 oversized allocation
  test, the sanitized FLUX specification and G3a/R1 fixtures, and the
  G5a converted model and manifests. No research workspace, reference
  implementation source, or client repository was read.

| Handoff | SHA-256 |
| --- | --- |
| `docs/specs/flux2-klein-4b.md` | `c86edfdcc3b5b0d24dfffec331ead0c3f7f598299bf18052587d9731f0858c2d` |
| `tests/fixtures/reference/flux2-klein-4b.json` | `139e76e99d2e383565cc1825380ce8792f5ad50f550b2c0a8af6830e1183adb4` |
| `tests/fixtures/r1/block-inputs.json` | `6eed4f582521d0eb6da14143e2f11ee2d8abb23577a6f9d6b2d13acf8bdf2c68` |
| `artifacts/g3a/manifest.json` | `7996601d271a67878815cf21d20ccc17ab1d14c7ef2cba6c1d338c466c8b6aba` |
| Retained G5a `converted/manifest.json` | `7f91bd0b12d4c1736a12b7bded97f258ae05de2014d23227ebb13ef4b2fed420` |
| `docs/validation/tolerances.toml`, schema 4 | `a3845c574b124396498e89dc1b060bf6a72556f45299ac13645939a8f35024b2` |
| `tools/native/inputs.lock` | `dcd5865c2a0b3e7b87e402ed62f93cb6db222168ac3b86d87a4646a0a570aa06` |

### G5c review continuation (2026-12-06)

The same implementation session addressed Claude's B1 and N1 findings.
Inputs for the continuation were the supplied review, the G5c branch
and its ADRs, the public MLX Rust allocator API signatures, the pear
fixture and the retained read-only G5a model store. Verification
continued unsandboxed for Metal on the reference Mac with isolated
runtime and data roots in this checkout. The research corpus and
reference implementation source remained outside the session. The
schema 4 tolerance file retained its recorded SHA-256.

## 2026-12-06 — G6a Z-Image-Turbo model store (IMPLEMENTATION)

- Codex implementation on `m/g6a-zimage-store` from
  `f51e97edb69aeec1ce063ad288a951de5f8a6120`. The user approved the G6 plan
  on 2026-12-06. The implementation commit is named in [PLAN.md](../../PLAN.md).
- Inputs included repository instructions, README, PLAN, CHANGELOG, the
  requirements, G4 contracts and schemas, the existing store, CLI and
  runtime boundary, ADRs 0009 and 0011, the license inventory, the
  verification strategy and the approved handoff below. For compatibility
  verification the session read the retained G5a entry and CLI receipts.
- Model data came from the local read-only snapshot at
  `Tongyi-MAI/Z-Image-Turbo@f332072aa78be7aecdf3ee76d5c247082da564a6`
  and its cached Hub tree. The cached tree JSON at that revision had
  SHA-256 `32a3bf425cdc9eb37be7bf197633b5e3b57176b2790af0b25429585f28a71f1b`.
  The compiled Z-Image asset receipt at
  `crates/model-store/src/z-image-assets.json` has SHA-256
  `dadafa6ab7f578d8005b27c4bbe3265a50fe6503b8beb7a3a5697cfa7b4bc7eb`.
- Effective access was the workspace-write sandbox on the reference Mac.
  The session recorded no exposure to research materials, implementation
  source from target projects or client repositories. It performed no
  downloads or Metal workload. The full workspace run reported no Metal
  device during existing FLUX exact tests.

| Approved input | Verified SHA-256 |
| --- | --- |
| `docs/specs/checkpoint-assets.json` | `25ade4f23161eb7f3299696bd73bb1037fc31e20c85e3455dece3b98a3592d26` |
| `docs/specs/z-image-turbo-tensor-roles.tsv` | `6a2b6a82f4b753e2e36dc92307744029498c2513d8e5d1f0c043d478bc88e538` |
| `docs/specs/z-image-turbo.md` | `0e6fa05e0c07129f7af340e12d71a1b73c4aa73d8b5143e0f894d8a61a73833d` |
| `docs/validation/G3-reference.md` | `1dee5f3df86b44de7a58552d1595ed107408a0941a5449df8ea609a2d02f3bd8` |
| `docs/validation/R1-block-reference.md` | `ad1f5f3aea0196f3e1238588af33dc6d1a6dc23ccdf8fd290842a251a3019d9c` |

## 2026-12-06 — G6b Z-Image-Turbo BF16 pipeline (IMPLEMENTATION)

- Codex implementation on `m/g6b-zimage-pipeline` from G6a merge
  `fa12945`. The user authorized unsandboxed access on 2026-12-06 for
  Metal on the reference Apple M5 Pro. Work stayed in the Engine
  checkout, with ordinary Cargo cache access and generated evidence
  under ignored `build/`.
- Inputs were repository instructions, requirements, the plan, existing
  Engine code, G5b and G6a verification and ADRs, the sanitized R1 model
  contracts, tensor-role tables, fixture indexes, the frozen tolerance
  file, and the G3a handoff. The session read converted weights and
  tokenizer assets from the retained G6a store. FLUX verification used
  the retained G5a store. The stores and handoff were opened read-only.
- The session accessed no research workspace, reference or target
  implementation source, client repository, or Hugging Face model cache.
  There were no model downloads or accidental exposures.

| Approved input | Verified SHA-256 |
| --- | --- |
| `docs/specs/z-image-turbo.md` | `0e6fa05e0c07129f7af340e12d71a1b73c4aa73d8b5143e0f894d8a61a73833d` |
| `docs/specs/z-image-turbo-tensor-roles.tsv` | `6a2b6a82f4b753e2e36dc92307744029498c2513d8e5d1f0c043d478bc88e538` |
| `docs/specs/qwen3-and-vae.md` | `f3eb9ef2365315b0a78bb205aa576e3fb771a876ea661b018141be15d9d0d5ea` |
| `tests/fixtures/reference/z-image-turbo.json` | `a3403885cbc5c12ca337508116d4de86f53c1e4ba6ad0579c88098b26835a838` |
| `tests/fixtures/reference/flux2-klein-4b.json` | `139e76e99d2e383565cc1825380ce8792f5ad50f550b2c0a8af6830e1183adb4` |
| `tests/fixtures/r1/block-inputs.json` | `6eed4f582521d0eb6da14143e2f11ee2d8abb23577a6f9d6b2d13acf8bdf2c68` |
| `artifacts/g3a/manifest.json` | `7996601d271a67878815cf21d20ccc17ab1d14c7ef2cba6c1d338c466c8b6aba` |
| Retained G6a Z-Image `converted/manifest.json` | `a463f8a4aef18858cf390d828308a9affc9f6d4fc51a05c0d18cf5b99b3904d2` |
| `docs/validation/tolerances.toml`, schema 4 | `a3845c574b124396498e89dc1b060bf6a72556f45299ac13645939a8f35024b2` |
| `tools/native/inputs.lock` | `dcd5865c2a0b3e7b87e402ed62f93cb6db222168ac3b86d87a4646a0a570aa06` |

See [G6b results](../validation/RESULTS.md#g6b--z-image-turbo-bf16)
for the numerical stop and measurement evidence.

### G6b independent review continuation (2026-12-06)

The same unsandboxed IMPLEMENTATION session addressed Claude's B1 and
B2 findings. It read the review, the existing branch and local result
logs, the sanitized R1 contract and fixture index, and the approved
G3a files. The FP32 diagnostic used only the original transformer
shards in the verified G6a store, read-only. BF16 acceptance read the
existing G6a and G5a conversions. The R1 full block artifacts were
absent from this checkout. Only the tracked R1 fingerprints were
used. No reference implementation source, research workspace,
client repository or Hugging Face model cache was accessed. Scratch
probes and logs stayed under `build/`.

The original Z-Image spec hash is recorded above. The amended local
precision wording has SHA-256
`d879a5b7b9c0aa988c005da5970647dad25b7e6dd805e2390c6d6204d1e9dd6f`.
The approved G3a manifest, R1 index and frozen tolerance file retain
their recorded digests. See [review results](../validation/RESULTS.md#g6b-review-follow-up).

### G6b bisect continuation (2026-12-06)

The same IMPLEMENTATION session investigated Claude's changes-required
review of `cebf122` and `0b40695`. Detached source copies under
`build/g6b-bisect/` were populated from tracked Engine revisions.
The runs used the pinned, offline native build and the same reference
M5 Pro with unsandboxed access for Metal. The G6a store and G3a
handoff remained read-only. The FP32 comparisons used original
transformer shards from that verified store. The session read Engine
source, the tracked R1 index and validation report, G3a capture
metadata and tensors, and prior local evidence. It did not access
the isolated research workspace, reference implementation source,
client repositories or the Hugging Face model cache.

The research-owned Z-Image spec was restored byte-for-byte to
`0e6fa05e0c07129f7af340e12d71a1b73c4aa73d8b5143e0f894d8a61a73833d`.
The original G3a manifest, R1 index and schema 4 tolerances retain
their recorded digests. [Bisect and final verification](../validation/RESULTS.md#g6b-bisect-and-final-verification).

### G6b schema 5 decision (2026-12-06)

The same IMPLEMENTATION session applied the user’s “Widen both, freeze
all” decision relayed by Claude. It checked the approved round-3 table
and local MLX acceptance receipts, used the existing offline stores and
G3a handoff read-only, and reran both model suites with unsandboxed
access for Metal. The research spec and research workspace were outside
the change. Schema 5 has SHA-256
`34d995368c5d3f504f8d4743e8dbb64453eb4f72c285ab8468037cba0d2a234a`. [Decision and verification](../validation/RESULTS.md#g6b-schema-5-decision-and-acceptance).

## 2026-12-06 — R2 Z-Image FP32 witness gap (RESEARCHER / SPECIFIER)

- Session `r2-research-2026-12-06` started on
  `r/r2-zimage-fp32-gap` from `69b4383bf1a3a9f4ab2a827f95c1d78591112811`
  on the user's instruction. The researcher used a separate worktree
  and context. G6c's checkout, branch and build products were read-only
  throughout this session.
- Inputs read were the repository instructions, README, requirements
  charter, PLAN, verification strategy, G6b results and ADR 0014,
  the Z-Image spec, the R1 report and fingerprint index, the G3a
  oracle harness and the G3a manifest, environment receipts and
  tensors. The session also read the relevant Engine denoiser and
  tensor helpers, G6b diagnostic receipts and the G6b FP32 attention
  harness. It ran the retained G6b diagnostic binary and used the
  verified G6a original transformer shards read-only.
- In the research corpus, the session read the pinned Z-Image
  transformer source snapshot, prior G3a replay notes and R1 capture
  tooling. It used the existing G3 oracle environment at PyTorch
  2.10.0, revision `449b1768410104d3ed79d3bcfe4ba1d65c7f22c0`,
  and Diffusers 0.37.1, with source pin
  `ad3a3afc3a4d3068bbb12f58129c855087ffc6d6`. The session inspected
  the cached Diffusers attention API and the pinned MLX 0.32.2
  Metal precision selection (revision
  `1f8e74e3f12f31365464a6867c6579f0e9b29d85`). The reference
  transformer came from the existing local snapshot
  `Tongyi-MAI/Z-Image-Turbo@f332072aa78be7aecdf3ee76d5c247082da564a6`.
  There were no downloads.
- GPU diagnostics ran on the reference Mac with CPU fallback disabled
  for the oracle and the shared GPU lock held for every model run.
  The local R2 directory retained 25 raw tensor files totaling
  8,775,748,366 bytes (8.17 GiB), plus receipts, operator traces, logs,
  research instrumentation and its detached Engine copy. This
  includes reference BF16 and FP32 observations, the nine-time BF16
  replay, Engine default FP32 block and substitution captures, and
  selected TF32-disabled output tensors. A local SHA-256 inventory
  covers the raw evidence. The scratch Cargo target was cleaned.
- Source access was intentional and confined to the research role.
  No accidental exposure or cross-role transfer was observed. The
  committed handoff contains derived measurements, tensor
  fingerprints and functional contracts. It contains no product
  implementation changes. The schema 5 tolerance file retains
  SHA-256 `34d995368c5d3f504f8d4743e8dbb64453eb4f72c285ab8468037cba0d2a234a`.

| Input or handoff | SHA-256 |
| --- | --- |
| G3a manifest | `7996601d271a67878815cf21d20ccc17ab1d14c7ef2cba6c1d338c466c8b6aba` |
| `docs/specs/z-image-turbo.md` | `2430f8aea7bff7dd99965cc3fa92a7b7c6d19543c3f86ec8097682002413ba06` |
| `docs/validation/R2-zimage-fp32-gap.md` | `592907d99090fe1973a07346fc913afc412efbec306e6f11fef6fd248c891418` |
| `tests/fixtures/r2/bf16-boundaries.json` | `c2649d5cc206bb1fd1428ff1ad97999fe5d75f668cf13ee7b793f4cc509c0179` |
| `tests/fixtures/r2/fp32-blocks.tsv` | `a44e260ac3594022d481ef310a1c03344f052ec2ba16d7ae6659a8a4458ac253` |
| `tests/fixtures/r2/fp32-first-evaluation.json` | `4777d8ff2901b31f3a7fee84b2889c6ef9ef3364b02bc8e8832786465a4fae72` |

### R2 round 2 (2026-12-06)

- The same RESEARCHER / SPECIFIER continued on
  `r/r2-zimage-fp32-gap` from the reviewed round-1 merge
  `c0d469dcf776f723625d4841b9720bcf7b1d45e8` after the user requested
  further investigation. Inputs read included the R2 findings,
  fixture indexes, retained capture tensors and diagnostic tooling,
  the G3a manifest, environment receipts, original and replay
  tensors, the pinned reference transformer and normalization
  implementation, and the Engine's denoiser and MLX interfaces.
- The reference ran in the existing pinned G3 oracle environment
  against the same local checkpoint. The MLX diagnostic used
  the read-only G6a original transformer shards and a detached
  research copy of the Engine at the round-1 merge. The main
  checkout, G6c branch and build products remained read-only.
  The session acquired no new dependencies or weights. Source
  access was intentional and confined to the research role, with
  no accidental exposure or cross-role transfer observed.
- Model-tier work ran on the reference Apple M5 Pro, 64 GiB,
  macOS 27.2.1 (26B131), with PyTorch 2.10.0, Diffusers 0.37.1 and
  MLX 0.32.2 via mlx-rs 0.34.0. All Metal model commands held the
  shared GPU lock. Lock pathname turnover briefly overlapped two
  CPU-only probes. The auxiliary probe was stopped, the queued
  commands were restarted with an inode check, and the CPU replays
  were repeated serially. Both full CPU outputs matched
  byte-for-byte for every case.
- The local `research/r2/round2` directory retained 43 raw tensor
  files totaling 2,772,465,562 bytes (2.58 GiB), plus receipts,
  logs and research instrumentation. The tensors include selected
  first-image-refiner, joint-block and final-layer observations,
  attention length inputs and FP64 targets, and the full-evaluation
  outputs. A local SHA-256 inventory covers the evidence. The
  scratch Cargo target was cleaned. The G3a manifest and schema 5
  tolerance hashes retain their round-1 values.

| Round-2 handoff | SHA-256 |
| --- | --- |
| `docs/validation/R2-zimage-fp32-gap.md` | `4003124cdf1621c40b986cda16ead27ecdd0749993ee447a4d9149d525ff98bb` |
| `tests/fixtures/r2/fp32-round2-blocks.tsv` | `1b7712e3d46cae27f89514bb9883bc24cf81555caaccf6c6b9226c55a9e49723` |
| `tests/fixtures/r2/fp32-round2-summary.json` | `5ccfd626d3ee4a3d004b3cf93bc63717d3c3966fc8819465571e4fa6c3f10d1f` |
| Local round-2 evidence inventory | `ac060d670b0bf79f4f1fff2ecdd5cf88db03d50c60d5108944b840b55047d550` |

## 2026-12-06 — G6c implementation session

- **Session ID.** `g6c-implementation-2026-12-06`.
- **Role and scope.** Implementer/tester for G6c on `m/g6c-zimage-serving`
  from `c0d469dcf776f723625d4841b9720bcf7b1d45e8`. The user authorized
  unsandboxed access for Metal work. GPU commands use the shared GPU lock.
- **Inputs.** User assignment, AGENTS.md, README, PLAN, relevant runtime
  and acceptance requirements, verification and ADR records, the Engine
  workspace sources and tests, project/Rust/Cargo skills, and the sanitized
  inputs below. The pinned G6a and G5a model stores were read-only inputs.
- **Boundary and exposure.** Product work stayed in the Engine checkout.
  No research workspace, reference source, research worktree or client
  source was opened. No new models were acquired. No accidental restricted
  exposure was observed.
- **Outgoing artifact.** Candidate and verification results are tracked
  in [PLAN.md](../../PLAN.md) and [RESULTS.md](../validation/RESULTS.md).
  The Engine-owned `tests/fixtures/g6c/pear-z-image.json` request has
  SHA-256 `d6d8b4b4ab9b04ea5440f73eab07f98775a1d003a4e12ea52a8447bef396db5a`.

| Received handoff | SHA-256 |
| --- | --- |
| `docs/specs/flux2-klein-4b.md` | `c86edfdcc3b5b0d24dfffec331ead0c3f7f598299bf18052587d9731f0858c2d` |
| `docs/specs/z-image-turbo.md` | `2430f8aea7bff7dd99965cc3fa92a7b7c6d19543c3f86ec8097682002413ba06` |
| `docs/specs/qwen3-and-vae.md` | `f3eb9ef2365315b0a78bb205aa576e3fb771a876ea661b018141be15d9d0d5ea` |
| `docs/specs/flux2-klein-4b-tensor-roles.tsv` | `febc5e45e49c6aa8e9412f00665712cf783fed0d73ffc5a31ea2ab5d464d52bb` |
| `docs/specs/z-image-turbo-tensor-roles.tsv` | `6a2b6a82f4b753e2e36dc92307744029498c2513d8e5d1f0c043d478bc88e538` |
| `docs/validation/tolerances.toml` | `34d995368c5d3f504f8d4743e8dbb64453eb4f72c285ab8468037cba0d2a234a` |
| `artifacts/g3a/manifest.json` | `7996601d271a67878815cf21d20ccc17ab1d14c7ef2cba6c1d338c466c8b6aba` |
| `tests/fixtures/reference/flux2-klein-4b.json` | `139e76e99d2e383565cc1825380ce8792f5ad50f550b2c0a8af6830e1183adb4` |
| `tests/fixtures/reference/z-image-turbo.json` | `a3403885cbc5c12ca337508116d4de86f53c1e4ba6ad0579c88098b26835a838` |

## 2026-12-08 — R3 quantization research session

- **Session ID.** `r3-quantization-research-2026-12-08`.
- **Role and base.** RESEARCHER / SPECIFIER for R3, on
  `r/r3-quantization-bars` from `2165041`. Scope is reference measurement,
  specification and sanitized handoff under GOV-001/002.
- **Repository inputs read.** AGENTS.md, README, PLAN, GOV-001/002 and
  MOD-005, the clean-room process and prior session records, the model
  and asset specifications, G3a verification, the verification strategy,
  frozen schema 5, and the G3 reference observer and metric tooling.
  The G3a manifest and archived BF16 captures supplied the source
  initial samples and baseline comparisons. Earlier research-side G3a
  replay notes and R2 probe notes were consulted for the capture context.
- **External inputs read or executed.** Published Apple MLX 0.32.5
  affine and quantized matmul documentation, WWDC25's MLX overview,
  MFLUX model and common reference documentation including release
  `0.24.0` (`8a7fd0a486635f670ef90e02efe1c051ed3f133c`) and its PyPI
  receipt. The installed Diffusers 0.43.0, Transformers 5.26.0, PyTorch
  2.15.0 and MLX 0.32.5 libraries were exercised through their callable
  interfaces from the read-only local reference environments. The local
  Hugging Face snapshots were the G3a revisions listed in the findings.
  All 11 active checkpoint weight files matched their recorded SHA-256
  hashes. No dependencies or weights were acquired.
- **Execution boundary and exposure.** The user confirmed unsandboxed
  GPU access on 2026-12-08. Every model or Metal probe command held the
  shared GPU lock pathname. A pathname turnover put one Z-Image BF16
  repeat and a concurrent G7a check on different lock inodes. R3 stopped
  its process, excluded that capture and required the held inode to match
  the current pathname for the replacement and remaining runs. Research
  instrumentation and raw captures remained under `research/r3/`. G7a's checkout and build outputs and the
  Benchmark environments and stores were left unmodified. No Engine
  product code was written for R3. No accidental restricted exposure or
  cross-role transfer was observed. Public target documentation was
  intentionally consulted in this research role.
- **Retained evidence.** The checksum inventory covers 387 local
  files totaling 3,182,928,586 bytes (2.96 GiB). It includes 90 matrix
  tensor and PNG pairs, three separate preflight pairs, six
  excluded overlap tensor files, synthetic CPU and Metal probes, run
  receipts, scripts, review sheets and derived metrics. Source checkpoint
  weights remain in the existing Hugging Face cache.

| Input or handoff | SHA-256 |
| --- | --- |
| G3a manifest | `7996601d271a67878815cf21d20ccc17ab1d14c7ef2cba6c1d338c466c8b6aba` |
| `docs/specs/checkpoint-assets.json` | `25ade4f23161eb7f3299696bd73bb1037fc31e20c85e3455dece3b98a3592d26` |
| `docs/validation/tolerances.toml` (schema 5) | `34d995368c5d3f504f8d4743e8dbb64453eb4f72c285ab8468037cba0d2a234a` |
| `tools/oracle/reference.py` | `3814695d40cea5bcdf6ebb0684cbc9e60a8a36dbf3b999abf403afba97541705` |
| `tools/oracle/summarize.py` | `e94bb34e644b9ea45261b742fd3b0a59b1f84776859e668379fbbb55205655cc` |
| `docs/specs/quantization.md` | `3e96f09f400dcbcf5dec162c7dd034131ab9bd6230b0e0cc152f0da5e84b69f3` |
| `docs/validation/R3-quantization-bars.md` | `fd3531a38ea41a749ec010a10ba9f485a0d3de45a6bc952aac0a36ac5d79fd0c` |
| Local retained evidence inventory | `7a9f44f93c8c668c7b1e24c35cb77ce222e2e93ac1568a61e0832a01cdc29717` |

## 2026-12-08 — G7a implementation session

- **Session ID.** `g7a-implementation-2026-12-08`.
- **Role and scope.** IMPLEMENTATION for G7a on `m/g7a-interfaces` from
  `2165041872819dec4096d865f02276aeadfc2063`. The user authorized
  unsandboxed access for Metal work. GPU commands use the shared GPU lock.
- **Inputs.** User assignment, AGENTS.md, README, PLAN, relevant requirements
  and ADRs, Engine code and tests, project/Rust/Cargo skills, G6a/G5a model
  stores and captured CLI receipts, R2 findings and the earlier Engine FP32
  replay log, the sanitized G3a inputs below, macOS `clonefile(2)`
  documentation and installed compiler diagnostics.
- **Boundary and exposure.** The model stores were read-only inputs. There
  were no model downloads or opens of the research workspace, protected
  worktrees, Benchmark repository or target reference source. An API web
  search unexpectedly returned unrelated crate source-result previews. No
  source pages were opened and no returned snippets were used in the code.
- **Outgoing handoff.** Engine-owned schema and synthetic fixtures below.
  See [PLAN](../../PLAN.md) and [RESULTS](../validation/RESULTS.md#g7a-store-evidence-and-lease-interfaces)
  for verification and independent acceptance status.

| Handoff | SHA-256 |
| --- | --- |
| Frozen `docs/validation/tolerances.toml` | `34d995368c5d3f504f8d4743e8dbb64453eb4f72c285ab8468037cba0d2a234a` |
| Received `artifacts/g3a/manifest.json` | `7996601d271a67878815cf21d20ccc17ab1d14c7ef2cba6c1d338c466c8b6aba` |
| Received `tests/fixtures/reference/flux2-klein-4b.json` | `139e76e99d2e383565cc1825380ce8792f5ad50f550b2c0a8af6830e1183adb4` |
| Received `tests/fixtures/reference/z-image-turbo.json` | `a3403885cbc5c12ca337508116d4de86f53c1e4ba6ad0579c88098b26835a838` |
| Outgoing `schemas/v2/evidence-bundle.schema.json` | `754d7ac522106e2a60166994b96d739027de0421614f4605a7ca4378fe78b046` |
| Outgoing `tests/fixtures/contracts/evidence/revision-2.json` | `c2b13bd750fb54c8c5022a8b72d3d30642fa6170daa89d2ce2897c632b31b39b` |

### Claude review follow-up (2026-12-08)

The same IMPLEMENTATION session used the review of `3a896f0` and the
user's revision 1 decision supplied in chat. The revision 2 job identity
change used the Engine's schema generator and synthetic fixtures. The
updated handoff has these hashes.

| Updated outgoing handoff | SHA-256 |
| --- | --- |
| `schemas/v2/evidence-bundle.schema.json` | `8d47a7dd41e77cd5ad85d39a235625bf04c7dcfdf23266c9274fb409b210e000` |
| `tests/fixtures/contracts/evidence/revision-2.json` | `21ff3a511183838ff073c2e3e1d964b7c4cbd0e6121163f2eb5c59b33c521df5` |

## 2026-12-08 — G8a implementation session

- **Session ID.** `g8a-implementation-2026-12-08`.
- **Role and scope.** IMPLEMENTATION for G8a on `m/g8a-memory` from
  `7c7e9c5`. The user authorized unsandboxed access for Metal work under
  `$RESUT_GPU_LOCK`. The shared file was absent, so GPU work is pending.
- **Inputs.** User assignment, AGENTS.md, README, PLAN, relevant Engine
  requirements and ADRs, Engine code and tests, project/Rust/Cargo skills,
  the two Engine pear request fixtures, the frozen G3a tolerance file and
  manifest checksums, local macOS command manuals and compiler diagnostics.
  The retained model store roots were checked for presence.
- **Boundary and exposure.** The model stores and G3a handoff remained
  read-only. There were no model downloads or opens of restricted
  workspaces, other checkouts or third-party source. No accidental
  restricted exposure was observed.
- **Outgoing handoff.** The measurement procedure and synthetic verification
  are recorded in [RESULTS](../validation/RESULTS.md#g8a-bf16-memory-reduction).

| Input or handoff | SHA-256 |
| --- | --- |
| Frozen `docs/validation/tolerances.toml` | `34d995368c5d3f504f8d4743e8dbb64453eb4f72c285ab8468037cba0d2a234a` |
| `artifacts/g3a/manifest.json` | `7996601d271a67878815cf21d20ccc17ab1d14c7ef2cba6c1d338c466c8b6aba` |
| `tests/fixtures/g5c/pear.json` | `a6f748978b0b42efb1185429209570a0a5e95df6396d4b3f91c197343d60b9b9` |
| `tests/fixtures/g6c/pear-z-image.json` | `d6d8b4b4ab9b04ea5440f73eab07f98775a1d003a4e12ea52a8447bef396db5a` |
| `tools/native/measure-daemon` | `1643e9950c3a81464afb62a91ccc5c3bf78c7e6acf7f54aeb14a9ff4ea0df64c` |
| `tools/native/daemon-footprint.c` | `9a1d601630d642935f93d6dcf59f2153193b6248a17144f2197fc5fe051fccc9` |

### Resumed implementation

The coordinator reported restoration of the shared lock. Acquisition used
`lockf -n -k` for the daemon measurements, synthetic GPU probes and opt-in
tests. The lock inode matched before and after the measurements and suite.
The baseline was a clean build of `7c7e9c5`. The checked candidate was
`03e7353d6767e10903f182877faf2a9dce62e9ca`.

Additional inputs included the sealed converted shards in both retained
stores, the approved G3a stage and reference tensors from
`artifacts/g3a/`, local generated MLX API documentation, macOS SDK API
declarations, and the Engine's baseline and experiment measurements.
An API search returned unrelated source-result previews. No source pages
were opened and the previews did not inform the code. The implementation
used the documented APIs and synthetic Metal and MLX probes. The stores
stayed read-only and no research workspace or other checkout was used.

Small raw receipts, numerical comparisons and test records are retained
in ignored `artifacts/g8a/`. The baseline and candidate G3a metric rows
have the same digest.

| Outgoing handoff | SHA-256 |
| --- | --- |
| `tools/native/measure-daemon` after the lock fix | `da54b973f296d1497e70a7b5bd6dbf9314b0115167e654566bb7bf7281f3c797` |
| `crates/flux/src/mapped.rs` | `84bc283ae460a84b094f6e00ec0ea4bdec89aa076ee685198a12a30831d499ca` |
| `artifacts/g8a/baseline-klein.jsonl` | `7073c45b18850e9bd5996a2f9fc950f0ab4ecbbf094e57d0a6a8cb64eece98eb` |
| `artifacts/g8a/baseline-z-image.jsonl` | `6fcc9e5c55f2e8e2cf3309f57cb2ff5018ba0fcfdac8872bf9be2fed6387a4b2` |
| `artifacts/g8a/candidate-klein.jsonl` | `bf249f40d49ec05952fa008f8f527c292876f9fcb537fcd87be7ac44eb12fd93` |
| `artifacts/g8a/candidate-z-image.jsonl` | `48acbc77c4f857c332b99bcc720b3fd6b453917335d59399ca6770b18ef5d272` |
| `artifacts/g8a/g3a-{baseline,candidate}.metrics` | `483e315c081683dc1e684f7641bca4e13491628cc9a188c0aae8266765f3c93d` |
| `artifacts/g8a/daemon.log` | `81d28559a166c05d15e9ba29f90aa4ed61311d558a8619afd395b62fb56e1199` |

## G7b implementation session, 2026-12-08 UTC

- **Session ID** `g7b-implementation-2026-12-08` (project register identifier).
- **Role and scope.** Codex implementer and tester for OBS-001–009 on
  `m/g7b-observability`, from G8a main `bba0e28`. Threshold commit
  `48e30e1`, first implementation `beaabe6`, stopped candidate `813f962`.
- **Inputs.** User assignment, Engine project instructions, G7b plan and
  Benchmark rule, OBS-001–009, README, Engine Rust code and Cargo manifests,
  revision 1 contracts, native commands, Engine path and retention ADRs,
  pinned pear requests, retained model stores and the frozen G3a tensors,
  tolerances and G8a metric ledger. Applied the project, Rust and Cargo skills.
- **Access boundary and exposure.** The 2026-12-08 user authorization allowed
  unsandboxed use for Metal. GPU runs used the existing `$RESUT_GPU_LOCK`.
  Both retained model stores and the G3a handoff served as read-only inputs.
  No model downloads, dependency additions, research workspace reads,
  third-party source reads or other repository access occurred. No accidental
  restricted exposure was observed.
- **Disposition.** Minimal Z-Image exceeded the warm-time threshold in
  the local development run. The candidate is recorded as `needs-user`
  with [results](../validation/RESULTS.md#g7b--instrumentation-build-variants-and-telemetry).
  Raw receipts are retained under ignored `build/g7b/`.

| Input or handoff | SHA-256 |
| --- | --- |
| `docs/validation/tolerances.toml` | `34d995368c5d3f504f8d4743e8dbb64453eb4f72c285ab8468037cba0d2a234a` |
| `artifacts/g3a/manifest.json` | `7996601d271a67878815cf21d20ccc17ab1d14c7ef2cba6c1d338c466c8b6aba` |
| G3a metric rows from `beaabe6` and G8a | `483e315c081683dc1e684f7641bca4e13491628cc9a188c0aae8266765f3c93d` |
| `docs/adr/0017-observability-builds.md` | `f7a4f45303a5752f734ba5af57e30660f9f4db698b4d564c3ef5d84ef4c8d233` |
| `tools/native/measure-daemon` | `7815c02e02d8d7925c40e21adda875a631eb3e6ddd669be29f66282eabfc63b6` |
| G8a Klein cohort | `30328f836c970bed0c391b5270115129f47d11dc81bf22f8aec5ed3a79a54a58` |
| G8a Z-Image cohort | `ebd396b02051f6ef3dbe824c0a002e92b6ec675fa3c38f683884029599c530af` |
| G7b Minimal Klein cohort | `cf468544c671cabb84ba5f181f03654a285f00b4ca1f13e920dcdb35d8786907` |
| G7b Minimal Z-Image cohort | `b1e9e17c222d95986de7a47fdeb6deb62dd627d3ada16dbb1d04883012148380` |

### Reviewer-authorized continuation

The same implementation context resumed under the corrected paired budgets
in `8964713`. The clean G8a and `813f962` release pairs were used for
the interleaved check and sequential development cohorts as recorded in
[RESULTS](../validation/RESULTS.md#g7b--instrumentation-build-variants-and-telemetry).
The full README GPU tier and cross-version CLI and retention checks ran
on `813f962`. The combined G3a metric digest matched the earlier
recorded digest. Cohort receipts remain under ignored `build/g7b/`.

| Receipt | SHA-256 |
| --- | --- |
| `abba-A1.jsonl` | `562886fdd52344f156aba1b6567c8c72ebc84bd393bac3ee7e5da7d39b1afa8a` |
| `abba-B1.jsonl` | `1e46d69561011cf6cdc01365bc16177525a07482727e35d2a2ad81ecab1aa8c9` |
| `abba-B2.jsonl` | `5482e8e6c015a09b340805fbc5ab6fada08502c1b355aa9d0b9124bea762aee5` |
| `abba-A2.jsonl` | `cc67bf5fb21dddb8dc985dbca9f4c02895960347e65d99e0174bd75f886214e9` |
| `standard-klein.jsonl` | `422a03b242050ecfd2a32a0bd5672d9e379fa22a9e0e937657895ca3699abe31` |
| `standard-z-image.jsonl` | `74776d2117db91a23404fb50a1218f693b8f9d2515676cebc56553b1360099fc` |
| `observable-klein.jsonl` | `c0e74e78a4f0d60291f43d9dbc247a99580979447758316a26b558c17aba8fdc` |
| `observable-z-image.jsonl` | `d13dd09a86153eb8fc64ba2e0e2486017a84d8fa6411bfcf82ddf81b12c9fe3e` |
| `research-klein.jsonl` | `3c72ae3ac34157fdda6354a350639af96031954857067f28c89e80cd2820e359` |
| `research-z-image.jsonl` | `4f7621b4445f760eb34fbc01bf07c4324c788342154dc4802bdb659aa3ba4174` |

## G7c implementation session, 2026-12-14 UTC

- **Role and scope.** Implementation and testing of MCP-001–006 and
  OBS-002/008 on `m/g7c-mcp` from Engine main `22cd917`. Candidate
  `f1c789e7f1f8bcf8bf77feab15b1ab1a490aca73`.
- **Inputs.** User assignment, Engine project instructions, G7a/G7b
  records, G7c and the Benchmark rule, requirements and REF-16, the
  MCP 2025-11-25 transport, lifecycle and tools specification, Engine
  Rust and toolchain files, evidence schemas and fixtures, ADRs 0002,
  0006, 0007 and 0017, pinned pear request, frozen numerical handoff,
  and retained G7b correctness receipts. Applied the project, Rust and
  Cargo skills.
- **Access boundary and exposure.** The user authorized unsandboxed Metal
  verification for G7c on 2026-12-14. GPU work used the shared
  `$RESUT_GPU_LOCK`. Retained model stores, G3a artifacts and the three
  supplied Benchmark exports were read-only inputs. This session did
  not read research material, third-party source, other worktrees or
  the Benchmark repository. It did not download models. No restricted
  exposure was observed.
- **Disposition.** Candidate passed the pure, reference GPU and
  stopped-daemon acceptance checks and the predeclared overhead gate.
  See [G7c results](../validation/RESULTS.md#g7c--read-only-mcp-server).
  MCP-006 analysis and milestone approval remain with Claude.

Manifest cohort and trial-ledger hashes below cover the concatenated
SHA-256 lines in filename order, with just the hex digest and newline
on each line.

| Input or handoff | SHA-256 |
| --- | --- |
| `schemas/v1/evidence-bundle.schema.json` | `5054ba072a8e6c227d80b66e163333b959b991aea6011358d1b420a6860585a8` |
| `schemas/v2/evidence-bundle.schema.json` | `8d47a7dd41e77cd5ad85d39a235625bf04c7dcfdf23266c9274fb409b210e000` |
| `schemas/fixtures/evidence-bundle.json` | `27d877c1dccbd31f9612753145b195dc3f73e65e3d22d1d30bbc2f0c315376e1` |
| `tests/fixtures/contracts/evidence/revision-2.json` | `21ff3a511183838ff073c2e3e1d964b7c4cbd0e6121163f2eb5c59b33c521df5` |
| `tests/fixtures/g5c/pear.json` | `a6f748978b0b42efb1185429209570a0a5e95df6396d4b3f91c197343d60b9b9` |
| `docs/validation/tolerances.toml` | `34d995368c5d3f504f8d4743e8dbb64453eb4f72c285ab8468037cba0d2a234a` |
| `artifacts/g3a/manifest.json` | `7996601d271a67878815cf21d20ccc17ab1d14c7ef2cba6c1d338c466c8b6aba` |
| G7b Klein Minimal exported manifests | `7b7280c5840c691bbd479aacd9ffc200c9349eaf3928c7fcfeb1d05ee2205a6d` |
| G8a Klein exported manifests | `8bd09a379de92ccd7c1fdc2979fe93952239e6a24dbafe00ee516747147b7393` |
| G8a Z-Image exported manifests | `502c4c9d0487dcb0b459e6ec2ac0472b364c49053f8d2b6705a46318357ba605` |
| G7c G3a numerical ledger | `483e315c081683dc1e684f7641bca4e13491628cc9a188c0aae8266765f3c93d` |
| G7c MCP release executable | `7334d0a894544716d8e4b18e176a4a73baf86e57749f0d2f08cef249e2338184` |
| Observable build receipt | `5b50fd6aaba68c70ad2ee5d8db629e9a77beef3859485ba5d4c8afafc0eae0fb` |
| OBS-008 trial ledgers | `46549ee22387bf952f2c92217d40c5ada835124711d9d031aa074f03f103e687` |
| OBS-008 comparison receipt | `84c41d1528a4720016ab9f1a9734c77e83fd42bb5c0d8a8ae302035fb2951f6c` |
| MCP query load receipt | `186eb2991a06121542e9990f7e637b658eae401cf05358f4aa601b2ba33c8054` |
| MCP process kill receipt | `5ba17a530302f8f37d7a6fcd6eba3ae87a363675dda8f2619b265cdd8730f2e7` |
| Daemon-stopped MCP receipt | `9d7ee02c02329238b3b0165d298dc0f1b779e855cdba70a0eef2e105d0732429` |

## G8b implementation session, 2026-12-14 UTC

- **Role and scope.** Implementation for G8b, MOD-002/005 and OD-04, on
  `m/g8b-q8` from `cdf3a94`. Transcribed the user's frozen 8-bit
  ceilings in `0dd7339`, declared measurement thresholds in
  `cde18c8` and ran the in-memory qualification probe.
- **Inputs.** User assignment, Engine project instructions, PLAN current
  state, Benchmark rule, R3 freeze and G8b/G8c record, G8a/G7a/G7b
  records, MOD-002/005, OD-04 and requirements §§2/15, Engine ADRs,
  Rust and toolchain files, sanitized R3 quantization and R1 role
  tables, G3a contract, fixture manifests, tensors and retained BF16
  stores, and the G7c Engine numerical ledger. Consulted the public
  MLX affine and packed matmul APIs and applied the project, Rust and
  Cargo skills.
- **Access and exposure.** The user authorized unsandboxed Metal
  verification on 2026-12-14. Each Metal command used
  `lockf -k "$RESUT_GPU_LOCK"`. Both retained stores and the G3a
  handoff were read-only inputs. An API search returned incidental
  unrelated snippets, and compiler diagnostics exposed public Rust
  API declarations. No target implementation source, research
  workspace, other worktree or Benchmark repository was opened. No
  model download or dependency change was needed.
- **Disposition.** BF16 G3a passed with an identical ledger. Klein
  8-bit boat exceeded frozen free-running ceilings. G8b entered
  needs-user and 8-bit remains unavailable.
  [Results and images](../validation/RESULTS.md#g8b--8-bit-qualification-stopped).

| Input or handoff | SHA-256 |
| --- | --- |
| `docs/specs/quantization.md` | `3e96f09f400dcbcf5dec162c7dd034131ab9bd6230b0e0cc152f0da5e84b69f3` |
| Klein tensor-role table | `febc5e45e49c6aa8e9412f00665712cf783fed0d73ffc5a31ea2ab5d464d52bb` |
| Z-Image tensor-role table | `6a2b6a82f4b753e2e36dc92307744029498c2513d8e5d1f0c043d478bc88e538` |
| `docs/validation/R3-quantization-bars.md` | `a4e56c4e72f56faf5feb9417d026ce9d6ad4857168c87e64f4f783bd4cc0aa70` |
| `docs/validation/G3-reference.md` | `643c3139a7d8e7094c356ee8ba3247e2e24f1beb23a8db2b234a3f2b25d5e7e7` |
| `docs/validation/tolerances.toml` | `d81f1bc6e1cac33ae1e3991e3ebabac5728bb7152b1efdfef91d6f172600c3fb` |
| `artifacts/g3a/manifest.json` | `7996601d271a67878815cf21d20ccc17ab1d14c7ef2cba6c1d338c466c8b6aba` |
| Klein BF16 conversion manifest | `7f91bd0b12d4c1736a12b7bded97f258ae05de2014d23227ebb13ef4b2fed420` |
| Z-Image BF16 conversion manifest | `a463f8a4aef18858cf390d828308a9affc9f6d4fc51a05c0d18cf5b99b3904d2` |
| [`drafts/g8b/qualification.patch`](https://github.com/brampf/resut-engine/blob/swift-migration-evidence/drafts/g8b/qualification.patch) | `c39f033b9eeef71e2275cc766a06a5251d9e4af72a228901daaef41c962546d9` |
| `build/g8b-checks/bf16-g3a.metrics` | `483e315c081683dc1e684f7641bca4e13491628cc9a188c0aae8266765f3c93d` |
| `build/g8b-checks/q8-synthetic.log` | `9bf417689407e7b454dd2a6742db2ac94fbf8ef6a9fddb1ef7fe32eee7e449b4` |
| `build/g8b-checks/q8-paired.log` | `bb71a071cc9033de22ea6045f3a8eb37b7ecb914a1f6583573b39a2ad8f22e4f` |
| `build/g8b-blind-review/index.json` | `7f6467472c062f3c7dee8f91adc8243ec48c332eb8a6e6062d17dcc91a688b00` |
| `build/g8b-checks/image-key.json` | `709a1a9aec93e2c26f4c306a1f55818dc2af8b53b82c24a5e6e99a8ee021bb89` |

### G8b bounded continuation, 2026-12-14

- **Role and authorization.** Same implementation role on `m/g8b-q8`
  from `fce02df`. The user approved “Yes, investigate” for the frozen
  stop and authorized the same unsandboxed Metal session.
- **Inputs.** The previous Engine probe, G3a handoff and retained
  read-only stores, role tables, quantization contract, schema 6, the
  sanitized R3 measurements and the user's report of Claude's blind
  review. The analysis used the MLX public affine operations. R3 raw
  captions and activations remained outside this session's inputs.
- **Access.** All model and Metal commands held `$RESUT_GPU_LOCK` with
  `lockf -k`. The version check used checksum-verified public MLX and
  MLX Metal 0.32.5 binary wheels and an isolated standalone CPython
  3.13.18 runtime under ignored `build/g8b-investigation/`. It exercised
  public APIs as a black-box check. The session opened no third-party
  source files, other worktree, Benchmark repository or research
  workspace. No model was downloaded and no project dependency was
  added.
- **Disposition.** Complete paired model matrix, two fresh processes
  for each Klein repeat case and a 100-layer cross-version comparison.
  Retained raw captures (5.5 GiB) and receipts under ignored
  `build/g8b-investigation/`. The updated randomized index and separate
  key remain in their original locations. 8-bit remains unavailable.
  [Measurements](../validation/RESULTS.md#g8b--8-bit-qualification-stopped).

| Input or handoff | SHA-256 |
| --- | --- |
| Frozen tolerance file | `d81f1bc6e1cac33ae1e3991e3ebabac5728bb7152b1efdfef91d6f172600c3fb` |
| Investigation probe diff | `29d24d5bb13d521620278d7badb04209cc2d3eb33bbded86e0de85bac61c67f8` |
| Full matrix log | `77dd939a75ed27423de7f646d2c5b2991a04029141475d14092af022d11dd52b` |
| Matrix TSV | `8f8ebfdf6024120d82ce9c951fa045a80d95ab3e31c836b78333f02c31e82a37` |
| Exceedance TSV | `5184be8b7f28e3f76790bc1e7fd45d96056f965b668d9a0f90377b4e86756a17` |
| Boat first-step localization log | `26e74c08a6570f389e3201ba5c71c56c2ac105737c905bc70c63ece9ab455336` |
| Boat capture checksum inventory | `a2a1170c965bcc6a529a222f28653a95274c9f944c03e2c06ef4625eeb5b0ca5` |
| Cross-version check script | `89b81a570610f4b7e71c7289d4d0db0ca2f628831b6815aa29f4df7594e7b570` |
| Cross-version per-layer log | `59dd626f8ddd36a2f9b77e9bcc4aaf9798f5c4076f61dbd7d90e56b94b037ae8` |
| Klein boat repeat receipt, both runs | `cc090503584771d1918a3ed1d21d4b7166ff66a747f7a67b56986c5fa6ee6eed` |
| Klein pitcher repeat receipt, both runs | `4843a72c5bee317cf5369b316151d32c24a401112276391442569d4e3df0187d` |
| Updated randomized PNG index | `bded0e031243570367a32f5e6aba4535d573013b52fc5bcf6b2becbc5605d273` |
| Updated mode key | `2061aa19d2492bea18e74e8786e4c27322c8cbe503c0bcfabe6a6d29edf9534c` |
| CPython 3.13.18 standalone archive | `137a78fae17e63f1e099bb4efb721bcdd71325ad56bb2d548611a641e794f26f` |
| MLX 0.32.5 macOS 27 arm64 wheel | `5d7269c4472c5c784a979e0a9cbf7fa15727c959cf5dde279aa9cb999e80134b` |
| MLX Metal 0.32.5 macOS 27 arm64 wheel | `4dc95a2960b5431ceb8f6a1bd7621449c09b71c43a4b864c92dbbf7ec8e01570` |

### G8b production continuation, 2026-12-14

- **Role and authorization.** Same implementation role on `m/g8b-q8`
  from `d9a47ba`. The user approved “Amend exceeded bars” and retained
  authorization for unsandboxed Metal. The amendment commit is
  `69fb176` and the production candidate is `fb8b7cd`.
- **Inputs.** The previous implementation and investigation evidence,
  the user's review report and decision, Engine project guidance, the
  sanitized R3 profile and G3a handoff, role tables, manifests, the two
  verified read-only BF16 stores and the prior serving PNG receipts.
  Production reused the pinned native and Cargo dependencies.
- **Access.** All model and Metal commands held `$RESUT_GPU_LOCK` with
  `lockf -k`. Conversion imported the original assets into separate
  ignored `build/g8b-model-store/`. The G3a handoff and retained
  stores were read-only. No models were downloaded and no research
  workspace, other worktree, Benchmark repository or third-party
  implementation source was opened.
- **Disposition.** The production release model suite passed schema 7
  and reproduced every investigation observation and PNG digest.
  Independent BF16 verification reproduced the prior ledger byte for
  byte. [Verification and measurement details](../validation/RESULTS.md#g8b--production-8-bit-quantization).

| Input or handoff | SHA-256 |
| --- | --- |
| Frozen schema 7 | `af155ce73a5287c9f23fbc28635f08f4f8d076da1aa35d5d5c24b401b292e03a` |
| Klein conversion reply | `58aaac7907354ab9c76a6f842398b147087fbb50d7e34e4005d62d5d9452e92e` |
| Z-Image conversion reply | `ea070e843ea441a383eba4ac50fc12124ea40a2fdfc229c481602f8c46933143` |
| BF16 G3a replay ledger | `483e315c081683dc1e684f7641bca4e13491628cc9a188c0aae8266765f3c93d` |
| Production paired model log | `ef96407dbacdfd6efaacbd3f0ad3a43104e9c926c398f561faf9f7ab73278418` |
| Comparison against investigation | `db6e457805a5370e7e9c330127571881c0c06e0bee97b53e8e82a2bd2159d8bf` |
| Candidate Standard CLI | `94c131621405767277585e951aa4ae7c4e9c4b885352df2fc15124d7aa0f763b` |
| Candidate Standard daemon | `216539ebfb6e388f6584ca051c31ce024f28c7def0f13718286f1e08d1e39ebe` |
| Release daemon GPU suite | `8c746df3436def5beabbe741cbeed5d01cb52011a4eb363a1442fa9263143540` |
| Same-build Klein BF16 cohort | `bf74cae3b46e71c1d2dfda35a6952b5b8733a591ecbc96254ea645cce5b249a8` |
| Same-build Klein 8-bit cohort | `e6b2f878db00f9fff808a5d2c6950c68c374cf3ebbefa540a12f2e2b34367e97` |
| Same-build Z-Image BF16 cohort | `8bd67766a7753cd6c262c739603b5b86f68f83e9c8571e985f70acb48d00cd23` |
| Same-build Z-Image 8-bit cohort | `6a52ceac83a2bc87d1094c0e2b01824074396109c6992a72beeb7ef006eb90e6` |
| Main baseline Standard CLI | `8ac58562901621ccee4badd798047ca65296cc2f3eac8091b8dc28d5f2cc09c3` |
| Main baseline Standard daemon | `25c9a637692e93cd5dffe321834ee8dff119971ce65a469c0636cb4b75a2866f` |

### G8c, 2026-12-14

- **Role and authorization.** Implementation on `m/g8c-q4` from
  `57636f3`. The user approved unsandboxed Metal and “Gate on fixed
  inputs and images.” Schema 8 is `1089f08`. The implementation
  candidate is `ead823a`.
- **Inputs.** Engine project guidance, PLAN current state and R3/G8b
  decisions and records, requirements MOD-002/005, OD-04 and §2/§15,
  ADRs 0016/0017/0019, the sanitized R3 profile and ceiling tables,
  the approved G3a manifest and fixture tensors, and the G8b
  implementation logs, PNG digests and receipts. The session reused
  the pinned native toolchain and Cargo dependencies.
- **Access.** All Metal commands used `lockf -k "$RESUT_GPU_LOCK"`.
  Conversion used pinned original assets from the retained Engine
  stores and wrote a separate `build/g8c-model-store/`. The retained
  BF16 and 8-bit stores and `artifacts/g3a/` were read-only inputs.
  The first two cohort compiler invocations inherited the system
  temporary directory. Later invocations used checkout-local temporary
  storage. No model downloads, research workspace reads, other worktree reads,
  Benchmark repository reads or third-party source exposure.
- **Disposition.** [Production checks and measurements](../validation/RESULTS.md#g8c--production-4-bit-qualification).
  The review index and key are separate. Independent R3 image review
  and Benchmark comparisons remain with the milestone reviewer.

| Input or handoff | SHA-256 |
| --- | --- |
| R3 affine quantization profile | `3e96f09f400dcbcf5dec162c7dd034131ab9bd6230b0e0cc152f0da5e84b69f3` |
| R3 quantization bars | `2273896d1c7df404b90266a278b4e6bb76e28b290fe360d4c8837cdf4824f44c` |
| Frozen schema 8 | `943cfbc9d5df26c26bddc39e4b1aab0bd7b76c2590cc64387053c635a58736a3` |
| Approved G3a manifest | `7996601d271a67878815cf21d20ccc17ab1d14c7ef2cba6c1d338c466c8b6aba` |
| Klein 4-bit conversion reply | `7a07805e2eedc07622d254118b180721f3b468eeacac4ffed23de966cfd98583` |
| Z-Image 4-bit conversion reply | `8b43ab6654adcf459e79dbfc0bc26cb059126a0b9652298c0a4e227c628bae5c` |
| BF16 G3a replay ledger | `483e315c081683dc1e684f7641bca4e13491628cc9a188c0aae8266765f3c93d` |
| 8-bit paired ledger and image receipts | `aba2a2bd8811c79d322e1ff7d3fe490fbf450084e227a28b7cb7576d57dcdc21` |
| 4-bit paired model log | `480faa1ebd12c79fd537ec919fcd911f2175bea54af9e3211652dd2a18c16144` |
| Randomized image index | `c107ffb71c5c9bd2d91632690357f30ab087fc18bf0c4d391c54df8579f9b73f` |
| Separate mode key | `ed7dc6d5ebbc577edbf46e1eb1c7b8384f12d84df16d8bba6d083537be7144f7` |
| Candidate Standard CLI | `4be21a2143976793820c1788d538c8f43412069acb794dc5f6e0f2dcaa33eacf` |
| Candidate Standard daemon | `fe3df396606c6a29b024219e08e6b7e70d2aca62c74811e57a49768f5399873e` |
| Baseline Standard CLI | `2d259e350d6778a0e188705aa718c32b3cd7eebfb14277bbed3c8ba01c11a671` |
| Baseline Standard daemon | `5c7c4884661b1f5d01ee2fcb4f5224b0d7a45a79fefea259ee0a014c6b6a72a4` |
| Release daemon GPU suite | `f138799e56c4ca07be1b70b2f7703bfe11fefceb435ef2111b256f2a1b454057` |
| Same-build klein bf16 cohort | `dfe6e3ff2d6f643b30d56d9b743f5ec36c51ae19b9c8fc8d76a9f2c6a0e50276` |
| Same-build klein q8 cohort | `91d8fcfc3c01a8aa408311a981c95c14a74d6d49bcbf19e92d71e6bf1112b413` |
| Same-build klein q4 cohort | `d843d3605f25f779a63792d8c28369e44ead08664d6797304994ce9a43896e9f` |
| Same-build z-image bf16 cohort | `8241f01df441d8d04c4a7e73c6061b0d2008b0357f004951b0103e696ddff421` |
| Same-build z-image q8 cohort | `e5134f2172604a7de2286b7930a5348b7761f50e225bfca64320eb0cffdc0ef9` |
| Same-build z-image q4 cohort | `54d0f42134994eba426c1ecc7db6ae19ec4b30cf25a90262740127d2334a4962` |

### E3, 2026-12-14

- **Role and authorization.** Implementation on `m/e3-artifact-export`
  from `8b6179d`. The user authorized unsandboxed Metal acceptance and a
  push of the milestone branch to the private origin.
- **Inputs.** Engine project guidance, PLAN current state and E3,
  ADRs 0001–0004, README CLI and verification sections, the API and data
  requirements, the v1 IPC, artifact and error contracts with their
  conformance fixtures, Engine implementation and tests, Darwin ACL API
  documentation, and retained Engine verification inputs for the BF16
  G3a and serving checks. The current Engine requirements contain no
  UI-005 entry. API-005, API-006 and ARC-002 define the applicable public
  client boundary.
- **Access.** Metal checks use `lockf -k "$RESUT_GPU_LOCK"`. The
  retained model stores and approved G3a handoff are read-only inputs.
  Tests use checkout-local temporary roots. A stale generated CMake
  cache was repointed to the prepared pinned inputs before verification.
  No model downloads, research workspace reads, other worktree reads,
  client repository reads or third-party source exposure.
- **Handoff.** The revision 1 schema files are identified below. The
  artifact authorization amendment and additive fixtures accompany the
  implementation. [E3 candidate and verification](../../PLAN.md#e3--implement-the-published-artifact-export-for-studio-s1).

| Input or handoff evidence | SHA-256 |
| --- | --- |
| IPC request schema | `0336c6b5de94f19cd895805ce0903ee2392192b8ad5ce7799638ceb99d07b2dc` |
| IPC response schema | `b840f533171f257d70c017b64cd74218f18411ca167c0f32a40faf452261f2dc` |
| Generation result schema | `23dd3af08ad701f6cadcd2775826f6ab4efa053091c1df03805329b70ac06835` |
| Structured error schema | `225fc57eb00ddf1e6adbb13ec69baf0f3abbaba599872d54885cfe4c740c065c` |
| Klein pear request | `a6f748978b0b42efb1185429209570a0a5e95df6396d4b3f91c197343d60b9b9` |
| Z-Image pear request | `d6d8b4b4ab9b04ea5440f73eab07f98775a1d003a4e12ea52a8447bef396db5a` |
| Frozen tolerances | `943cfbc9d5df26c26bddc39e4b1aab0bd7b76c2590cc64387053c635a58736a3` |
| Approved G3a manifest | `7996601d271a67878815cf21d20ccc17ab1d14c7ef2cba6c1d338c466c8b6aba` |
| E3 BF16 G3a replay ledger | `483e315c081683dc1e684f7641bca4e13491628cc9a188c0aae8266765f3c93d` |

### E2, 2026-12-14

- **Role and authorization.** Implementation on `m/e2-release-contract` from
  `e2cc529`. The user authorized local packaging, throwaway fixture-only
  Ed25519 keys and a milestone branch push to the private origin.
- **Inputs.** Engine guidance, PLAN current state and E2, the requirements in
  the E2 assignment, ADRs 0001–0004, 0005, 0006, 0008 and 0017, README,
  schemas and conformance fixtures, Engine implementation, native input
  lock and prepared build outputs, crate metadata and tool documentation.
- **Access.** Fetched Cargo dependencies. Built a local OpenSSL CLI from
  the `openssl-src` crate for independent verification. Used Apple
  CryptoKit to verify raw signatures from the pins. Did not read the
  research workspace, other worktrees, client repositories or third-party
  implementation source. No model downloads, GPU execution, real
  signing keys or publication operations.
- **Handoff.** The public metadata documents and labelled fixture index
  below identify the release contract. The committed keys are synthetic
  and intentionally untrusted. [E2 candidate and checks](../../PLAN.md#e2--release-contract-package-signed-manifest-fixtures-install-layout-for-studio-s3).

| Input or handoff evidence | SHA-256 |
| --- | --- |
| Native input lock | `dcd5865c2a0b3e7b87e402ed62f93cb6db222168ac3b86d87a4646a0a570aa06` |
| Release manifest schema | `8eb11bfc0f7d006e7df063119f986ad95c364072c54d08c872586e50ead8f96f` |
| Publisher pin schema | `c8821e3f882091765e3276ee84413c8d577e0792fd6e16428d88791cac4bef89` |
| Signed fixture index | `8bfb92b13f361405bcc9fcd89ad1027f1d06e7bc1e99c0bbee100250c9bb3874` |
| Stable fixture manifest bytes | `67c011533b41f915ed187a5ddcfb5feb0d26a02baf30d7ac461ce8b59b58efef` |
| Stable fixture detached signature | `e654b5653d0b427b1a177537045a85641c3846e43459566b4787c32d97027c93` |

## G9a implementation session, 2026-12-18

- **Session ID** `g9a-implementation-2026-12-18`. Codex IMPLEMENTATION on
  `m/g9a-ci-reproducible`, based on `dc83a48`.
- **Inputs** User assignment and AGENTS.md, Engine PLAN and requirements
  (REL-005, REL-008, REL-011, NFR-007), G1 and E2 evidence, README, ADRs 0005,
  0017 and 0021, workspace manifests and lockfiles, Engine test and build
  code, and native and release tooling. Used the installed Xcode SDK and
  Metal compiler, locked Rust and native inputs and the OpenSSL 3.6.3
  release archive (`243a86649cf6f23eeb6a2ff2456e09e5d77dd9018a54d3d96b0c6bdd6ba6c7f1`).
- **Boundary** Managed sandbox. Dependencies were used as build inputs;
  no research corpus, client checkout, third-party source inspection or
  model acquisition. No GPU opt-in.
- **Incidental diagnostic** A failed OpenSSL build echoed a header include
  directive in a compiler diagnostic. No upstream source file was opened
  for inspection and no MLX implementation source was exposed.
- **Handoff** See [G9a validation](../validation/G9a-ci-reproducible.md) and
  the candidate recorded in PLAN for observed checks and package hashes.

## G9b implementation session, 2026-12-18

- **Session ID** `g9b-implementation-2026-12-18`. Codex IMPLEMENTATION on
  `m/g9b-physical` from `c2377f1`. The user authorized unsandboxed
  reference-Mac qualification under `lockf -k "$RESUT_GPU_LOCK"`.
- **Inputs** User assignment and AGENTS.md, Engine PLAN, README,
  requirements AT-17, NFR-004, NFR-009 and RUN-004/005, ADRs 0012, 0015,
  0017, 0019, 0020 and 0022, G5c/G6c/G7/G8 validation, two tracked pear
  requests, Engine source and tests, native setup and measurement tools,
  and the verified BF16 store. Other retained store roots were checked for
  availability. The native input lock SHA-256 is
  `dcd5865c2a0b3e7b87e402ed62f93cb6db222168ac3b86d87a4646a0a570aa06`.
- **Boundary** GPU serving and the read-only post-stop model verification
  held the shared lock. Runtime and job data were isolated under `build/`.
  No model downloads, Hugging Face cache reads, other worktree or client
  repository reads, research corpus access or third-party source inspection.
- **Handoff** Frozen budgets in `773eaa6`. The
  [qualification stop record](../validation/G9b-physical.md) binds the
  build pairs, run ledger, test harness and verification receipts by digest.

## 2026-12-18 — G9d implementation session

- **Session ID** `g9d-implementation-2026-12-18`.
- **Role and scope.** Codex implementation and verification for pressure-aware
  model residency. Branch `m/g9d-residency` from Engine `240d0a1`.
- **Inputs read.** Assignment, AGENTS.md, PLAN.md, README.md, RUN-004/005/007
  and GOV-002, ADRs 0004, 0011, 0012, 0015, 0016, 0017, 0019 and 0020,
  G9b's stop record and frozen budgets, G6c/G8a/G8c results, Engine worker,
  queue, model adapters, host probes, test entry points and native tooling.
  The G9b Engine harness and its native sampler supplied the measurement
  approach. The pure and GPU tiers use retained Engine fixtures.
- **Access boundary and exposure.** Engine-only implementation context.
  No research corpus or third-party target source was read. No new research
  handoff or model acquisition.
- **Retained inputs.** G9b frozen budgets SHA-256
  `a1a2747dc6a49ca573fc9283c0c7ab86d6f2be002c2a7f04862e9bfc9a4c9883`.
  G3a handoff manifest SHA-256
  `7996601d271a67878815cf21d20ccc17ab1d14c7ef2cba6c1d338c466c8b6aba`.
- **Disposition.** Candidate and tier results are recorded in
  [G9d residency validation](../validation/G9d-residency.md).

## 2026-12-18 — G9b restart implementation session

- **Session ID** `g9b-restart-implementation-2026-12-18`.
- **Role and scope.** Codex IMPLEMENTATION on `m/g9b-physical`,
  fast-forwarded to `f7b9139`. The user authorized reference-Mac
  physical trials under `lockf -k "$RESUT_GPU_LOCK"`.
- **Inputs read.** Engine assignment, AGENTS.md, PLAN.md, README.md, AT-17,
  NFR-004, NFR-009, RUN-004/005, ADRs 0012, 0015, 0017, 0019, 0020, 0022 and
  0023, G5c/G6c/G7/G8 validation, the G9b stop and G9d records, the two
  tracked pear requests, Engine telemetry, store, daemon and test code,
  native tooling, and the retained BF16, 8-bit and 4-bit stores. The G9d
  Engine harness supplied the sampling approach. All qualification
  epochs in the restart record were run separately for G9b.
- **Access boundary.** Engine sources and authorized local tooling only.
  No research corpus, third-party target source, other worktrees, client
  repositories or model downloads. GPU and model commands used the
  shared lock. Fault injections used private roots, disposable
  RAM-backed images and separate APFS clones. The retained BF16 store
  passed full byte verification after each fault. Its Z-Image receipt
  fingerprint changed with source inode metadata after the clone trials.
- **Input hashes.** The frozen G9b budgets SHA-256 is
  `a1a2747dc6a49ca573fc9283c0c7ab86d6f2be002c2a7f04862e9bfc9a4c9883`.
  The native input lock SHA-256 is
  `dcd5865c2a0b3e7b87e402ed62f93cb6db222168ac3b86d87a4646a0a570aa06`.
- **Handoff.** [Restart results and evidence hashes](../validation/G9b-restart.md).

## 2026-12-18 — G9e implementation session

- **Session ID** `g9e-implementation-2026-12-18`.
- **Role and scope.** Codex IMPLEMENTATION on `m/g9e-research-trace`,
  created from Engine `3928cde`. The user authorized reference-Mac GPU
  tests under `lockf -k "$RESUT_GPU_LOCK"`.
- **Inputs read.** Engine assignment, AGENTS.md, PLAN.md, README observability,
  OBS-001–009, NFR-009, GOV-002, ADRs 0004, 0017 and 0023, G9b restart
  instrumentation, G9b budgets, and the G9d reference run record. Read the
  Engine trace collector, all daemon and model boundary recorders, framing,
  schema fixtures, model read-lease code, daemon tests and native tooling.
  Reused the retained G9b Engine harness's host sampler and the Engine's
  pinned BF16 pear requests.
- **Access boundary.** Engine sources and authorized local tooling only.
  No research corpus, third-party target source, client repository, model
  downloads or new research handoff. The retained BF16 stores were used as
  read-only inputs. Runtime and data roots were private and under ignored
  `build/`.
- **Input hashes.** The frozen G9b budgets SHA-256 is
  `a1a2747dc6a49ca573fc9283c0c7ab86d6f2be002c2a7f04862e9bfc9a4c9883`.
  The native input lock SHA-256 is
  `dcd5865c2a0b3e7b87e402ed62f93cb6db222168ac3b86d87a4646a0a570aa06`.
  The pinned Klein and Z-Image pear request SHA-256 values are
  `a6f748978b0b42efb1185429209570a0a5e95df6396d4b3f91c197343d60b9b9` and
  `d6d8b4b4ab9b04ea5440f73eab07f98775a1d003a4e12ea52a8447bef396db5a`.
- **Disposition.** [Candidate, capacity bounds and tier results](../validation/G9e-research-trace.md).

## 2026-12-18 — G9b completion implementation session

- **Session ID** `g9b-completion-implementation-2026-12-18`.
- **Role and scope.** IMPLEMENTATION on `m/g9b-physical`, fast-forwarded
  to clean `6aae365` from `main`. Measured both models' NFR-009 overhead
  and loss on the reference Mac and ran the local review checks.
- **Inputs read.** Engine assignment, AGENTS.md, README observability,
  PLAN.md, AT-17, NFR-004, NFR-009, GOV-002, ADRs 0017 and 0023, G9b budgets
  and records, G9d verification, G9e trace results, the Git diff after
  `f7b9139`, Engine test and store read-lease code, native tooling, the
  two pinned BF16 pear fixtures and the retained Engine harnesses.
- **Access boundary and exposure.** Engine-only implementation context.
  No research corpus, third-party target source, client repository, model
  download or new research handoff. Existing stores supplied read-only
  inputs. GPU commands used `lockf -k "$RESUT_GPU_LOCK"` and the run used
  private runtime and data roots in ignored `build/`.
- **Input hashes.** The frozen budget SHA-256 is
  `a1a2747dc6a49ca573fc9283c0c7ab86d6f2be002c2a7f04862e9bfc9a4c9883`.
  The native input lock SHA-256 is
  `dcd5865c2a0b3e7b87e402ed62f93cb6db222168ac3b86d87a4646a0a570aa06`.
  The pinned Klein and Z-Image pear request SHA-256 values are
  `a6f748978b0b42efb1185429209570a0a5e95df6396d4b3f91c197343d60b9b9` and
  `d6d8b4b4ab9b04ea5440f73eab07f98775a1d003a4e12ea52a8447bef396db5a`.
- **Handoff.** [Reference Mac measurements, known limits and review evidence](../validation/G9b-completion.md).

## G9c implementation session, 2026-12-18

- **Role and base.** IMPLEMENTATION on `m/g9c-install-docs` from `c899a3f`.
  Scope is the install preparation, local rehearsal and audits. The
  independent reviewer owns the clean-account journey.
- **Inputs.** AGENTS.md, README, PLAN, G9c requirements and G8/G9 evidence,
  ADRs 0002, 0004, 0005, 0008, 0017 and 0021–0023, Git history and approved
  provenance records, current Engine tests, schemas, native and release
  tooling, pinned model metadata and license files, a retained Klein BF16
  Engine store and untrusted E2 signature fixtures. The isolated OpenSSL
  source pin matches the G9a record above. The native input lock and
  signed fixture index match the E2 hashes.
- **Boundary and exposure.** Managed sandbox. Reviewed locked build
  inputs' manifests, license files and build configuration. Examined
  the linked MLX dependency's startup library path code to trace the
  embedded fallback. No target model implementation, research workspace,
  client repository or other account files were read. No new weights,
  production keys, GPU opt-ins, system changes or publication operations.
- **Handoffs.** [Install kit and rehearsal](../validation/G9c-install-journey.md),
  [documentation audit](../validation/G9c-documentation-audit.md),
  [legal and provenance audit](../validation/G9c-legal-provenance.md), and
  [claims and support matrix](../validation/G9c-claims-support.md).
  The clean candidate and tier results are named in PLAN. The transferred
  kit has a separate SHA-256 list covering its manifests, binaries,
  archives and instructions.

## G10 part A implementation session, 2026-12-18

- **Session ID** `g10-source-implementation-2026-12-18`.
- **Role and scope** Codex implementer and tester. Source release preparation,
  removal of the unreleased package trust contract, source documentation,
  local verification and publication audit.
- **Engine inputs** Base `5e95e39`, branch `m/g10-source-release`, source
  candidate `7f03540`. Read the assignment, project rules, release
  requirements, native and release build tooling, CLI and model-store code,
  public schemas, maintained checks, G9 validation and provenance records,
  and reachable Engine Git history. Consulted the development, Rust and
  Cargo skills.
- **External inputs and access** Official rustup, Xcode component and
  Hugging Face model metadata and license. Examined MLX Rust build dependency
  paths relevant to the installed Metal library. Used the retained Klein
  originals and the pinned dependency downloads. Kept raw logs and temporary
  setup data outside tracked files. No target implementation source or
  external research workspace was read. No exposure incident.
- **Handoff SHA-256** README
  `10838e7561190cb6b75988c2dcf1fb1a340ca9ef8ac410e7dc6a6040edad4a76`,
  third-party notices
  `7845f5890a2fe6199bd0464744195a067d2002247fcde6684796c7df8434ab61`,
  publication audit
  `0b68081485364330375d930a54923261c6a1246beb5ec1154cc7dd26d174ee2b`,
  verification record
  `88c8a8a60163a49878ebf9e3fbbea94097e77961e20a85b281144f9bde469f5b`.
- **Disposition** Part A submitted for independent review. GPU and model
  generation, the separate-account source journey and hosted CI remain open.
  [Verification record](../validation/G10-source-release.md).

### G10 independent review follow-up

- **Role and scope** Same implementation session. Applied the independent
  review of `7f03540` and the authorized wording correction to REL-004
  and section 13.1. Added an early build diagnostic for an archive without
  the checkout's Git metadata. Build identity fields are unchanged.
- **Inputs** Reviewed branch tip `0652e4a`, the user’s review and permitted
  Engine source, docs and retained model originals. No external research
  or target source read. No exposure incident.
- **Handoff** Candidate `6e82df8`. README SHA-256
  `57088ac4f2014dbfc7c1f935371caa9f59c84ee56e7e740b3faa52d8bcc38778`.
  [Verification record](../validation/G10-source-release.md) SHA-256
  `e5901f5c4e9abc53109fe39337803c2c67d65d6e40282ab550d04fbc8a0b4839`.
  The ordered non-GPU rehearsal passed through build and model removal.
  The independent GPU journey and hosted CI remain open.

## E4 implementation session, 2026-12-19

- **Session ID** `e4-model-management-implementation-2026-12-19`.
- **Role and scope.** Codex implementer and tester for MOD-001–007 and
  NFR-005. Baseline `74670b8`, candidate `716c4bb`.
- **Inputs.** Project rules, plan, requirements, ADRs 0001, 0002, 0004,
  0008, 0009, 0013, 0015, 0019, 0020 and 0023, public schemas, Engine
  sources and tests, native build tooling and the development, Rust and
  Cargo skills. Read the sanitized checkpoint receipt and tensor role tables.
  Receipt SHA-256 `25ade4f23161eb7f3299696bd73bb1037fc31e20c85e3455dece3b98a3592d26`.
  Klein role table SHA-256 `febc5e45e49c6aa8e9412f00665712cf783fed0d73ffc5a31ea2ab5d464d52bb`.
  Z-Image role table SHA-256 `6a2b6a82f4b753e2e36dc92307744029498c2513d8e5d1f0c043d478bc88e538`.
- **Boundary and exposure.** Managed sandbox, synthetic stores and a local
  curl stand-in. No target model source, research corpus or client repository
  was read. No exposure incident, real model transfer, GPU run or publication.
- **Handoff.** [E4 review procedure and verification](../validation/E4-model-management.md)
  SHA-256 `8ea79dfeb65523d7b978e4ac6bff8bdab92b5cadf70381cecd7cdf816c20dd0e`.
  The four socket tests and reference Mac acceptance remain open.

### E4 independent review follow-up

- **Role and inputs.** Same implementer and tester session. Read the
  independent review of `716c4bb`, relevant Engine code, tests and public
  contracts, and the initial E4 verification record.
- **Boundary.** Synthetic stores and the local curl stand-in. No exposure
  incident. The pins, reference tolerances and reference fixtures are unchanged.
- **Handoff.** Candidate `f2802a9`. Updated
  [verification record](../validation/E4-model-management.md) SHA-256
  `de978eca091b3e1675f744c58772acf53e3c1d7972f26191ca8c564de4e2ffe4`.
  The four socket tests and reference Mac checks remain for review.

### E4 APFS review follow-up

- **Role and inputs.** Same implementer and tester session. Read the
  reference Mac review findings for `f2802a9`, relevant Engine code,
  contracts and tests, and the installed SDK volume-capability API.
  Verification used synthetic stores. No exposure incident.
- **Handoff.** Candidate `f46f1d2`.
  [Verification record](../validation/E4-model-management.md) SHA-256
  `6a625390556db622bc5757913305d479cd0ad74d5230a51b593f804da3a8115c`.

## E4 offline installation follow-up

- **Role and inputs.** Codex implementer and tester. Used the approved
  release merge `fe3db74`, the offline-install assignment, relevant
  Engine source, tests, contracts and E4 verification records.
- **Boundary.** Verification used synthetic stores, synthetic cache data
  and the local curl stand-in. No exposure incident. Existing model receipts
  and reference fixtures are unchanged.
- **Handoff.** Candidate `6762b14`.
  [Verification record](../validation/E4-model-management.md#offline-only-install)
  SHA-256 `cd1c983e174fd112083844fcf911e0ae159b7885f6f3533714484020fc74d162`.

## P3 shared decoder peak · 2026-12-19

- **Role and inputs.** Codex implementer and tester. Used the P3 assignment,
  Engine `f35aa62` source, tests, fixtures and guidance, the read-only P2
  diagnostic `4e71ebb`, measurement scripts, report and R0 controls, verified
  G5a/G6a stores, approved G3a handoff and retained G6b results and images.
  No exposure incident.
- **SHA-256.** G3a manifest
  `7996601d271a67878815cf21d20ccc17ab1d14c7ef2cba6c1d338c466c8b6aba`,
  P2 report
  `516a3bd107f6ba776c6aa0c2f0916d2f2601e48e5115039fbc01d71da5af47d9`.
- **Follow-up.** Same session, using the review finding, prior host
  samples, Engine allocator setup and the pinned MLX Metal allocator.
  Test-only change `67c549d` follows decoder `3ddf077` and test path fix
  `4a4cd03`. The reviewing session corrected the swap baseline rule for
  CLI, frozen BF16 and daemon acceptance. No exposure incident.
- **Footprint experiment.** Same role. Used the review question, `4d12bd8`,
  the pinned MLX allocator and Metal evaluation sources, R0 settings and
  verified stores. Diagnostic copies stayed outside the product. No
  schedule qualified and no product code changed. No exposure incident.
- **Handoff.** [Validation record](../validation/P3-decoder-peak.md)
  SHA-256 `b02dbf0d430c2368c4ec16c20a33ee38ae63af557781f7fa3eb209fdc70a9da8`.

## P4 QHD · 2026-12-19

- **Role and inputs.** Codex implementer and tester. P4 assignment,
  Engine `2b53fd4` source, contracts, tests, fixtures and guidance,
  P1 performance analysis, P2 measurements and R0 PNGs, P3 E replay
  and guard scripts, verified G5a/G6a stores, approved G3a handoff and
  retained G6b metrics and images. Read-only inspection of Studio's
  capability decoder, size presets, warning and tests for client impact.
  No dependency or client edits. No exposure incident.
- **SHA-256.** G3a manifest
  `7996601d271a67878815cf21d20ccc17ab1d14c7ef2cba6c1d338c466c8b6aba`,
  P2 report
  `516a3bd107f6ba776c6aa0c2f0916d2f2601e48e5115039fbc01d71da5af47d9`,
  P3 variant generator
  `a6e6c77844c39166b5e7bf77911d5a3fd7ea7b1690c71b22791e5414cb853ca7`.
- **Handoff.** Candidate `a89106a`.
  [Validation record](../validation/P4-qhd.md) SHA-256
  `a6c0287502eb36a893ca1455923603bad1f45c0ebbedf103b252e7dca58a1d5c`,
  including Claude's independent review and the user's QHD decision.

## R4 Z-Image QHD reference · 2026-12-19

- **Role and inputs.** Codex research session, black-box Diffusers runs.
  Z-Image specification, reference runner, P4 record, requests and PNGs,
  G3 reference material and the pinned original snapshot. The assignment
  excluded Engine product source, and the session reported reading none.
  Unsandboxed for Metal. No repository changes by the session.
- **Handoff.** Local report SHA-256
  `4f8c7d93c9a941b4b6fe5848ebc5d8772cd20510e27b5c50924a279285183bac`.
  Claude reviewed it and wrote the summary in the
  [validation record](../validation/P4-qhd.md#reference-comparison-at-qhd).

## 2026-12-19 · N1 FLUX 3 Image Klein

- **Session** `n1-flux3-reference-2026-12-19`, Codex researcher / specifier only. Assigned branch `r/n1-flux3-reference`, base `11ac2580165e9c6162f45bd210b9595b31c3d9b4`. Research payload candidate `05d98bca68c62286b7c623ceb6b3879a14e00b0f` before this register entry. No implementation, acceptance, publication or tolerance decision.
- **Project inputs** User assignment and AGENTS.md, research guidance, clean-room process and register, README and PLAN excerpts, governance, model and numerical requirements, verification strategy, license inventory, ADR 0009, FLUX.2 and shared Qwen3/VAE specs, FLUX.2 role table and asset records, G3/G3a and R1 validation records, frozen tolerance header, original oracle scripts and lock, FLUX.2 reference case manifest at the base. Read selected I1 model report and N0 comparison excerpts for leads, and N0 prompt data for C6. SHA-256 of those three local inputs in order is `27ce685e51c05c1760c59f64fdd79504619c2fee5772b025617955e4e41d51c4`, `23c96e07da10e297b4487be8d2e3ce1ea20e8249d91ca0d005a6557b243b622d`, `5ce3929ac4e6f0596b9dec47c266b11fd307b3298defeb750636c83d3ee77a03`.
- **External inputs** [Asset manifest](../specs/flux3-image-klein-assets.json) for `black-forest-labs/flux-3-image-klein@3b767ff9b5261d71645e2ec49d87d298d955238d`. Public Hub metadata, local licenses, notice, cards, configs, indexes, tokenizer assets, streamed asset digests, tensor headers and individual VAE tensor comparisons with `black-forest-labs/FLUX.2-klein-4B@e7b7dc27f91deacad38e78976d1f2b499d76a294`. Public card, file metadata and system-prompt license check for `black-forest-labs/flux-3-image-klein-pup@a57899549f8f6f64c6c4d88db30827d496ff76d0`. Public license and documentation lookups, PyPI package metadata, distribution licenses and [pinned packages](../../tools/oracle/requirements-n1.txt) on 2026-12-19.
- **Source boundary** Confirmed Apache-2.0 before reading Diffusers 0.43.0 (FLUX 3 distilled block interfaces and operation, transformer, embedding and dtype behavior, scheduler, modular state, VAE and RGB handling) and Transformers 5.27.1 (Qwen3-VL language path, mask, rotary and precision). No BFL inference repository, client implementation, Engine product code or third-party tests consulted. Research-only files and source-bearing receipts stay outside the repository. Isolated installed packages and generated miniature evidence are ignored. The environment permitted broader reads than the assigned inputs. No physical isolation claim. No credentials accessed, model acquisition, full-model execution or GPU work. **Accidental exposure** none observed.
- **Disposition** [CPU checks and remaining work](../validation/N1-flux3-reference.md). Await independent sanitization review, full MPS evidence and decision-owner approval before use as an accepted baseline. The oracle and package lock are research tooling only. The sanitized technical inputs are the spec, asset and role inventories, deterministic fixture data and validation contracts, subject to review. No target source, model values or raw activation traces are transferred.
- **Handoff SHA-256** over file bytes, excluding this register.

```text
7a3f29633eb5599d3f4c18d38a3fbd8662ff82430ea4b15f48672d55babcf750  docs/provenance/license-inventory.md
4124d300a91743b583af692548caaf3b15b6a2d8ed2d45d88516afab9d381930  docs/specs/flux3-image-klein-assets.json
d43f77162bb4f97138085a7419f914b13927a7deb34d5a529c06b043ebb14bef  docs/specs/flux3-image-klein-tensor-roles.tsv
1a2912757a5d7e9619da6ae1a56b7253590fe5d7e738bc3f056e93594a792dc3  docs/specs/flux3-image-klein.md
b43c852c0e7152b92e9975224267bd5bf9a8a745a81ded1bcc76dacc969e2f6c  docs/validation/N1-flux3-reference.md
5f4f1dd78e39aa411239ec8405e11bd365487b12a66751f4f5b7e7e876f1b177  tests/fixtures/reference/flux3-image-klein-boat-noise.bin
78da191278ff446d6a5a6ba522245c1aaaea827b96fa4e6d471eea3b2ade6ba0  tests/fixtures/reference/flux3-image-klein-inputs.json
5a0b13cbb768198229377a4ea0bb3901700aa3939073f28db3ba62d1191931e9  tests/fixtures/reference/flux3-image-klein-pear-noise.bin
a933b03c7f3e4a59fa20abc948b4f29baea5f3ba571c2c512fe11e5806c3f08b  tools/oracle/flux3.py
6293878105868becf1f6d783c24b0bcce5f8fb2f1afa7515a12be46fb6ab537e  tools/oracle/requirements-n1.txt
```

- **Independent review** Claude, 2026-12-19, candidate `a93bc85`. Specification and sanitization
  accepted, with no source expression found in the handoff. The reviewer wrote a denoiser from the
  specification text alone and compared it with the reference library on CPU, using small random
  weights: relative error 2.2 × 10⁻⁷ at three time pairs including the last, and 9 × 10⁻² in a
  control with a wrong destination time. Separate checks reproduced all 17 sigmas exactly, matched
  all 1,323 tensors by name, shape and dtype and the active payload of 17,192,461,452 bytes, and
  confirmed the FLUX.2 VAE equality after rounding. The text encoder was reviewed by reading only.
  The full-model run and tolerance approval remain open.

### N1 follow-up · FP32 case isolation · 2026-12-19

- **Session** `n1-flux3-reference-2026-12-19` continued as researcher / specifier on `r/n1-flux3-reference` at `1d5b2368a91e4668f74a12beb20f656e62a7d45a`. The coordinator owns commit and GPU replay. The accepted specification and historical hashes above remain unchanged.
- **Inputs** Follow-up assignment, prior N1 oracle, helper interfaces, package environment, validation and review record, existing CPU miniature boat evidence, pinned cache for offline verification, coordinator's attempt-1 environments, receipts, memory samples, console logs and checksums of the 11 completed tensor/PNG pairs. Console SHA-256 for BF16, repeat and FP32 respectively was `0686d415c0da01b7953e01b0f778c8a7bda8e2badef7b7456048734b444e1668`, `3a5e9941500ee2baa1c40bb562e06009d5dd480e4195bf8a1edf0fc4e962cc9a` and `f67c8d8d7d3da949561fa8ecd500f3c59b45d39406b03e50ef4bd4f63d7e5155`.
- **Source boundary** Checked the PyTorch BSD-3-Clause license at `449b1768410104d3ed79d3bcfe4ba1d65c7f22c0` before reading that revision's MPS allocator accounting and retry behavior, graph cache lifetime and attention dispatch. Consulted PyTorch 2.10 public memory API documentation. The license and four research files total 111,442 bytes and remain outside Git. Only functional findings cross into the [validation record](../validation/N1-flux3-reference.md). No product changes, GPU execution, new weights or credential access. Accidental exposure none observed.
- **Checks and disposition** Offline verification and two-case CPU miniature suite passed. Previous boat captures matched byte-for-byte in all passes. Mixed worker and summary environments were rejected. Full-model memory and parity remain pending on the reference Mac. The two hashes below supersede only the corresponding files in the prior handoff for this follow-up. Exclude the register itself.

```text
50cda8036de74504a5659eb1d5fcfc0b8d246a3d71487f9e871e496795f35b9c  docs/validation/N1-flux3-reference.md
e02ac86942e94e0969dd4263d6bffcbee1b555071c5863ebaad53b15f6cbe2c0  tools/oracle/flux3.py
```

- **Rerun and review** Claude, 2026-12-19. Reviewed the follow-up at `f72f4cc` and ran all three
  passes on the reference Mac after the user confirmed the GPU run. Results are in the
  [validation record](../validation/N1-flux3-reference.md#full-mps-rerun--2026-12-19), which this
  entry's commit changes after the hash above. The user then approved the limits ("Approve and build").

## N2 · Built-in model registry · 2026-12-19

- **Session** `n2-model-registry-2026-12-19`, Codex implementer and tester,
  `m/n2-model-registry` from `d7fe61d350834698665195c46cbf2abfb3fb7e26`.
- **Inputs** User assignment, AGENTS, PLAN, README, requirements §§5–7 and 11,
  ADRs 0004, 0006, 0009, 0012, 0015 and 0023, N1 differences, active weights
  and validation status. Read Engine manifests, native setup, schema guide,
  contracts, catalog, adapters, runtime, CLI and tests. The locked build and
  tests consumed existing Engine receipts, role tables and fixtures. Offline
  verification read the existing BF16 store. No external implementation,
  research corpus, oracle, GPU execution or model inference. No accidental
  exposure observed.
- **Handoff** Git could not lock the index. The uncommitted candidate and
  outstanding reference Mac checks are in the [N2 record](../validation/N2-model-registry.md).
  Claude owns independent review and GPU regression. SHA-256 values below
  exclude this register.

```text
1a2912757a5d7e9619da6ae1a56b7253590fe5d7e738bc3f056e93594a792dc3  docs/specs/flux3-image-klein.md
7a084221474d798522814abda21b2826478c5854eccbce0f58a3243cfa2aebf9  docs/validation/N1-flux3-reference.md
25ade4f23161eb7f3299696bd73bb1037fc31e20c85e3455dece3b98a3592d26  docs/specs/checkpoint-assets.json
febc5e45e49c6aa8e9412f00665712cf783fed0d73ffc5a31ea2ab5d464d52bb  docs/specs/flux2-klein-4b-tensor-roles.tsv
6a2b6a82f4b753e2e36dc92307744029498c2513d8e5d1f0c043d478bc88e538  docs/specs/z-image-turbo-tensor-roles.tsv
97cfab47067ec8ec3398a7fdc9189f50d6670b36c4c9137306756d442500b6bd  build/n2/implementation.patch
0a8ebdf4defe116529797ca7bd70c554de4950c6b3efbad58068e64d0943111a  docs/validation/N2-model-registry.md
a0453b446080cdae330fae979b1ac6a3ef76fd1a4b677a621b69fa8e94dba8e3  PLAN.md
```

## N3 · FLUX 3 Image Klein store and CPU inputs · 2026-12-19

- **Session** `n3-flux3-store-2026-12-19`, Codex implementer and tester on
  `m/n3-flux3-store` from `84268e50bb9be84625d7e84ddc736b315b3ca389`.
  Claude owns independent review and the full conversion.
- **Inputs** User assignment, AGENTS, PLAN, README build instructions,
  requirements MOD-001–007, GOV, RUN-007 and NFR-002, ADRs 0009, 0012,
  0013, 0016, 0019, 0022 and 0025, N1 license inventory and input notes,
  N2 validation, prior session records, G5a/G6a validation, development
  and schema guides, N1 frozen profile and the handoffs below. Inspected
  Engine manifests, native and CI setup, contracts, store, CLI, adapter
  wiring, existing model inputs and tests. The build used locked dependencies
  and prepared native inputs. The ordinary suite read repository fixtures.
- **Boundary** Read snapshot and blob link metadata, file lengths, five
  Safetensors headers and the 21 small files for
  `black-forest-labs/flux-3-image-klein@3b767ff9b5261d71645e2ec49d87d298d955238d`.
  Checked the tokenizer through its Rust interface. Derived and tested the
  host draw using standard MT19937 and Box–Muller arithmetic against the
  supplied samples and digests. No research corpus, oracle or third-party
  inference source, credentials, weight payloads, GPU execution or model
  runs. No accidental exposure observed.
- **Handoff** [N3 review record](../validation/N3-flux3-store.md).
  The uncommitted implementation patch combines `git diff --binary HEAD --
  Cargo.lock Cargo.toml crates` with Git new-file diffs for untracked
  crate files in path order. SHA-256 values exclude this register.

```text
4124d300a91743b583af692548caaf3b15b6a2d8ed2d45d88516afab9d381930  docs/specs/flux3-image-klein-assets.json
d43f77162bb4f97138085a7419f914b13927a7deb34d5a529c06b043ebb14bef  docs/specs/flux3-image-klein-tensor-roles.tsv
1a2912757a5d7e9619da6ae1a56b7253590fe5d7e738bc3f056e93594a792dc3  docs/specs/flux3-image-klein.md
5f4f1dd78e39aa411239ec8405e11bd365487b12a66751f4f5b7e7e876f1b177  tests/fixtures/reference/flux3-image-klein-boat-noise.bin
78da191278ff446d6a5a6ba522245c1aaaea827b96fa4e6d471eea3b2ade6ba0  tests/fixtures/reference/flux3-image-klein-inputs.json
5a0b13cbb768198229377a4ea0bb3901700aa3939073f28db3ba62d1191931e9  tests/fixtures/reference/flux3-image-klein-pear-noise.bin
7a084221474d798522814abda21b2826478c5854eccbce0f58a3243cfa2aebf9  docs/validation/N1-flux3-reference.md
227bc04c05afe7c95fe893d8012d40e1ee821084d2c140b29b484fcaa5b0da74  docs/validation/N2-model-registry.md
00804fb8199fd474167e5e8dfe5244a6b072533a7c48805b4a1d3c188ce9c172  crates/model-store/src/flux3-assets.json
33028759c87836546e79d70bbaea4fa8bed9e6e74e5ffd0cc063589f1a5ec922  build/n3/implementation.patch
9e11df7cbde2c1a90c757a0a4cb8f1f1223a5b2d1ae7452f86db82b46a45a25c  docs/adr/0026-flux3-local-store.md
68f16356b3f65526d8c828a1b86bb0c1d5c32a7f72c2ec28a2cd8e809c525a5f  docs/validation/N3-flux3-store.md
d4a0a6e884776475bd3b334ce497fdf6ed289ee6b403ff152ec82fcef88ca2e8  PLAN.md
```

## N4 · FLUX 3 Image Klein inference · 2026-12-20

- **Session** `n4-flux3-inference-2026-12-20`, Codex implementer and tester,
  branch `m/n4-flux3-inference` from `63303d179d2788006a13c1bcede5214a0f207c98`.
  Candidate `a1f871689e5f831a54e76c53339a83ff83a583e1`. Claude reviews independently.
- **Inputs** User assignment and GPU constraints, AGENTS, PLAN, README,
  requirements, development and validation guidance, N1–N3, P3/P4,
  G3a and isolated metric records, license inventory, ADRs and prior
  session entries. Read the sanitized contracts and fixtures below,
  Engine model, store, daemon, CLI, build and test code, generated schema
  outputs and native test results. Used the authorized local conversions,
  N1 attempt 2 metadata, captures and images, previous model acceptance
  inputs, the N0 prompt list and a clean local build of `84268e5`.
- **Boundary** Implementation and native tests only. No research workspace,
  oracle implementation, other image runtime source, credentials, download
  or external runtime image comparison. No accidental exposure observed.
  The attempt 2 manifest binds the captures. The N0 digest identifies
  the external prompt list without reproducing its location.
- **Handoff** [N4 evidence and unresolved numerical failures](../validation/N4-flux3-inference.md).
  The isolated thresholds are proposals. No frozen limit changed.

```text
4124d300a91743b583af692548caaf3b15b6a2d8ed2d45d88516afab9d381930  docs/specs/flux3-image-klein-assets.json
d43f77162bb4f97138085a7419f914b13927a7deb34d5a529c06b043ebb14bef  docs/specs/flux3-image-klein-tensor-roles.tsv
1a2912757a5d7e9619da6ae1a56b7253590fe5d7e738bc3f056e93594a792dc3  docs/specs/flux3-image-klein.md
c86edfdcc3b5b0d24dfffec331ead0c3f7f598299bf18052587d9731f0858c2d  docs/specs/flux2-klein-4b.md
f3eb9ef2365315b0a78bb205aa576e3fb771a876ea661b018141be15d9d0d5ea  docs/specs/qwen3-and-vae.md
5f4f1dd78e39aa411239ec8405e11bd365487b12a66751f4f5b7e7e876f1b177  tests/fixtures/reference/flux3-image-klein-boat-noise.bin
78da191278ff446d6a5a6ba522245c1aaaea827b96fa4e6d471eea3b2ade6ba0  tests/fixtures/reference/flux3-image-klein-inputs.json
5a0b13cbb768198229377a4ea0bb3901700aa3939073f28db3ba62d1191931e9  tests/fixtures/reference/flux3-image-klein-pear-noise.bin
7a084221474d798522814abda21b2826478c5854eccbce0f58a3243cfa2aebf9  docs/validation/N1-flux3-reference.md
227bc04c05afe7c95fe893d8012d40e1ee821084d2c140b29b484fcaa5b0da74  docs/validation/N2-model-registry.md
f197b7859897d3b3acb280333089e6bb39e716060947c1627c5d9efd79db432a  docs/validation/N3-flux3-store.md
eda8af4ab578219dbe7926ef81448ff3d70f1c49384df978ad6eee88a001a821  docs/validation/tolerances-flux3.toml
943cfbc9d5df26c26bddc39e4b1aab0bd7b76c2590cc64387053c635a58736a3  docs/validation/tolerances.toml
00804fb8199fd474167e5e8dfe5244a6b072533a7c48805b4a1d3c188ce9c172  crates/model-store/src/flux3-assets.json
af58d09f8d47de5330a256db8295f374ff8a0b084d5dd1fcfca4c804f69572c6  artifacts/n1-attempt2/flux3-image-klein/fixtures.json
fc907a78d6a5598c79c85a32e7924bea24280ab891ecbadab0b719097055bc9b  artifacts/n1-attempt2/flux3-image-klein/manifest.json
5ce3929ac4e6f0596b9dec47c266b11fd307b3298defeb750636c83d3ee77a03  N0 prompts.json
51952b11f58bcc26f43c51d4a87d720ff61e105e5198e6fd60d95641e3e45e66  docs/adr/0027-flux3-inference.md
33d98e2b5964026bff16ef5b9c175cdf7830cd70a1c6185f11e701535eacb5a7  docs/validation/N4-flux3-inference.md
63ac491ae93e9e8d0d02aeb07e0d8ab8ebde316821192b793dd805c8889aadfb  tests/fixtures/n4-pear.json
```

### N4 precision follow-up · 2026-12-20

- **Session** Same N4 implementer and tester, continuing from `ad84dc2`.
  Claude supplied the review lead and independent CPU decoder results.
  The only source edit was whitespace in three shared MLX helpers,
  commit `e7fe50c`. No diagnostic setting was shipped.
- **Inputs** Original N4 handoffs and authorized stores above. Inspected
  the pinned MLX Metal dispatch, convolution, attention, matrix kernels
  and build configuration plus the installed Metal Performance Primitives
  descriptor and cooperative tensor declarations. These are native
  compute dependencies. No other image runtime source, oracle code,
  research corpus, login material or downloads. No accidental exposure.
- **Boundary** Controlled builds and widened-weight diagnostics used
  ignored copies. The native pins, lockfiles, captures and tolerances
  were preserved. The same lock, idle swap baseline, private roots and
  pressure, thermal and plan checks continued across the two rounds.
- **Handoff** [Precision controls and results](../validation/N4-flux3-inference.md#precision-investigation-after-independent-review).
  The following digests identify the libraries, local diagnostic test
  executables and final record. The original N4 digest above remains
  the record as delivered at `ad84dc2`.

```text
d6e9c94f7f704812f7a8bc23ee0d22d51c9009b18b55084a005d583480a34d45  descriptor-false mlx.metallib
eccdf99dd7bd42f947c0e130855cfb0b2efb347340daa9d91a951677e316fe3a  default mlx.metallib
fd6c87c4cf2bb330e57196c83009809a1c4ba06aa681c4456cda48549cd98731  timed
78946a43dde08d211867570dcf338a1ecaa8bc120425720fae762c5078efe95b  micro
f2078ba13d09f2210efddf5a884041fe9f4040bb1fd6a5ca62324819aa23d24d  wide
b7a4ebedcf02fc195e7978a46a8c6d1e855357abfc1a818d7bf8e0b15f9e2654  layout
f043b6a9e9e1287dcb401d20df9988df5ba235d4ec4dbc7d3a46a35bc306dc1a  docs/validation/N4-flux3-inference.md
```

### N4 FP32 serving decision · 2026-12-20

- **Session** Same N4 implementer and tester, continuing from `7d75534`.
  Claude accepted the precision investigation. The decision owner
  requested FP32 arithmetic from the stored coefficients, with quality
  taking precedence over the former timing target. The code candidate
  and [ADR 0028](../adr/0028-flux3-fp32.md) are in `9985691`.
- **Inputs** Same sanitized specifications, tables, acceptance data,
  N0 prompts, stored conversions, N1 captures and diagnostic build as
  the two earlier records. Rechecked the handoff hashes. Used the G8b
  and G8c stores for compatibility checks and the previous N4 Standard
  build for control images. No other image runtime source, oracle code,
  research corpus, stored logins or downloads. No accidental exposure.
- **Evidence** [Served profile and measurements](../validation/N4-flux3-inference.md#served-fp32-profile).
  The full-precision replay, public receipts, compatibility hashes and
  new PNGs are kept separately from the original BF16 exports. No
  frozen comparison, fixture, native dependency or lockfile changed.
  The original review records identify the earlier diagnostic binaries.
  The following hashes identify the served artifacts and evidence.

```text
c80bacd7ce7fe224d3aca2409a7eb4854383323fbb336d536576a8490a576729  resut
18900b4ca3c6a10555a84f5a5e9a5f29943fa3e39039f520792c4436721c0566  resutd
b7b1962a04b3f59b5b9a370bd639fa4e446eb64637db63457561eab129f9b7ba  model-3b1df8ae342af313
80ae02d11827291b2918119eb849b12232af57a3044a55fb740ea566317d451e  daemon-4cb066035472fe5e
2e61fc7576baeb3a9dda3e84390bc6f8dcb39f6cf58dbd2559cb508e4c5ea5e2  f-accept.log
a47d76c588913af2a3b79d1654fd73f44d5292b000820648f769a4e91c547ad9  f-wide-0.log
a24039031eeb49a767b690ddda08a24cb25c0b30089e480ac840b0602ef0928e  f-wide-1.log
a3ee6094ab0c719518ab0ea3ff309aea775fc0a76830545d0bf52d3eb0ec7288  f-three-private.log
248aa9c18982ff5d628e0dd50241bf12b18df9109259ff8585c519ee55374d22  f-gallery.log
1a823039b13cae39ca0969214c546c430c2b64848c38f265f8a546cad834c7d5  lock.log
1e9f5e904d3d6b86c11a622b9f72931fd2153517185be7d103719fb21ae58455  docs/validation/N4-flux3-inference.md
48bdca747dede91e3a9df12985355742aa737e61236c8bf567ce1f29f9c9cbb6  docs/adr/0028-flux3-fp32.md
```

### N4 long prompts · 2026-12-20

- **Session** Same implementer and tester, following Claude's review at
  `6a46198`. Candidate `20369d8` retains the accepted FP32 implementation.
- **Inputs** Reviewed the local Engine code, requirements and ADRs,
  N4 record and previous controls, sanitized FLUX 3 specification,
  the pinned MLX attention dispatch and the N3 store tokenizer.
  Used the same N1 captures, frozen limits, converted stores and
  accepted C6 and R3 requests and PNGs. Wrote original scene descriptions
  for the sweep. The public switching test uses a small bakery fixture.
  No research corpus, other image runtime source, oracle code,
  credentials or downloads. No accidental exposure.
- **Evidence** [Long prompts](../validation/N4-flux3-inference.md#long-prompts)
  records forecasts, observed peaks and times, admission and visual
  checks. The local ledger and exports are separate from both earlier
  galleries. The first six text digests below refer to the unmodified
  scene files used by the CLI. The tracked bakery fixture additionally
  ends in a newline. No change to a frozen input, native pin or lockfile.

```text
1a2912757a5d7e9619da6ae1a56b7253590fe5d7e738bc3f056e93594a792dc3  docs/specs/flux3-image-klein.md
d43f77162bb4f97138085a7419f914b13927a7deb34d5a529c06b043ebb14bef  docs/specs/flux3-image-klein-tensor-roles.tsv
eda8af4ab578219dbe7926ef81448ff3d70f1c49384df978ad6eee88a001a821  docs/validation/tolerances-flux3.toml
7a084221474d798522814abda21b2826478c5854eccbce0f58a3243cfa2aebf9  docs/validation/N1-flux3-reference.md
af58d09f8d47de5330a256db8295f374ff8a0b084d5dd1fcfca4c804f69572c6  artifacts/n1-attempt2/flux3-image-klein/fixtures.json
56f28107210212d04836cc4e5f476bdbc8829c5bd4d1e3bc55dc60339db15121  resut
af862d47eb2f76c2565b122489c7a21e1f4932d979a79c81ae3f5bda576c440e  resutd
85b8397e875ebeb2067ed9a7a290341324aef9760fb26fbb5ca996e0ed965345  model-3b1df8ae342af313
06543bf9da3ae66cabdbbbb3de361471f6265af537e4a1b4f69ec440978482ec  daemon-4cb066035472fe5e
8d92272f0bfcd514fc9dcb7ac7451f2a6efc30d0972b088d5bb4761da92ec101  500.txt
a334b74c7c77ffa9d81498146bfd56d44ae94012760e614a8951e9eea7b6d482  base.txt
0c4bc0bbd8cb73d2c9a153fc3bf0da9a9acfda428b564e2320474a2715bee634  1000.txt
855a7b4ddfb3700d418d8ddd486a910a7471e83a2f69108c08c2d376992d50dc  2000.txt
f5874146de54f541be9b40a3264b4070ff4dfc363b80ae678606de6dae32ee99  4000.txt
2c75c16f5c297866743c330fef5172e461d3a61dc2b4aa0c08eb8da7493a47f3  8192.txt
e23983b10675d9d1fa1ce0a6643631d2b8a4f768ea4d504544b0a3372dafc0ef  base.png
1c414cdde652a74132ba0aee3d2a1e16457e4790165e623509fbb8b8a6939d8c  1000.png
679fdc8f3c65d4befad51297192584fbe7cfab7a680b21a59043623ad5454962  8192.png
6de8351b4d47d8fbba80117acda69ec756b3767ed83aa521f6529501cf53242f  forecasts.tsv
86aa3428332563ddc72289be9c17cd0df7acf0d75be70814d9aa64c028c69521  three.log
317bc4ee97fcb9f5e9218f8c224d5ffdcb8e37da2503516c00f4512aaf4d6028  identity.log
b3b904754b8f0c0605efc5d10321476f2af343958927df923f8c07ee53c0406f  workspace.log
daf5b34d3f336b1282c4c6bb5f9b0599101bf45cbfd57bfafa25099e83cf5ef5  accept.log
39a5ff9ad0e48d0e5be6628cf457d0387126b88950d74544e7cce5c1b0675f4d  lock.log
0f59328de3e87355d956c0d9338649b6807ee903d2a6892b73c69ca8d694c948  C6.png
0eb66e494ac891f53988f287121b3d7cb5ce5218c093b11be83d7f4bb1568a1f  R3.png
620df54227675860d8284854d02f9323255e143957b340277684da8ed29bd93b  docs/validation/N4-flux3-inference.md
7b9e4eb377bf933b48006a2ba7c408654c8ecab79b565380609d1d8587b0cd95  docs/adr/0029-flux3-prompt-length.md
```

### N5 image sizes · 2026-12-20

- **Session** Codex implementation and test, branch `m/n5-flux3-sizes`
  from the accepted N4 head `5e83461`. Partial candidate `ea3b1cc`.
- **Inputs** Engine code and tests, project instructions, N4 acceptance
  and review, ADRs, P3 and P4 records, the sanitized FLUX 3 specification,
  pinned MLX attention and softmax dispatch, N3 conversion, N0 prompts,
  accepted N4 executable and C6 control. No research corpus, other
  image implementation, oracle source, client checkout, credentials or
  downloads. No accidental exposure.
- **Evidence** [N5 record](../validation/N5-flux3-sizes.md). The four
  images and CLI receipts are retained separately with the forecasts
  and GPU ledger. The first is an N4 baseline. The others used the
  range measurement build before narrowing the bounds. A swap stop
  prevented further hardware runs. No frozen limit, fixture, native
  dependency, lockfile or schema changed. SHA-256 digests follow.

```text
1a2912757a5d7e9619da6ae1a56b7253590fe5d7e738bc3f056e93594a792dc3  docs/specs/flux3-image-klein.md
af0248f1575aec0e24c2e8d7a9a71f1596c72fb1607968df6f62e16196fd374b  docs/validation/N4-flux3-inference.md
7b860f03d90efb9082c47de44e8b33ea9f9d0e7368aa7a717fd5cb1f9f23360b  docs/validation/N5-flux3-sizes.md
1d9627b7fcbd43dad5bf8443fe6de347a06e772072d2cecf7c583a76613a0ae6  docs/adr/0030-flux3-sizes.md
5ce3929ac4e6f0596b9dec47c266b11fd307b3298defeb750636c83d3ee77a03  prompts.json
0f59328de3e87355d956c0d9338649b6807ee903d2a6892b73c69ca8d694c948  1024x1024-C6.png
068eb593b26f7db9de104a93117cdcd2e044350f260e23478ac5c6deedd40c3e  1280x720-R3.png
249da9fe8e93ed05d02a88ea241fe40054077e967005ab086b6a07f6a0ec6578  1344x768-C6.png
434eb3b8cfc024f76a1cdd90b44b717401da28af09e8bba4624d775f7f12c17a  1536x1024-R3.png
55ba4bbaa96d650ff2185de44d04547de8b1493a44fba382ca8155f59d82530f  lock.log
f698a64e9447500443883844f1e24dfdde537774a05723cb3d787e2626a6a4d0  forecast.tsv
1d2ac4d478540c16931c754fe0fa629758a572a14bc73e4334da8cd45a7de810  bounded-cpu.log
af862d47eb2f76c2565b122489c7a21e1f4932d979a79c81ae3f5bda576c440e  N4 baseline resutd
dda2f0a6194ef5d157397a3069ec8bfded9135341951be93c02b410592515623  N5 measurement resutd
1cfd314f8ed2924f4a2d2f8fa3172ec29897ec43ead4216121d0614174d97b38  N5 bounded resutd
```

### N5 image sizes, resumed · 2026-12-20

- **Session** Codex implementation and test on `m/n5-flux3-sizes`.
  Continued from `48cc822`. Code and test candidate `1e5c078`.
  The coordinator identified the unrelated Qwen comparison and
  authorized one new idle baseline. The thresholds stayed unchanged.
- **Inputs** Earlier N5 inputs and receipts, Engine source, tests and
  decisions, pinned MLX convolution dispatch, N4 FP32 controls, long
  prompt and replay log, N4 legacy BF16 R2 controls, the verified
  conversions and the N1 attempt 2 captures via the frozen test.
  No research corpus, oracle source, client checkout, third-party
  image implementation, credentials, downloads or accidental exposure.
- **Evidence** [N5 record](../validation/N5-flux3-sizes.md). The four
  remaining short scenes used the same measurement build. The full
  prompt, switching, PNG controls and frozen comparisons used the
  clean candidate. No arithmetic, dependency, lockfile, schema,
  reference or tolerance change. The earlier guard record and forecasts
  are unchanged. Additional SHA-256 digests follow.

```text
4f07a3ab0360d3f7e6eb49251b1aebadd9bf23795c467e51d40c1fc0bbaeb739  docs/adr/0030-flux3-sizes.md
ae93f4d27ab2997625393f938b6b5f35c378d63a49d86964ca883eba45f1b05a  docs/validation/N5-flux3-sizes.md
eda8af4ab578219dbe7926ef81448ff3d70f1c49384df978ad6eee88a001a821  docs/validation/tolerances-flux3.toml
4071a967dc3b8f9fa639dd27003b13d906819f3d3e78e7f26a47480f59bbf87a  N5 candidate resutd
2c75c16f5c297866743c330fef5172e461d3a61dc2b4aa0c08eb8da7493a47f3  8192.txt
daf5b34d3f336b1282c4c6bb5f9b0599101bf45cbfd57bfafa25099e83cf5ef5  N4 accept.log
d5d56f7a14ccdc8a01e1db67c384cdbc0b58582d406a56988d394e7a2fbbbd69  resume.idle
75c245a498cbcd557f7e52d589881ecea950db1fc6c0307b910090ea3d8e25a0  resume.lock.log
4f69e7cec560ae047f2bcd953d2ca6073b7277be647de2fbb6ca72d32957cb08  resume.forecast.tsv
d3a078e0ab632793c4ad6ca38c7ebbd12c5cbce036df1c9cd6e8fb3cfc56ed9a  images/1920x1088-C6.png
f01561cdc593fb246bc991243068f8447ba04745680dbd74e6937f591ef62247  images/1440x2560-R1.png
65ea3fe06643de73f78f6f98da1c39b2a8742b270eb58bdb622f33784e80592c  images/2560x1440-R3.png
69be325622b773a2af9d288c5450579d90c9160beb03428538bf178b3b9bf681  images/2048x2048-C3.png
7ab8f075de759359d7020e9a8b65c88ce6ed5e9754470267bad653c9942a109b  images/2048x2048-LONG.png
f2950405a0135c82ad78d39609fc5167d7ee9402fbf5ec0e3eff15188d1d07bb  images/K-R2.png
5365cca2c668a1083de0305dc5848cc6b38b12067bec56c56e2fe5f741517833  images/Z-R2.png
0f59328de3e87355d956c0d9338649b6807ee903d2a6892b73c69ca8d694c948  identity/images/1024x1024-C6.png
0eb66e494ac891f53988f287121b3d7cb5ce5218c093b11be83d7f4bb1568a1f  identity/images/1024x1024-R3.png
46afc6395ac507e71eecef9100278825fd9e540b02dbd18dff0728322fe31ad9  final-cpu.log
4c4e5073dfbfd40c17dba81d51d8ac6365e2d77d52408c183e80f6d9aba6bdef  workspace.log
e8cebe654a17021eca6a7d804fb0d6c68c7a9402af2e419196be40c97b11429c  three.log
51c16d8ee4c32f64b987c7967b6e7bbab6ba119e5a968e62704659c3d7cbed95  accept.log
32f5aa5712b2aacfc6fd45dd164f8a8993c2d77d5cb80e91bfdfd4974c5200e7  trajectory.metrics
0a9a1be39395db4a9caa9709d5e5aeeafa8f6d6c5c8c375b258d1d3dc48548fa  isolated.metrics
```

### Engine 0.3.0 preparation · 2026-12-20

- **Session** Codex implementation and test on `release/0.3.0`, from
  N5 review `8d5232b`. Local source preparation only.
- **Inputs** Workspace manifests and build identity, CLI and daemon
  entry points, 0.1.0 changelog, G10 release notes, N2–N5 validation
  and review records, ADRs 0004 and 0026, README and PLAN. No research
  corpus, third-party model implementation, client checkout, oracle
  source, credentials, downloads or accidental exposure.
- **Checks** Formatting, four workspace Clippy variants, headless
  workspace tests and 22 schema comparisons passed. No GPU work.
  The [release notes](../validation/0.3.0-release-notes.md) report
  existing hardware evidence. No new model measurements were made.

### E5 direct Hugging Face cache · 2026-12-20

- **Session** Codex implementation and test on `m/e5-cache-models` from
  `e4d2d71`. Owner decision of 2026-12-20. CPU candidate `53ab280`.
- **Inputs** AGENTS, PLAN, README, requirements, ADRs 0004, 0009, 0013,
  0016, 0019, 0020, 0025, 0026 and 0028, Engine store, adapters, daemon,
  CLI, contracts, fixtures, validation guidance and sanitized catalog
  handoffs. The [Hub cache specification](https://huggingface.co/docs/hub/en/local-cache)
  and [cache guide](https://huggingface.co/docs/huggingface_hub/en/guides/manage-cache)
  supplied public layout and locking information. No research workspace,
  third-party implementation source, client checkout, oracle source,
  credentials or accidental exposure.
- **Checks** [CPU tier and commands](../validation/E5-cache.md). The only
  real model access was read-only CLI inventory and inspection. Synthetic
  tests used temporary cache roots. No real-weight daemon or GPU checks.
- **Input SHA-256** for catalog receipts and tensor mappings follow.

```text
2edaefdcda6cb3216487abb8f67d60b7cfb319c4da95585a53cbe51c4c6119bf  crates/model-store/src/flux-assets.json
00804fb8199fd474167e5e8dfe5244a6b072533a7c48805b4a1d3c188ce9c172  crates/model-store/src/flux3-assets.json
dadafa6ab7f578d8005b27c4bbe3265a50fe6503b8beb7a3a5697cfa7b4bc7eb  crates/model-store/src/z-image-assets.json
febc5e45e49c6aa8e9412f00665712cf783fed0d73ffc5a31ea2ab5d464d52bb  docs/specs/flux2-klein-4b-tensor-roles.tsv
6a2b6a82f4b753e2e36dc92307744029498c2513d8e5d1f0c043d478bc88e538  docs/specs/z-image-turbo-tensor-roles.tsv
d43f77162bb4f97138085a7419f914b13927a7deb34d5a529c06b043ebb14bef  docs/specs/flux3-image-klein-tensor-roles.tsv
```

### E5 review follow-up · 2026-12-20

- **Session** Codex implementation and test on the working tree following
  independent review of `c67cf4d`. The coordinator owns the next commit.
- **Inputs** Coordinator cache observations, Claude's findings and reported
  CPU results, existing E5 implementation, tests, contracts and records,
  [Hub cache layout](https://huggingface.co/docs/hub/en/local-cache)
  and [cache cleanup guidance](https://huggingface.co/docs/huggingface_hub/en/guides/manage-cache).
  Catalog handoff hashes remain as recorded above. No new research handoff,
  research corpus, third-party implementation source or accidental exposure.
- **Checks** [CPU follow-up](../validation/E5-cache.md#independent-review-and-cpu-follow-up)
  with synthetic fixtures and isolated caches. No real cache access,
  real-weight daemon or GPU work in this follow-up.

### Q1 · Qwen-Image-2.1 research · 2026-12-20

- **Role and scope.** Fresh Codex researcher/specifier only, branch `r/q1-qwen-reference`, base `687134b5f843690a9a2ffa22ad32298ed6e93e73`. Base text-to-image contract, CPU inputs, single-frame tensor and asset inventories, research-only measurement tooling and proposed method. Candidate commit pending. No product edits, GPU run, trained inference, tolerance change, push or approval.
- **Project inputs at base.** User assignment and AGENTS, README, PLAN, relevant requirements and verification strategy sections, ADR 0031, clean-room process, license inventory and sessions. FLUX 3 specification, asset/role table format, deterministic input fixture, N1 validation, tolerance format, oracle and lock. Shared Qwen3/VAE and FLUX.2 and Z-Image model contracts, G3/G3a validation and existing reference and summary utilities. Existing N1 interpreter, package cache and wheel metadata used for offline provisioning. The inherited metric and receipt utilities are project code.
- **Research inputs.** Selected I1 model report material and its exposure record, N0q result context and the literal N0 C6 request. Earlier estimates, comparisons and source summaries were not used as the specification. Verified the pinned Hub listing and cached `Qwen/Qwen-Image-2.1@d26bb61231c349cf6b7896fa83353113880e1ba3` license, card, index, configs, processor data, indexes, headers and full-file hashes. The asset manifest binds the 27 inputs. Public PE-T2I metadata, card and license at `f3ed7985c788ad75b3ab7223e0c4c51e2a43545b` only. No publisher implementation checkout, enhancer weights, login or client requirements.
- **Permitted source.** Checked installed Apache-2.0 licenses before reading Diffusers 0.43.0 base pipeline, transformer, scheduler, attention, rotary, timestep, normalization, VAE and pixel processing behavior and Transformers 5.27.1 Qwen3-VL language behavior. Other package use through interfaces and metadata. Exact wheels in the Q1 lock. Research-only notes, probes, source-bearing logs and package cache remain outside Git. Model inputs were streamed from the authorized cache.
- **Exposure and disposition.** No accidental exposure observed in this session. Earlier I1 records an illustrative pseudocode and workflow fragment exposure in that separate research context. Neither fragment was used or transmitted. Workspace readability does not certify isolation or prior training history. No third-party implementation, copied comments, source screenshots, weight values or trained traces in the handoff. The Python oracle and dependency lock remain research-side only. Submit the sanitized specification, inventories, deterministic inputs, validation and rights record for independent review. GPU evidence, publication rights and owner freeze are outstanding.
- **Handoff SHA-256.** File bytes below. This register is outside its own digest list. A future candidate commit binds the register.

```text
7b0a6e747382d6fdabe4b9a869a22284fb2d53e35a28e12b5e3658eb2439a50c  docs/specs/qwen-image-2.1-assets.json
0c8368000208143cad51ebea8db322018d8cbee6fd5257894995d59c170a6acb  docs/specs/qwen-image-2.1-tensor-roles.tsv
24d8c4ab0af3490fcaee8d333a140be3199ac1ec88266c8fbeb0a3c7a5280250  docs/specs/qwen-image-2.1.md
015e0ab5fef226592bff3dda0a560b48831a34f2584181b3a9c1d33c7581f093  docs/validation/Q1-qwen-image-reference.md
60b03119168e21b2ae43a77f27188952d8b1049206c773a37b468da09ecb32ae  tests/fixtures/reference/qwen-image-2.1-boat.bf16
ca7d5bfd585e1d19bd20d230f4c38f6f19a445dc0389f4476bffd3ab25c7bdda  tests/fixtures/reference/qwen-image-2.1-inputs.json
3439111ede5717f7bc7bb93edfc935ed8c3101a8e7d2dc366945208a96490541  tests/fixtures/reference/qwen-image-2.1-pear.bf16
dd82f594d91075de5678950a2d4e37725d71ce4c66ebe614049bd2c3cc67be70  tools/oracle/qwen_image_21.py
696d852851755339d753a04443e38a6185547bde399163a143310d4720c3c7c0  tools/oracle/requirements-q1.txt
a3790cedfa962e9be3ae3a32e19ee6da7031070d354d4c7d9cac1c2508db6007  docs/provenance/license-inventory.md
```

### Q2 · Qwen-Image-2.1 store and CPU inputs · 2026-12-20

- **Role** Codex implementer and tester on `m/q2-qwen-image`, base `6c9d62c`.
  Claude owns independent review and the full snapshot run.
- **Project inputs** Owner assignment and decisions, AGENTS, PLAN, README,
  MOD-001–007 and GOV, verification tiers, ADRs 0025, 0026 and 0029–0031,
  N2, N3 and E5 validation, workspace and native build settings, contracts,
  store, mapped loader, shared service, FLUX 3 inputs and registration,
  daemon and CLI tests. Adapted the Engine's MT19937 recurrence and replay
  checks to the Q1 direct BF16 fixtures.
- **Handoff** Verified the eight SHA-256 values in the Q1 register immediately
  above for the three specification files, Q1 validation, license inventory
  and three input fixtures. Reviewed the Q1 license section. The two
  research-tool entries were excluded. No research workspace, oracle code,
  third-party image-generation source, client requirements or accidental
  exposure. This record does not certify the research session.
- **Local checks** Read the pinned snapshot's link names, license heading,
  indexes, seven weight headers and 20 non-weight files for integrity and
  tokenizer tests. The [store receipt](../../swift/Sources/ResutEngine/Assets/qwen-image-assets.json)
  adds the eight shared Xet names to the Q1 content pins. No weight
  payloads, login, inference or GPU access. [Checks and limits](../validation/Q2-qwen-image-store.md).

### Q3 · Qwen-Image-2.1 inference · 2026-12-21

- **Role** Codex implementer and tester, continuing Q2 on
  `m/q2-qwen-image` at accepted base `67abaeb`. Claude reported the
  successful Q2 snapshot check and owns GPU measurements and review.
- **Inputs** User instructions, AGENTS, PLAN, Q2 code and validation,
  ADRs 0004 and 0027–0032, G3a and N1 evidence conventions, N4 and E5
  validation, Engine profiles, tests, contracts, loader, daemon, CLI,
  native build setup, shared reference metrics and E5 regression driver.
  Rechecked the eight SHA-256 values recorded under Q1 for the three specs,
  three input fixtures, validation and license inventory. The research
  tooling entries were excluded. No research workspace, oracle scripts,
  third-party image-generation source, client sources or accidental exposure.
- **Work** Implemented the [Q3 candidate](../validation/Q3-qwen-image-inference.md)
  from the sanitized contract. Tested synthetic arrays, small generated
  weights and empty stores headlessly with an isolated Hub root. No trained
  model run, cache weights, login or GPU access in Q3. The Q1 trained
  captures and proposal were unavailable. Record their hashes with the
  separate reviewer run.

### Q1 follow-up · BF16 language attention · 2026-12-21

- **Role.** Codex researcher/specifier only, branch `r/q1-qwen-reference`, starting commit `6c9d62cff0148749874f0bce565f9f53f28569c4`. User-authorized locked model runs, offline with the existing Q1 environment. No product edits, commits, publication, approval or tolerance freeze.
- **Inputs.** User follow-up and Claude's visual and proposal findings, project isolation instructions, Q1 contract, inputs, inventory, validation and provenance at the starting commit, the Q1 oracle and its project reference and summary utilities. Original Q1g driver and run records, attempt 1 receipts, image and tensor evidence, measurements, proposal and manifest. Same pinned `Qwen/Qwen-Image-2.1@d26bb61231c349cf6b7896fa83353113880e1ba3` cache and Q1 wheel lock as above, including PyTorch 2.10.0 build 2, Transformers 5.27.1 and Diffusers 0.43.0. Used installed interfaces, staged weights, independent CPU arithmetic and controlled MPS probes. No new third-party source inspection, downloads, credentials or client inputs.
- **Finding and disposition.** [Diagnosis, commands, memory stops, recovery and results](../validation/Q1-qwen-image-reference.md#causal-attention-finding). The first material discrepancy was implicit causal BF16 MPS attention in language block zero. The corrected oracle uses explicit per-query visibility. Repeated BF16 with its repeat and summary, reusing only the unchanged hash-verified FP32 pass. Both native decodes succeeded on separate retries from verified trajectories. All five corrected repeat pairs matched exactly. Discard the first BF16 reference and its proposal for acceptance. Review the corrected evidence and the specification's causal check and measured Euler rounding boundary independently. Engine parity remains untested here.
- **Exposure.** No accidental exposure observed. Private probe scripts and console logs remain in the research workspace. Captures and proposed limits remain ignored evidence. This entry adds no third-party implementation text, trained tensor dumps or source references to the handoff.
- **Evidence SHA-256.** Attempt 1 manifest `a84c23e1311e1be4be8f843370d0be7506b2010b4751c65619eebf6d5d2980c2` and attempt 2 manifest `f28c2904fc50f6954dc38f8d54ccc49b024fd9c26b74d96028ec00b66ed70614`. The latter binds all 82 entries, including the original witness, its source manifest and the new summary.
- **Handoff SHA-256.** Changed files apart from this register.

```text
43cf91889d99718bbc158c861506752dca504c35ef199b8f73c753e89d3cc759  docs/specs/qwen-image-2.1.md
fcf77ffdba476be17e27787d09fc0476d73de8a4bb6379efcc976a2694b11b55  docs/validation/Q1-qwen-image-reference.md
3b4ed5a381030726481affb507d86cb62a0b9c54f0e92306b57ed9671d558092  tools/oracle/qwen_image_21.py
```

### Q3 follow-up · corrected reference replay · 2026-12-28

- **Role** Codex implementer and tester on `m/q2-qwen-image` over the
  corrected Q1 merge `2ad2bb9`. Uncommitted candidate for Claude's review.
- **Inputs** User findings, AGENTS, PLAN, verification strategy §11,
  ADR 0033, Q3 validation, Engine Qwen and MLX code and tests, input
  fixtures and native build settings. Rechecked the corrected spec and
  Q1 validation SHA-256 values in the preceding handoff. Read only the
  sanitized handoff and evidence, with no research corpus, oracle scripts,
  third-party image-generation source, client inputs or accidental exposure.
- **Evidence** The corrected manifest bound the fixture and proposal
  summaries and all 15 BF16, repeat and FP32 tensor files used for CPU
  replay. No trained weights, credentials or GPU access. All 75 recorded
  updates and 65 reference repeat pairs matched exactly. The
  [follow-up record](../validation/Q3-qwen-image-inference.md#corrected-reference-and-cpu-findings)
  distinguishes CPU BF16 weight rounding from future-token leakage.
  Claude owns Metal verification, model runs, visual inspection and review.
  No limits were added or frozen.

```text
f28c2904fc50f6954dc38f8d54ccc49b024fd9c26b74d96028ec00b66ed70614  manifest.json
7baff73409d10b75aa8f024e18fca4d8e7017e3ddb9b2444e7e99bc6e1ef82ea  fixtures.json
1218c4965d1b0e70e7c94a9cdb9449b9420143e908a1d117d6a2f651e996365c  proposal.json
```

### Q3 follow-up 2 · step-zero controls · 2026-12-28

- **Role** Codex implementer and tester on `m/q2-qwen-image` over `05ce1db`.
  Uncommitted diagnostic for Claude to run and review. Native remains blocked.
- **Inputs** User report, project instructions, PLAN, Q3 validation, corrected
  Q1 spec, tensor roles and validation, Engine code, native test helpers and
  the daemon guard test. Rechecked the spec and attempt 2 manifest hashes
  recorded above. The roles TSV SHA-256 was
  `0c8368000208143cad51ebea8db322018d8cbee6fd5257894995d59c170a6acb`.
  Read the authorized Q1 captures through the verified manifest and Claude's
  five local GPU logs. No research corpus, oracle code, third-party model
  source, credentials, trained weights, GPU access or accidental exposure.
- **Work** Added and tested the [diagnostic](../validation/Q3-qwen-image-inference.md#step-zero-diagnostic)
  with synthetic arrays and a read-only CPU evidence preflight. The four
  model measurements and visual reports are Claude's. No proposal, fixture
  or evidence changes. GPU diagnostic measurements remain pending.

GPU handoff log SHA-256 values follow.

```text
e49c30289145ce5b8c948b586c7ae729641438e7c3478c9ce593c4056a219c5f  causal.log
dc0bb4ddde7e8c25847cd0f3b2986fb86572992091429d7955102b92ecd301ac  pear.log
b011b7dd943159316b5ed3e24eaeba1acf6724ee07c36dbef2326e16628668f7  boat.log
df92b6ab621f92e594335ceabf40ac49300f14e99828ba21db587b2774ac2f8b  pitcher.log
48899095f10ac16a3471c37173458a339f301bc42008f5e6e9d62acfc85066e0  repairs.log
```

### Q3 diagnostic record and Q4 preparation · 2026-12-28

- **Role** Codex implementer and tester on `m/q2-qwen-image` over `47cc74f`.
  Uncommitted work for Claude's review. No version bump or approval.
- **Inputs** User report and four reviewer step-zero logs, AGENTS, PLAN,
  Q3 validation, ADRs 0032–0033, license inventory, schema documentation,
  README, CHANGELOG, 0.3.0 release notes, N5, E5, Engine development
  guidance, existing CLI requests, Rust code, tests, native setup and
  `tools/e5-compare`. Used earlier local E5 response and footprint samples
  to check driver parsing. No native run log, artifacts, research corpus,
  oracle scripts, third-party model implementation, credentials, trained
  weights or GPU accessed. No accidental exposure observed.
- **Work** Recorded [Claude's step-zero results](../validation/Q3-qwen-image-inference.md#diagnostic-results)
  with the original pitcher exceedance. Updated fixed-count validation and
  missing-member help, prepared [Q4 CLI checks](../validation/Q4-qwen-image-qualification.md)
  and release texts. Used local test doubles for subprocess control flow
  only. Native, Q4 measurements and review remain with Claude.

Reviewer handoff log SHA-256 values follow.

```text
770b7dce16c49cdee797ac57d3619ae4dade828a7bf430d70f8798f9d77ea051  step-zero-pear.log
70609e751d5329a7471603f78850e0b208d77283020f9bc9d6df3c97884944fe  step-zero-boat.log
35f2b8a11c138b407fb608bdea384b2479cf5b631bc0fc948ef88cce73062847  step-zero-pitcher.log
1f90798a499fd4337f09328944d068ef46811ff4230d3b1fef24ea1ad6be0893  step-zero-repairs.log
```

### Q4 download correction and interim measurements · 2026-12-28

- **Role** Codex implementer and tester over `b25f8f7` on `m/q2-qwen-image`.
  Uncommitted follow-up for Claude's review.
- **Inputs** Claude's CLI 2.8.0 dry-run finding, GPU logs, five completed
  size summaries and visual review. Consulted the project instructions,
  PLAN, README, change and release notes, Q3 and Q4 validation, ADR 0032,
  existing acquisition guidance, model store and CLI tests. No research
  corpus, oracle scripts, third-party model implementation, weights,
  credentials, GPU use or accidental exposure.
- **Work** Corrected the pinned revision command and checked readiness
  with a synthetic extra file. Entered the [native comparison](../validation/Q3-qwen-image-inference.md#native-2048-and-overall-result)
  and [interim qualification results](../validation/Q4-qwen-image-qualification.md).
  The full download observation and hardware measurements are Claude's.
  No release build, limit change or version bump.

Reviewer handoff SHA-256 values follow. Size labels identify the
corresponding `metrics.json`.

```text
83e36e2f748ef54d8f2454d3d247c899ecff9d1e735ff8153817917ec4e34ce9  native.log
820e05c8e81b87915da5c1f6d3d4143ad90227e8449e7c4a665625952971b559  legacy.log
931e6a4728f2658ecca0296bc4337409e8dd601132585a4e57ce2606c332941f  switch.log
4e5651fe56556f0870fee0030988bea05309026ac1f2f888d4f269a886b7e13e  256x256
47c5f4dd521edb7f5e5981ba868a0eeda6a96d90250b1481c9cb680614b2efd0  1280x736
9bf05c1a89708a661ff0bf0ee6bc614d2df66a983bbcce011c4852636e628ae3  1024x1024
ae25ed9eaa9c0cd395cc1d388a338f8881f2e7b5041cac58dbc4e083e6504f44  1536x1024
34b0c57e366563f1863a9a114e2627ba3691d08c001ab017c63404c865ccee62  1920x1088
```

### Engine 0.4.0 candidate · 2026-12-29

- **Role** Codex implementer and tester on `m/q2-qwen-image` over
  `13ffc8c`. Uncommitted candidate for Claude's review.
- **Inputs** Project instructions and plan, workspace manifests and
  lockfile, version reporting and tests, README, change and release
  notes, Q3, Q4, E5, the size driver and its support code. Claude
  supplied the visual findings and four completed measurement summaries.
  Used the first line of each corresponding size log to locate its
  `metrics.json`. No research corpus, oracle scripts, third-party model
  implementation, trained weights, credentials or accidental exposure.
- **Work** Updated the workspace version, recorded the [qualification
  results and CPU checks](../validation/Q4-qwen-image-qualification.md)
  and prepared the [candidate notes](../validation/0.4.0-release-notes.md).
  No GPU access, release build, tolerance change, tag or publication.

Reviewer handoff SHA-256 values for the four `metrics.json` files follow.

```text
6a6d8938230e5d7d35b759c73db006e44a7041fab24b6ed66b50289e1585349f  1440x2560
d083577d75ae138f360aa378bb3013e03c8589f89e2dfe9399e50b7ae23458a4  2560x1440
1019cb3f3d403f4ef50e547e255ef1d92fd4fc605504e43f3bd5d6a655604621  2048x2048
d7f005133e340c96c94ecc4041d082b68f7420b0a11435b1c79c02b7fcec9a16  long
```

### Qwen-Image-2.1 trajectory freeze · 2026-12-29

- **Decision and review** The user approved all 325 trajectory ceilings
  exactly as proposed, with one documented exception. Claude copied the
  [frozen file](../validation/tolerances-qwen.toml) from the pinned Q1
  proposal and checked all 325 values against it and the recorded runs.
  The pitcher `denoiser_00` cosine distance was the sole exceedance.
  Its ceiling remains 6.579882193311071e-5. The user accepted up to
  7.50093744664726e-5 for this comparison alone. Teacher-forced limits
  remain pending. See the [Q3 controls](../validation/Q3-qwen-image-inference.md#diagnostic-results).
- **Session** Codex implementer and tester on `m/q2-qwen-image` over
  `9b5492f`. Read the reviewer's frozen file, the project and release
  records, Q1, Q3, Q4, the Engine's FLUX 3 and Qwen replay tests,
  shared metrics, model identity and Cargo metadata. Implemented the
  replay verdicts and ran the [CPU checks](../validation/Q3-qwen-image-inference.md#frozen-replay-checks--2026-12-29).
  No GPU run, private evidence access, research corpus, oracle scripts,
  third-party model implementation, weights or accidental exposure.

The first hash identifies the reviewer handoff. The last two are the
evidence pins recorded in Q1.

```text
913b1f0faa02fb4f1e5d947304868a96b759cd77e64537b6f5d8140c07219dd9  docs/validation/tolerances-qwen.toml
1218c4965d1b0e70e7c94a9cdb9449b9420143e908a1d117d6a2f651e996365c  proposal.json
f28c2904fc50f6954dc38f8d54ccc49b024fd9c26b74d96028ec00b66ed70614  manifest.json
```

## P7 · P5 fused denoiser arithmetic · 2026-12-29

Codex implementation and test session on `m/p5-fused-denoisers` from
`v0.4.0` (`1d6b8f7`). Product candidate `0df1605`. Claude reviews
independently. The user authorized unsandboxed account access for
Metal and a 120-minute GPU lock budget. [Results and limits](../validation/P5-fused-denoisers.md).

Inputs included the Engine rules, plan, build and test procedures,
verification strategy §11, ADRs 0010, 0012, 0014, 0023, 0028 and
0033, P4 and Q3/Q4 validation, all four Engine denoisers, shared
operations, precision startup, model loading, telemetry, serving and
test code. Consulted the pinned MLX and Rust binding code for compile
cache lifetime, streams and evaluation. Read the P6 profile, scratch
benchmark and block logs, capture scripts and template, the P4 host
probe and guard, and the Engine's approved fixture and tolerance
records. Used local cached model snapshots and private copy-on-write
store clones. Read only the approved G3a and Q1 evidence for replay.
No research corpus, third-party image generation implementation or
accidental exposure. No model downloads, publication or system changes.

SHA-256 handoff identifiers follow.

```text
ddaa472b9e45e50a469fbd072d2e15f51bb89f08cc2b73c424c62dbc4564f647  P6 results
ceade2f46c2ac1329c35545b70f6e66771b42927781577cf801771a2823ff72a  P6 benchmark
fa45647daa9c62edb744ee8c6411f3275a5f8183ecdfe6a46e456fd282e4b829  P6 14912 tokens
3c18e268106d6d37714de41e98937e36c4c1fe86e1c46c4389b27411b675da8c  P6 4608 tokens
7996601d271a67878815cf21d20ccc17ab1d14c7ef2cba6c1d338c466c8b6aba  G3a manifest
f28c2904fc50f6954dc38f8d54ccc49b024fd9c26b74d96028ec00b66ed70614  Q1 attempt 2 manifest
```

## E6 · Model tests use the Hugging Face cache · 2026-12-29

Session `e6-cache-tests-2026-12-29`, Codex implementer and tester on
`m/e6-cache-tests` from `4ad330f`. The user approved the test and
measurement migration. Claude owns independent review and GPU checks.

Read the Engine rules, README, plan, verification strategy §11, ADR 0031,
E5 validation, store/cache APIs and catalog, daemon loading and admission
code, FLUX.2, Z-Image, FLUX 3 and Qwen model tests, test helpers, the
development guide and native scripts, and the E5 comparator. Verified
the three authorized pinned snapshots through the existing read lease.
Used a read-only Hub, private test roots and headless MLX. No research
corpus, third-party model implementation, replay captures, network
requests, model downloads, GPU runs or accidental exposure.

The candidate migrated test and tool inputs through the existing product
APIs. Daemon accounting assertions use the pinned cache's active weight
byte counts. The existing fixtures, hashes and tolerances were preserved.
The [E6 plan entry](../../PLAN.md#current-state) records the checks. The
sandbox blocked Git writes, so Claude committed the implementation as
`ed16fb8` after review and ran the GPU tests outside the sandbox.

```text
861b2df5be9ecde3ec61ba940ae83f1d5a1344a179f57b625b8d071027480a59  docs/adr/0031-hugging-face-cache.md
5383be116b36abb8a146e9fe390d399342e6aaf02d8ffbd5165345366f486f64  docs/validation/E5-cache.md
```

## F3a implementation session, 2026-12-29

- **Role and scope** Codex implementer for P6 accelerated FLUX 3 products
  on `m/p6-flux3-accelerated` over `90b6360`. The decision owner selected
  accelerated products after comparing diagnostic images. Claude owns GPU
  execution and independent review.
- **Engine inputs** User assignment, AGENTS.md, README, PLAN, ADRs 0005,
  0028 and 0033, the requirements and verification strategy, N4 product
  path comparisons, model and daemon code and tests, native build tools,
  and tracked fixtures and schema sources.
- **Dependency inputs** Pinned MLX 0.32.2 Metal product selection,
  evaluation, scheduler, licensing and build code. Pinned `mlx-rs 0.34.0`
  and `mlx-sys 0.7.0` for stream ownership, synchronization and the
  native build. No reference implementation source or research corpus read.
- **Effective access** Engine worktree, authorized F3a logs and installed
  build inputs. Setup fetched only pinned build archives. No weights or
  reference captures were opened. No target-source exposure observed.
- **Handoff SHA-256** The unchanged frozen `tolerances-flux3.toml` is
  `eda8af4ab578219dbe7926ef81448ff3d70f1c49384df978ad6eee88a001a821`.
  It identifies the frozen fixture manifest by SHA-256. The replay
  verifies that manifest and the capture manifest before using either.
  The native patch is
  `abe3fc337160b87c247ae950aa1d0bfecd876a0c1d36e17700b2d3cbf203895e`.
  Its native input lock digest is
  `abb1a6ae33ae95da8b2ded4bd40c1cad896c370087f5bc8c6deeceb8f7784be8`.
- **Disposition** [P6 validation and GPU handoff](../validation/P6-flux3-accelerated.md).

## E7 implementation session, 2026-12-29

Codex implementer and tester for full models only on `m/e7-full-models-only`
from `62a2219`. The user approved the scope amendment for Engine. Claude
owns independent review and reference GPU verification.

Read the Engine rules, README, PLAN, requirements, verification strategy,
ADRs 0019, 0020, 0025, 0031 and 0034, E5 cache procedure, development
guide, model management schemas and fixtures, product source and tests,
and native build scripts. Used synthetic store and Hub inputs, locked
Cargo dependencies and pinned native archives. Verified archived native
inputs against the lock and applied the pinned MLX patch for headless
builds. No model weights, user Hub files, model or native downloads,
reference captures, research corpus or third-party model implementation
were opened. No GPU execution or accidental exposure.

Handoff SHA-256 digests:

```text
c5a6cd567acac65d780f4856b863471bf8230bb1a50171275d1ca8632cc63d95  ADR 0019
ff616b9407c2760098aea1545cad2fa06f56f7b4b59b5a76584ce3ce854b65bc  ADR 0020
8d3813bda26f317f31b124ead0c0019d0845a78a2697f915e58334bd0da58fd2  ADR 0025
861b2df5be9ecde3ec61ba940ae83f1d5a1344a179f57b625b8d071027480a59  ADR 0031
de79b87a59bb095b376ba1b58e2f44612b34c43fee2b66184d905bf991dbb471  ADR 0034
5383be116b36abb8a146e9fe390d399342e6aaf02d8ffbd5165345366f486f64  E5-cache.md
943cfbc9d5df26c26bddc39e4b1aab0bd7b76c2590cc64387053c635a58736a3  tolerances.toml
121669ca74a51c3c68fd0fe9b5cfca63ab46e6e16de0798f68e66058e2f1c271  verification-strategy.md
```

## T1 implementation session, 2026-12-29

- **Session ID** `t1-implement-2026-12-29`.
- **Role and scope** Codex implementer and CPU tester on `m/t1-qwen-turbo`
  from `28246e1`. Claude owns independent review and subsequent GPU checks.
- **Engine inputs** User assignment and publisher-fact handoff, AGENTS.md,
  README, PLAN, Q1 spec, asset and role tables, Q2–Q4 findings, tolerances
  and input fixture, ADRs 0031–0033 and 0035, requirements, schemas,
  affected crates and tests, native build instructions, and Q4 drivers from
  repository history. Applied the Rust development and Cargo skills.
- **Input hashes** Q1 spec SHA-256
  `43cf91889d99718bbc158c861506752dca504c35ef199b8f73c753e89d3cc759`.
  Q1 asset handoff SHA-256
  `7b0a6e747382d6fdabe4b9a869a22284fb2d53e35a28e12b5e3658eb2439a50c`.
- **External inputs** Hugging Face model API and pinned file listings for
  Turbo `fc13ba1986fcb905854dc8de2f52eee395f49b5b` and base
  `d26bb61231c349cf6b7896fa83353113880e1ba3`. Read the pinned cards,
  licenses, processors, configs, indexes and tokenizers. Retrieved only
  the length fields and JSON headers of the safetensors files via bounded
  range requests. The [T1 record](../validation/T1-qwen-turbo.md) records
  the comparison.
- **Outputs** Turbo spec delta SHA-256
  `a015b140086df91839ee041f86654f63dcfd45fa273ce3bbb741ebcc171e532c`.
  [Turbo receipt](../../swift/Sources/ResutEngine/Assets/qwen-image-turbo-assets.json)
  SHA-256 `01242f419ee9a1d0a426d1777d9c6013a0750fa2977292fc9b433cc9d89f36dd`.
  [Turbo roles](../specs/qwen-image-2.1-turbo-tensor-roles.tsv) SHA-256
  `41014c9b1d8ec64f948f73e7e87716906cbf7f5dac83e4c9ff51c5202c7f2472`.
- **Exposure and disposition** No third-party target source, research
  corpus, client source, weight payload or local Hugging Face snapshot was
  read. Publisher metadata stayed in ignored build output. CPU runs used
  an empty Hub. The published Turbo VAE config contains publisher training
  provenance in a metadata field. The recorded comparison uses only the
  field name and confirmed equality of the arithmetic values.

## P7 phase 1 implementation session, 2026-12-29

- **Role and scope** Codex implementer and CPU tester on
  `m/p7-repeat-jobs` from `32c8d8b`. Claude owns independent GPU measurement.
- **Inputs** User assignment with the reference timing table, AGENTS.md,
  README, PLAN, runtime requirements, verification strategy, T1,
  ADRs 0016, 0023, 0027, 0028, 0031 and 0033, catalog role tables,
  staged model and store source, daemon runtime and validation tools.
  Applied the Rust development and Cargo skills. Consulted the installed
  MLX allocator and array headers, mlx-c interface headers, and the
  dependency build metadata contract for the direct allocator adapter.
- **Handoff SHA-256**
  `de395e7236b5abf824b49fbef6f72e197fdcbdf3006ec3a06ffa7a2d9050d209`
  for [T1](../validation/T1-qwen-turbo.md).
- **Exposure and disposition** Used headless dependencies and synthetic
  fixtures. No model payload, user Hub snapshot, research corpus,
  third-party target implementation or client source was read.
  No downloads, GPU execution or accidental exposure.
  [P7 experiment and GPU handoff](../validation/P7-repeat-jobs.md).

## P7 phase 2 implementation session, 2026-12-29

- **Role and scope** Codex implementer and CPU tester on
  `m/p7-repeat-jobs`. The user approved fixing the slow follow-up images.
  Claude, as coordinator and reviewer, selected staged direct reads based
  on its phase 1 GPU measurements. Claude owns independent final GPU review.
- **Inputs** User approval to fix the slowdown, Claude's loading decision
  and measurement table, the phase 1 branch and validation handoff with SHA-256
  `176fc6e2748c5b57a93f15f391eb4c5c3248585e02dc6fa7f902f1c9e5675267`,
  T1 and affected ADRs, product and test source, catalog role tables,
  native build setup, checked-in schemas and the `v0.4.0` schema directories.
  Read generated phase 1 request and metrics JSON to verify geometry
  and recover the full PNG digests. Continued using the Rust development
  and Cargo skills.
- **Disposition** Sandboxed headless checks used an empty Hub and
  synthetic fixtures. The implementation session ran no GPU jobs and made
  no downloads. No model payload, research corpus, third-party target
  implementation or client source was opened.
  [P7 comparison and handoff](../validation/P7-repeat-jobs.md).

## Engine 0.5.0 release implementation session, 2026-12-29

- **Role and scope** Codex implementer and CPU tester on
  `release/0.5.0` from `5aacea0`. The user authorized the version and
  assigned the final checks, merge and tag to Claude.
- **Inputs** User assignment, AGENTS.md, README, CHANGELOG, PLAN,
  release history since `v0.4.0`, 0.4.0 release notes, requirements,
  support matrix, public schemas and fixtures, third-party notices and
  license inventory, ADRs 0034–0037, T1 and P5–P7 validation records,
  affected Engine and build source, and Hugging Face CLI documentation
  for command syntax. Applied the project development, Rust and Cargo
  skills.
- **Handoff SHA-256**
  - T1 `ba53e08d227936f624dd71a0f220ce67578f6e183c5f786ee0396669d41350e1`
  - P5 `1567af4b36e7f4a1e0dfda9bab7006b12f4968d3b6d7b3be6e8dc97768bcf6d7`
  - P6 `79d95740c6b523083f451ffac55478439255ff133256a9bde00580bdd7570116`
  - P7 `d9d815792ae673d75bfc5d97ea9d2017ea2420f2c64a93fc4a001bae933e3f83`
- **Disposition** Used locked offline dependencies, headless MLX,
  synthetic fixtures and a newly empty Hub root for CPU checks.
  No GPU execution, model access or downloads. No research corpus,
  third-party target implementation or client source was opened.
  [Release notes and verification handoff](../validation/0.5.0-release-notes.md).

## P8 Z-Image terminal step implementation session, 2026-12-30

- **Role and scope** Codex implementer and CPU tester on
  `perf/z-image-terminal-step`. Claude owns independent review.
- **Inputs** User assignment, AGENTS.md, OPT-002, PLAN, README, CI and
  native build instructions, Engine pipeline and service code, reference
  tests, fixture definitions, frozen tolerances and measurement tools.
  Applied the project development, Rust and Cargo skills.
- **Handoff SHA-256**
  - Original Z-Image spec `2430f8aea7bff7dd99965cc3fa92a7b7c6d19543c3f86ec8097682002413ba06`
  - Z-Image reference fixture `a3403885cbc5c12ca337508116d4de86f53c1e4ba6ad0579c88098b26835a838`
  - Frozen tolerances `943cfbc9d5df26c26bddc39e4b1aab0bd7b76c2590cc64387053c635a58736a3`
- **Disposition** Used headless MLX, an empty Hub and synthetic inputs.
  No GPU execution, model access or downloads. No research corpus,
  third-party target implementation or client source was opened.
  [P8 validation](../validation/P8-z-image-terminal-step.md).

## T2 Turbo reference research session, 2026-12-30

- **Role and scope** Codex researcher / specifier on
  `r/t2-turbo-reference`, based on
  `076ad4a17e7067aa795a994752fd99e77617292c`. The user authorized
  independent reference preparation. Claude owns GPU captures and
  independent handoff review. Numerical qualification and the tolerance
  decision remain pending.
- **Repository inputs** User assignment, AGENTS.md, README, PLAN,
  relevant requirements, clean-room process and license inventory,
  verification strategy, Q1 reference and T1 review, the Qwen base and
  Turbo specs, Q1 fixture and noise files, Q1 oracle and dependencies,
  and the Q4 diagnostic request helper and native setup instructions.
  No product code under `crates/` was read or written. The sole read
  under that directory was the Turbo asset receipt, which is data
  (SHA-256 `01242f419ee9a1d0a426d1777d9c6013a0750fa2977292fc9b433cc9d89f36dd`).
- **Research inputs** The local Turbo snapshot at
  `fc13ba1986fcb905854dc8de2f52eee395f49b5b` and the base snapshot at
  `d26bb61231c349cf6b7896fa83353113880e1ba3` for Q1 verification.
  Streamed file bytes for identity. Inspected Turbo model index,
  scheduler config, processor, model card and VAE dtype headers. Ran
  CPU metadata probes and synthetic models only. Consulted the
  QwenImage21 pipeline and FlowMatchEuler scheduler source shipped in
  the Diffusers 0.43.0 locked wheel and the upstream schedule change
  [Diffusers PR 14950](https://github.com/huggingface/diffusers/pull/14950).
  Used Q1 reference timings and cached wheels, the existing uv binary,
  and a freshly provisioned CPython 3.12.16. The Q1 wheel lock's
  SHA-256 is `696d852851755339d753a04443e38a6185547bde399163a143310d4720c3c7c0`.
- **Handoff SHA-256**
  - `docs/validation/T2-qwen-turbo-reference.md`
    `0a4880f0e52fef3a190018bd916e7e911beadfd48d5fbcd74ad233f4862bd338`
  - `tests/fixtures/reference/qwen-image-2.1-turbo-inputs.json`
    `62b31e58441f81c62deb0b09075e5f24200068bc87fbff93c581f9faf781f219`
  - `tools/oracle/qwen_image_21.py` (research execution only)
    `8c98cdeda037ff1ad351de293ba512d0f6bc2eb718377b624826daf9a395097e`
- **Exposure and disposition** Third-party source access was deliberate
  and confined to the reference research role. The handoff contains
  observations, deterministic inputs and original oracle instrumentation.
  No production implementation, client inputs, stored login, model
  downloads, trained-parameter inference or GPU execution. No accidental
  exposure. Research writes outside the worktree were confined to
  the assigned T2 area. Keep the candidate out of implementation
  inputs until Claude reviews the handoff and the user records any
  applicable decision.

### T2 implementation (2026-12-30)

- **Role and scope** Implementer / tester for the Qwen-Image-2.1-Turbo
  replay, on `m/t2-turbo-qualification` from reviewed handoff `a312e9f`.
- **Inputs** Read the reviewed handoff and input fixture listed below, the
  project instructions and relevant requirements, verification and
  development docs, the Q1 reference and Q3 replay records, existing
  Engine Qwen code and tests, model-store pin and memory metadata, and the
  native build environment. Used the corrected Q1 evidence to run the
  base CPU replay (manifest SHA-256
  `f28c2904fc50f6954dc38f8d54ccc49b024fd9c26b74d96028ec00b66ed70614`).
  CPU builds used the project's pinned native inputs.
- **Handoff SHA-256**
  - `docs/validation/T2-qwen-turbo-reference.md`
    `0a4880f0e52fef3a190018bd916e7e911beadfd48d5fbcd74ad233f4862bd338`
  - `tests/fixtures/reference/qwen-image-2.1-turbo-inputs.json`
    `62b31e58441f81c62deb0b09075e5f24200068bc87fbff93c581f9faf781f219`
- **Exposure and disposition** No Oracle tooling, research corpus or
  third-party implementation source consulted. No model weights or GPU
  execution used in this implementation session. No accidental exposure.

### T2 sensitivity follow-up (2026-12-30)

- **Role and scope** Implementer / tester on `m/t2-turbo-qualification`
  from replay candidate `87d59ab`. Added test-only controls for the
  reported trajectory differences.
- **Inputs** Used the same reviewed handoff and input hashes recorded
  above, the Engine's Q3 diagnostic and served arithmetic, the Turbo
  summary, and the CPU evidence and four Engine replay logs. Verified
  the reviewed manifest digest
  `92bffa2e6117df9a6538494624a3fe600516a96237c26f9f6ff96bfd057b9730`.
  The repairs visual observation is Claude's.
- **Exposure and disposition** No Oracle tooling, research corpus or
  third-party implementation source consulted. No accidental exposure.

### T2 native step follow-up (2026-12-30)

- **Role and scope** Implementer / tester on `m/t2-turbo-qualification`
  from sensitivity candidate `362c405`. Added the test-only native
  step probe and recorded the completed review runs.
- **Inputs** Used the prior reviewed handoff and input hashes, existing
  Engine replay and Q3 diagnostic code, the verified Turbo summary
  identified above, and the Engine replay, sensitivity and workspace
  review logs. The repairs crop observation and five isolated workspace
  test reruns came from Claude's review report.
- **Exposure and disposition** No Oracle tooling, research corpus or
  third-party implementation source consulted. No accidental exposure.

### T2 native FP32 follow-up (2026-12-30)

- **Role and scope** Implementer / tester on `m/t2-turbo-qualification`
  from candidate `1003997`. Added the test-only blockwise FP32 step control.
- **Inputs** Used the prior reviewed handoff and input hashes, Engine
  denoiser and weight-loading code, the verified Turbo summary identified
  above, and the native step logs and token-error report. Original-side
  perturbation and FP32 observations came from the follow-up report.
- **Exposure and disposition** No Oracle tooling, research corpus or
  third-party implementation source consulted. No accidental exposure.

### T2 full native FP32 follow-up (2026-12-30)

- **Role and scope** Implementer / tester on `m/t2-turbo-qualification`
  from candidate `00de51d`. Added the test-only native FP32 trajectory.
- **Inputs** Used the prior reviewed handoff, the existing controls,
  the native FP32 and BF16 step logs, and the original-side comparison
  values supplied in the follow-up.
- **Exposure and disposition** No Oracle tooling, research corpus or
  third-party implementation source consulted. No accidental exposure.

### T2 sensitivity follow-up, 2026-12-30

- **Role and scope** Same researcher / specifier context, based on the
  committed reference candidate `a312e9f`. Prepared a separate
  initial-noise diagnostic. Claude owns the GPU variants. The original
  oracle and completed reference evidence were opened read-only and
  remain unchanged.
- **Inputs and verification** Read the original oracle, the installed
  Diffusers 0.43.0 latent preparation entry point, reference captures
  and receipts, decode-control artifacts, private timing and review
  records, and Claude's Engine findings supplied by the user. Rehashed
  all 76 reference manifest entries, compared repeat and decoder control
  output bytes, checked the full proposal arithmetic and reviewed the
  reference images. The locked miniature passed seed-zero byte parity
  and the nonzero capture check. All planned input draws passed the
  deterministic one-ULP bound. Original manifest SHA-256
  `92bffa2e6117df9a6538494624a3fe600516a96237c26f9f6ff96bfd057b9730`.
- **Follow-up handoff SHA-256**
  - `tools/oracle/qwen_turbo_sensitivity.py` (research execution only)
    `d912bd2a191bb6e6b788a392802f933e12448122686393d2158c8fc2a339b9f6`
  - `docs/validation/T2-qwen-turbo-reference.md`
    `c94178abaa260365d48428d8ceb6e9ddca35781d9de837b66cc19b67adc3e79b`
- **Exposure and disposition** No additional product code, client
  inputs, login, downloads or GPU execution in this context. No
  accidental exposure. The Engine findings remain reviewer input.
  Sensitivity measurements, their interpretation and any qualification
  decision remain pending.

### T2 native denoiser replay follow-up, 2026-12-30

- **Role and scope** Same researcher / specifier context on
  `r/t2-turbo-reference`, based on `290d021`. Recorded the finished
  noise sensitivity results and prepared fixed-input native replay.
  Claude owns GPU execution and supplied the Engine observations.
- **Inputs and verification** Read the eight sensitivity receipts and
  regenerated their summary. Checked recorded hashes of the variant
  images and tensors and recomputed exceedances against the original
  proposal. Read the original oracle, the pinned native BF16 trajectory
  and run records, the native timing reports, the Diffusers 0.43.0
  pipeline and transformer cache interfaces, and the reported Engine
  comparisons. Verified the pinned original manifest and oracle
  digests. The locked miniature reproduced velocity bytes at indices
  0, 1 and 2. A locked CPU comparison of synthetic native-shape
  velocities exercised all 15 pairs with an external Engine-format
  export and localized the injected token. Runbook shell syntax passed.
- **Follow-up handoff SHA-256**
  - `tools/oracle/qwen_turbo_step.py` (research execution only)
    `202c6cd34256080cce9fcb2453f71b63c49777d6762dd2ddc850151b68326be8`
  - `docs/validation/T2-qwen-turbo-reference.md`
    `142be53b1cb0598113d59d11a5f91d2bde6788e6fe8723f9e2b8afb3f72a57ee`
- **Exposure and disposition** No additional product code, client
  inputs, login, downloads or GPU execution in this context. No
  accidental exposure. The existing oracle scripts and artifacts
  remain unchanged. Native replay and the diagnosis of the Engine
  deviation remain pending.

### T2 Turbo acceptance decision (2026-12-30)

- **Role and scope** Implementer / tester on `m/t2-turbo-qualification`
  from the merged candidate `aef61a5`. Implemented the user-approved
  FP32 trajectory and isolated BF16 gates for Turbo.
- **Inputs** Used the prior reviewed handoff, the merged T2 reference
  report, manifest-bound measurements, historical Engine logs and the
  user decision supplied in the follow-up. Checked the merged
  `WeightShard::read_tensor` API against the Qwen call site.
- **Exposure and disposition** No Oracle tooling, research corpus or
  third-party implementation source consulted. No accidental exposure.

## Delayed cache ctime repair · 2026-12-30

- **Role and inputs** Codex implementer and tester on `m/fix-delayed-ctime`
  from `97fccd1`. Read the user report, repository instructions,
  requirements MOD-001–007 and AT-06, ADRs 0009, 0031 and 0037, E4 and E5
  validation, and the Engine's loader, adapters and test fixtures.
- **Boundary** Used prepared native inputs, synthetic shards and an empty
  Hub. No research corpus, third-party target source, real weights or GPU
  tests. No accidental exposure observed. No research handoff.

## 2026-12-30 · SW0 Swift implementation

Session SW0-impl-1, implementation and CPU testing on `m/swift-engine` at
`4e4aa29`. Inputs were the assignment, AGENTS, PLAN, README build instructions,
G1/G10 build notes, native build scripts and pins, workspace manifests, Engine
model-mlx ops, tests, VAE, Qwen3 and service excerpts, installed Apple SDK and
Metal headers, Swift interfaces and local Apple documentation (release 2236).
Received SHA-256 digests before edits:

- SW plan `17da6a0afbb1a259254fd75668df03eca96cf358ea6ef4e27177b73eb189aca0`
- flux2-klein-4b.md `c86edfdcc3b5b0d24dfffec331ead0c3f7f598299bf18052587d9731f0858c2d`
- qwen3-and-vae.md `f3eb9ef2365315b0a78bb205aa576e3fb771a876ea661b018141be15d9d0d5ea`

Sandboxed, offline. No research workspace, third-party inference source, client
or model contents opened. Dependency build diagnostics only. No known exposure.
Outgoing draft source and findings in Git for separate GPU execution and review.

## 2026-12-30 · SW1 Swift implementation

SW1-impl-1, implementation and CPU testing, `m/swift-engine` at `b760530`.
Same sanitized Klein and Qwen3/VAE handoffs as SW0, plus the Klein role
table, SW plan, coordinator timings, Engine flux, model-mlx and model-mapped
code and tests, G3 reference notes, fixtures, frozen limits, Apple SDK
headers, pinned tokenizer and four safetensors headers. No research corpus
or third-party implementation source opened. Offline black-box calls only.

Seed compatibility uses Threefry2x32-20 (Salmon et al., *Parallel Random
Numbers: As Easy as 1, 2, 3*, 2011) and observed CPU results. The service
uses the hex seed as a 64-bit key, samples FP32 normals and casts to BF16.
An offline CPU-only build of the pinned MLX dependency supplied black-box
witnesses for 8, 32768, 131072 and 1843200 values. Full BF16 hashes are in
the Swift tests. The Rust tokenizer supplied the Unicode token witnesses.

The 15288-byte `Normal.bin` is numeric calibration data. To reproduce it,
evaluate the CPU FP32 inverse error function on i / 2²⁴ for integers from
0 through 2²⁴−1, multiply by FP32 √2, then cast to BF16. Starting with
previous value zero, emit only changes in increasing index order as a
little-endian UInt32 index followed by the UInt16 BF16 bits. SHA-256
`5b6ae64c5db8e6be0ae8e3722cd529a35237793b879fbd2d5bd8e30441e12372`.
No learned coefficients or target source are part of the table.

SW1-impl-1 continued at `c40046c` with the coordinator's GPU verification
rows and job measurements, the Engine's R1 validation note and block index
(SHA-256 `6eed4f582521d0eb6da14143e2f11ee2d8abb23577a6f9d6b2d13acf8bdf2c68`),
the same Rust operations and specs, and installed MPSGraph, MPSNDArray
and Metal residency headers. CPU phase checks used the R1 index hashes.
No external block captures or GPU execution in this sandbox.

SW1-impl-1 continued at `d13f806` with coordinator probe rows and timing
results, the same R1 index and G3a fixtures, the Engine's Swift graphs and
SW0 MPP kernels, and installed Metal tools. The CPU tier checks the R1
reader, sweep selection and FP64 sample calculations. Kernel execution
and trajectory results remain with the coordinator.

SW1-impl-1 continued at `14c63a6` with the coordinator's round 3 precision
and sweep measurements, the Engine's G6b bisect in RESULTS, FLUX model
test and fixture index, and schema 8 frozen tolerances. Pitcher stage
metadata and exact inputs were checked locally. Its external tensor files
and all GPU measurements for the new variants require the coordinator.

SW1-impl-1 continued at `6100b7c` with coordinator round 4 trajectory,
small-product and timing results and the owner's core decision. Reviewed
the Engine Klein and Qwen/VAE specs, tensor roles, G3a fixture index,
schema 8 limits, Swift pipeline, Rust FLUX predictor and model tests,
and shared Engine MLX operations. Built the isolated Rust control offline
and checked Swift graph dtypes, cached inputs, exact stages and Metal
compilation locally. No third-party inference source or research workspace
was used. Same-input GPU evidence and the teacher decision remain open.

SW1-impl-1 continued at `5d5cd39` with the independent review, coordinator
timings and 15 teacher reports. Checked the Engine contracts, model-store
clone and verification logic, asset catalog, Klein and Qwen/VAE specs,
Swift and draft sources, and installed clonefile, MPSCommandBuffer and
MPSGraphExecutable headers. Local work used cached assets read-only,
Swift CPU tests, offline Metal compilation and an offline Rust draft build.
Review fixes await GPU execution and the teacher decision.

SW1-impl-1 continued at `706675f` with the second review and coordinator
cold-start observations. Used Engine sources, Apple SDK interfaces and
read-only pinned assets for fresh-clone CPU scans and tokenizer timings.
Checked release SwiftPM, CPU tests and available exact fixtures. External
pitcher noise, GPU timings and the teacher decision remain open.

SW1-impl-1 continued at `1d9815f` with the owner’s retrospective teacher
decision, coordinator GPU results, local teacher records, Engine Euler
implementation, reference fixtures and existing witness tools. The old
reports omit mean absolute error and the saved Swift32 tensors. The new
24-pair evidence requires a separate GPU run.

SW1-impl-1 continued at `eafd21e` with the third independent review,
Engine request and isolation code, teacher tools and Swift verifier.
The build manifest identifies the two producer binaries and Metal resources.
The coordinator runs the GPU evidence collection.

SW3a implementation at `28b57da` used the Engine CLI, daemon, contracts,
MCP and store sources, Swift package, ADRs, published schemas and fixtures.
Compared the local Rust baseline CLI as a black box. Inspected main through
`4438be3` for service changes without merging. No external inference source
or research materials were used.

SW3b implementation at `64cbe9d` used Engine store, CLI, contracts and
daemon sources, the pinned Klein catalog and tensor roles, Apple system
APIs and the local Rust 0.5.0 binaries. Read the cached snapshot for CPU
verification and used isolated test roots for all writes. Checked release
changes on main through `932c76b` without merging. No third-party inference
source, research corpus or external download was used.

SW3c implementation on `552fa65` used the Engine daemon, CLI, contracts,
model store, Klein service and PNG encoder, repository schemas and fixtures,
the SW2 measurements and Apple system APIs. CPU checks used temporary
roots, local Rust binaries, socket pairs and a fake generator. No GPU,
third-party inference source, research corpus or external download was used.

SW3a and SW3b review fixes on `d72dd6b` used the independent review,
Engine store and daemon sources, system APIs, synthetic fixtures and
the Rust 0.5.0 CLI. Offline interoperability used the pinned Hub as a
read-only source and temporary stores for all mutations. No third-party
inference source, research corpus, GPU or public download was used.

SW3c review fixes on `b0fd22c` used the independent service review,
Engine Rust registration, admission, job and export code, Swift sources,
system SDK, local fixtures and the Rust 0.5.0 CLI. Tests used temporary
stores, socket pairs and a synthetic generator. Exact input checks read
the pinned snapshot with temporary receipts. No third-party inference
source, research corpus, GPU or public download was used.

SW3c verification memory follow-up on `e7bcea7` used Engine Swift code,
system APIs, synthetic files and read-only pinned assets. The CPU timing
compared serial and three-reader hashing. Store interoperability used
temporary roots. No GPU, third-party inference source, research corpus or
public download was used.

SW3 review 5 and 3d, 2026-12-30. Codex implementation and CPU tests.
Inputs were the review of `e7bcea7`, Engine Rust and Swift sources, schemas,
fixtures, the system SDK and read-only pinned assets. At the owner's request,
checked Studio's CLI selection, contracts and live test entry points read-only
for integration. No client dependency, third-party inference source, research
corpus, GPU run or public download.

SW4, 2026-12-30. Codex implementer and CPU tester. Inputs were the Engine's
SW3 review, registry, Swift and Rust sources, ADRs 0013 and 0014, P8 decision,
Z-Image and shared Qwen3/VAE specs, role tables, G3a fixtures and captures,
frozen tolerances, pinned cache files, existing BF16 noise calibration and
Apple SDK. Used the Rust control as a black box. Its CPU random call required
Metal here. No GPU execution, third-party inference source, research corpus
or downloads.

SW4 trajectory follow-up, 2026-12-30. Same implementation role. Compared
G3a capture inputs, measured BF16 versus FP32 and checked Apple scalar and
Accelerate logarithms against the coordinator's Rust noise dump. Used the
prior SW4 inputs, host results and R2 findings. No GPU execution or downloads.

SW4b follow-up, 2026-12-30. Same implementation role. Read the host
sweeps and independently recomputed the Rust control distances from its
trajectory dumps and G3a FP32 captures. Benchmarked CPU reads and conversion
on anonymous clones of the pinned Z-Image and Klein assets. No GPU execution,
third-party inference source, research corpus or downloads.

SW3 review 7 and SW4 integration, 2026-12-30. Same implementation role.
Used the independent review, ADR 0023, Engine Rust admission, model store,
history, telemetry and runtime tests, the Swift implementation and prior
loader measurements. CPU tests with synthetic stores. No GPU execution,
third-party inference source, research corpus or downloads.

## Engine 0.5.1 release implementation session, 2026-12-30

- **Role and scope** Codex implementer and CPU tester on
  `release/0.5.1` from `4438be3`. The user requested preparation of
  the source candidate as 0.6.0 and then chose 0.5.1. Claude renumbered
  the version and the affected documentation. Claude owns independent review and the final
  release checks. Merge, tag and push await user authorization.
- **Inputs** User assignment, AGENTS.md, README, CHANGELOG, PLAN,
  requirements, release history since `v0.5.0`, 0.5.0 release notes,
  P8, P6, T2 and E5 validation, ADR 0031, public schemas and contracts,
  Cargo manifests and lock, native build instructions, support matrix,
  third-party notices and license inventory. Applied the Rust and Cargo
  skills.
- **Validation handoff SHA-256**
  - P8 `e4b9124d0d259938218fb899fdfe8b6ecd18bbd048da2dc6812a59d1bb9a3327`
  - P6 `c3a8b47c62e75d8a0252a24bd8765a6c3423be52e282ab037b6811eba7e1c797`
  - T2 qualification `f32b63e39f837eac346771407450212926d7939715f095f8239f2fa1dc9948c4`
  - E5 `0bd4d8715b1de5d4e80e69cc08a107dfa2d65414f6e0056593dc6916bda24eb3`
- **Disposition** Used prepared native inputs, headless MLX, locked
  offline dependencies and an empty Hub cache. No GPU execution,
  model access or downloads. No research corpus, third-party target
  implementation or client source was opened. No accidental exposure.
  [Release notes and verification handoff](../validation/0.5.1-release-notes.md).

## SW5 Qwen implementation, 2026-12-30

Codex implementer on the Swift milestone branch at b0f0dd2. Read the Engine
contracts and Rust implementations, Q1–Q4, T1–T2, ADRs 0032, 0033, 0036 and
0037, release notes, integration review, pinned catalogs, tensor roles,
tokenizers, weight headers, exact fixtures and local Q1/T2 captures. Base spec
SHA-256 `43cf91889d99718bbc158c861506752dca504c35ef199b8f73c753e89d3cc759`,
Turbo delta `a015b140086df91839ee041f86654f63dcfd45fa273ce3bbb741ebcc171e532c`.
CPU tier only. No third-party inference source, research corpus or client
source opened. No downloads or accidental exposure.

SW4 review 8 fixes and SW5 follow-up, 2026-12-30, implementer on 3ffd717.
Read the review, owner decision, Engine service and inference paths, pinned
G3a, Q1 and T2 captures and host timing records. CPU checks included a
read-only page-touch probe on anonymous Turbo clones. The scope and clean-room
boundary above are unchanged. No GPU execution or accidental exposure.

SW7 source switch, steps 4–5, 2027-01-01. Implementer on `3531e24`.
Used the switch plan, repository source and build configuration, release
records, license inventory and validation results. No new handoff, model
access, third-party inference source, research corpus or accidental exposure.
CPU tier only.

2027-01-01 · Implementer on `95fb52d`. Checked temporary root handling
using the Engine store, isolation code, test fixtures and a Foundation
path probe. CPU tests only. No new handoff or accidental exposure.

2027-01-01 · Implementer on `2ee0c58`. Used the reported CPU failures,
Engine service code and local test fixtures. CPU tier only. No new
handoff or accidental exposure.
