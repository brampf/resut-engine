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
