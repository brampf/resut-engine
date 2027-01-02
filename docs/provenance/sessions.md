# Who worked on what

[Clean-room process](clean-room-process.md) · [License inventory](license-inventory.md)

This page sums up how the Engine was written and what each side was allowed to see.
The [full log](https://github.com/brampf/resut-engine/blob/80d4d4f26e75ce8aa910667b29e450e4df78ea5e/docs/provenance/sessions.md) up to 1 January 2027 has one entry per session,
with its inputs, handoffs and checksums.

## Roles

| Role | Who | Work |
|---|---|---|
| Researcher | Separate Codex sessions | Read papers, model cards and permitted reference source. Ran reference programs as black boxes. Wrote the [specs](../specs/) and fixtures. Wrote no product code. |
| Implementer | Codex sessions | Wrote the Engine from the specs, fixtures, Apple's SDK and public documentation. Did not open the research files or other engines' source. |
| Reviewer | Claude sessions | Planned the work and reviewed each handoff and milestone. |
| Decision owner | The project owner | Approved the process, tolerances, merges and releases. |

## Research sessions

Only these sessions read third-party source, and only after checking its license.

| Session | Date | Subject | Source read |
|---|---|---|---|
| G0 | 2026-12-05 | Process and licenses | None. Metadata and license texts only |
| G3, G3a | 2026-12-05/06 | References for FLUX.2 klein and Z-Image | Parts of Diffusers `ad3a3af` |
| R1 | 2026-12-06 | Block contracts for both models | Parts of Diffusers `ad3a3af` and Transformers 4.57.6 |
| R2 | 2026-12-06 | Z-Image in FP32 | Z-Image transformer source, parts of Diffusers 0.37.1 and one MLX kernel selection. Also read Engine code to compare results |
| R3 | 2026-12-08 | Quantization, since retired | None. Public documentation, libraries run through their interfaces |
| R4 | 2026-12-19 | Z-Image at QHD | None reported. Black-box runs |
| N1 | 2026-12-19 | FLUX 3 Image klein | Parts of Diffusers 0.43.0 and Transformers 5.27.1 |
| Q1 | 2026-12-20 | Qwen-Image-2.1 | Parts of Diffusers 0.43.0 and Transformers 5.27.1 |
| T2 | 2026-12-30 | Qwen-Image-2.1-Turbo | Parts of Diffusers 0.43.0 and one of its public change requests |

## Implementation

| Period | Work |
|---|---|
| 2026-12-05 to 2026-12-30 | Engine 0.1 to 0.5.1 in Rust on MLX |
| 2026-12-30 to 2027-01-01 | Engine 0.7.0 in Swift, Metal and MPSGraph. Its inputs were the specs, fixtures and the project's own Rust version. |

The implementation entries record no access to the research files or to another engine's source.

## What did not go perfectly

- **G0:** four replies from GitHub's commit interface contained source patches. They were not displayed, stayed in the research area and reached no implementer.
- **Planning:** the first [verification strategy](https://github.com/brampf/resut-engine/blob/swift-migration-evidence/docs/validation/verification-strategy.md) used ideas from a summary of Siliconed's public documentation. The first implementer read it before this was written down. It contains concepts, no source.
- **Qwen-Image:** an earlier research session saw a short piece of pseudocode and a workflow fragment. Q1 records that neither was used or passed on.
- **G9a:** a failed OpenSSL build printed an include line. No source file was opened.

## Limits of this record

- Sessions often ran with broad read access to the disk. The separation relied on instructions and records, not on a technical barrier.
- Nobody can know what the AI models saw in training.
- This is a careful working method, not a legal guarantee.

## New entries

Add one line per milestone: date, role, version, inputs, and any handoff or exposure.

- 2027-01-01 · Implementer on `2ee0c58`, then reviewer. Made the CPU tests independent of the host's memory and core count. Inputs: GitHub's test logs and Engine code. No handoff, no exposure.
- 2027-01-01 · Reviewer. Shortened this log, the plan and outdated requirement text. No product code, no exposure.
- 2027-01-01 · Reviewer. Rewrote decisions, checks and agent instructions for the Swift Engine, moved Rust records to the archive tag and described the development process. No product code, no exposure.
- 2027-01-01 · Implementer. Checked documentation against Engine code, tests and records. Markdown only, no exposure.
- 2027-01-01 · Implementer on `00b7ee5`, then reviewer. Added the error code for unknown request revisions, noise tests and single-stage checks for FLUX.2 klein. Inputs: Engine code, published Threefry test values, own recordings. No exposure.
- 2027-01-01 · Implementer on `2a8e2b3`, then reviewer. Added `resut prompt count` and moved the tokenizer. Inputs: Engine code and public formats. No exposure.
- 2027-01-01 · Implementer on `568c8da`. Added accuracy verdicts, the batch runner and the 0.7.1 baseline using the owner's rules, Engine code, specs, fixture metadata and Engine recordings. No handoff or exposure.
- 2027-01-01 · Researcher V1 on `e19386e`. Project oracles, fixture formats, cached pins and pear recordings, Diffusers 0.43.0 CPU probes only. Handoff `docs/validation/V1-more-pictures.md` SHA-256 `19e246003431d6d6d22b467bfe1cff58b1551499ab717a0913b9b85050eeeb7a`. No new recordings or source exposure.
- 2027-01-01 · Implementer on `e19386e`. Single-stage baseline and V1 checks using Engine code, specs, measured stage results, the project’s variety fixture format and synthetic captures. No third-party source exposure.
- 2027-01-01 · Reviewer on `e19386e`. Ran the V1 recordings and Engine checks, recomputed the reference distances, wrote up the results and added `--missed` to the baseline script. Inputs: own recordings and Engine results. Images and distances of night and market not viewed. No exposure.
- 2027-01-02 · Implementer on `9ccd0c5`, then reviewer. FP32 text encoder for FLUX.2 klein and Qwen Turbo. Inputs: Engine code, own recordings, a throwaway experiment by the reviewer that compared two variants on the open pictures. Night and market not viewed. No exposure.
- 2027-01-02 · Implementer on `c232556`. FLUX.2 klein workspace floor using Engine code and the supplied 256×256 peak. No exposure.
- 2027-01-02 · Implementer on `c232556`, then reviewer. FP32 time and sample for FLUX.2 klein and a memory floor for small sizes. Inputs: Engine code, own recordings, a throwaway experiment by the reviewer. Night and market not viewed. No exposure.
- 2027-01-02 · Owner on `ab7e611`. Accepted the losses of Qwen Turbo against 0.7.1 in pear (−0.69 bits) and portrait (−0.92 bits). Both stay better than the 16-bit reference.
- 2027-01-02 · Reviewer on `08f2fd1`. Release 0.7.2: all 50 pictures including night and market for the first time, new baseline, timing against 0.7.1, MFLUX and Diffusers, Studio with all five models. No product code. No exposure.
