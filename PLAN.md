# Plan — Resut Engine

[Requirements](docs/requirements/Resut_Engine_Requirements.md) · [Roles and review](AGENTS.md) · [Changelog](CHANGELOG.md)

## Current state

Engine 0.7.0 is the first version written in Swift. It replaced the Rust version on
1 January 2027 after the [final comparison](docs/validation/SW-swift-engine.md#sw7--final-comparison-with-rust-051-2026-12-31)
and the [switch checks](docs/validation/SW7-switch.md). The repository is public.

**Next:** hosted checks pass on the release commit, then the tag `v0.7.0` and the release page.
Both need the owner's approval.

## Open items

1. **Repeat the accuracy checks after changes to the math.** Any change to kernels, graph
   structure, operation order or the macOS SDK reruns the acceptance checks for all five models
   and measures memory peaks again. [Verification strategy](docs/validation/verification-strategy.md)
2. **Same seed, other program.** A seed gives the same image again in the Engine. It does not
   give the image another program draws from that seed. This stays a documented limit unless a client needs it.
3. **Refusal under real memory pressure** was not triggered on purpose in the
   [physical tests](docs/validation/G9b-restart.md).
4. **Qwen-Image-2.1-Turbo:** the source of a small offset in the first step is not known.
   [Acceptance decision](docs/validation/T2-qwen-turbo-qualification.md#acceptance-decision)
5. **Preview of the memory decision.** A command that says whether a request would fit, without
   creating a job, is a possible addition for Studio. Not scheduled.

Later: image editing, several reference images and LoRA, where a model supports them.

## Milestones

Records marked "Rust" describe the earlier implementation. Their measurements do not apply to 0.7.0.

| Milestone | Result | Date | Record |
|---|---|---|---|
| G0–G3, R1, R2 | Process, licenses, feasibility (Rust), references and tolerances | 2026-12-05/06 | [G0](docs/validation/G0-clean-room-licensing.md) · [G1](docs/validation/G1-mlx-feasibility.md) · [G3](docs/validation/G3-reference.md) |
| G4–G6 | Public commands, FLUX.2 klein and Z-Image Turbo (Rust) | 2026-12-06 | [Results](docs/validation/RESULTS.md) |
| G7, G8 | Measurement builds, lower memory use, 8-bit and 4-bit models, since retired (Rust) | 2026-12-08/14 | [Results](docs/validation/RESULTS.md) |
| G9, G10 | Tests on the reference Mac and source release (Rust) | 2026-12-18 | [G9b](docs/validation/G9b-completion.md) · [G10](docs/validation/G10-source-release.md) |
| E4, P3, P4 | Model management and QHD sizes (Rust) | 2026-12-19 | [E4](docs/validation/E4-model-management.md) · [P4](docs/validation/P4-qhd.md) |
| N1–N5 | FLUX 3 Image klein (Rust) | 2026-12-19/20 | [N4](docs/validation/N4-flux3-inference.md) |
| E5 | Use the Hugging Face cache directly (Rust) | 2026-12-20 | [E5](docs/validation/E5-cache.md) |
| Q1–Q4 | Qwen-Image-2.1 (Rust) | 2026-12-20/29 | [Q4](docs/validation/Q4-qwen-image-qualification.md) |
| E7, T1, T2 | Full models only, Qwen-Image-2.1-Turbo (Rust) | 2026-12-29/30 | [T2](docs/validation/T2-qwen-turbo-qualification.md) |
| SW0–SW7 | The Engine in Swift, all five models, switch | 2026-12-30/01-01 | [Swift milestones](docs/validation/SW-swift-engine.md) |

[The full plan up to 0.7.0](https://github.com/brampf/resut-engine/blob/80d4d4f26e75ce8aa910667b29e450e4df78ea5e/PLAN.md) keeps the assignments, decisions and candidate commits.
