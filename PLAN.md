# Plan — Resut Engine

[Requirements](docs/requirements/Resut_Engine_Requirements.md) · [Roles and review](AGENTS.md) · [Changelog](CHANGELOG.md)

## Current state

Engine 0.7.0 is the first version written in Swift. It replaced the Rust version on
1 January 2027 after the [final comparison](docs/validation/SW-swift-engine.md#sw7--final-comparison-with-rust-051-2026-12-31). The repository is public.

The current release is [`v0.7.1`](https://github.com/brampf/resut-engine/releases/tag/v0.7.1). Next are the open items below.

The [memory plan](docs/adr/0023-memory-budget.md) reserves at least 2.5 GiB of workspace for FLUX.2 klein's FP32 text encoder.

## Open items

1. **Repeat the accuracy checks after changes to the math.** [What to run after which change](docs/validation/verification-strategy.md#5-after-a-change)
   Investigate any `WORSE` result against the [0.7.1 baseline](tests/fixtures/reference/accuracy-baseline.json).
2. **Same seed, other program.** A seed gives the same image again in the Engine. It does not
   give the image another program draws from that seed. This stays a documented limit unless a client needs it.
3. **Accuracy for 0.8.** All 40 open pictures pass since FLUX.2 klein and Qwen-Image-2.1 Turbo read the prompt in FP32. FLUX.2 klein also keeps time and sample in FP32.
   [Results](docs/validation/V1-more-pictures.md#results) The owner accepted the smaller lead of two Turbo pictures (pear, portrait).
   Open: Z-Image, which has the smallest lead (0.07 bits). Small changes did not help there. Keep night and market for release,
   then replace the baseline.
4. **Refusal under real memory pressure** was not triggered on purpose in the physical tests.
5. **Qwen-Image-2.1-Turbo:** the source of a small offset in the first step is not known.
6. **Preview of the memory decision.** A command that says whether a request would fit, without
   creating a job, is a possible addition for Studio. Not scheduled.

Later: image editing, several reference images and LoRA, where a model supports them.

## Milestones

| Result | Date |
|---|---|
| Process, licenses, references and limits | 2026-12-05/06 |
| First version in Rust: FLUX.2 klein and Z-Image Turbo | 2026-12-06 |
| Measurement builds, lower memory use, source release | 2026-12-08/18 |
| Model management, larger sizes, FLUX 3, Hugging Face cache | 2026-12-19/20 |
| Qwen-Image-2.1 and Turbo, full models only | 2026-12-20/30 |
| [The Engine in Swift](docs/validation/SW-swift-engine.md), all five models, Rust removed | 2026-12-30/01-01 |

[The full plan up to 0.7.0](https://github.com/brampf/resut-engine/blob/80d4d4f26e75ce8aa910667b29e450e4df78ea5e/PLAN.md) keeps the assignments, decisions and candidate commits.
