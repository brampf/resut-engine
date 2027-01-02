# Test and measurement records

Start with [Accuracy](../accuracy.md) and [Performance](../performance.md). They explain the
results in plain words. Read the records here only if you need the details.

| Read this | For |
|---|---|
| [Verification strategy](verification-strategy.md) | What to check after a change, and how |
| [Six more pictures](V1-more-pictures.md) | Separate reference recordings and the results of 0.7.2 |
| [The Swift Engine: results](SW-swift-engine.md) | Comparison with the Rust version, and failed attempts |
| [Release notes 0.7.2](0.7.2-release-notes.md), [0.7.1](0.7.1-release-notes.md) and [0.7.0](0.7.0-release-notes.md) | What changed for users |
| `tolerances*.toml` | The frozen limits. Never edit them without the owner's approval |

**How the references were made.** Long and detailed, needed only to repeat a reference or to understand a limit:
[FLUX.2 klein and Z-Image](G3-reference.md) · [FLUX 3](N1-flux3-reference.md) ·
[Qwen-Image-2.1](Q1-qwen-image-reference.md) · [Qwen Turbo](T2-qwen-turbo-reference.md)

**Archive.** Records of the Rust versions 0.1 to 0.5.1 are in the
[`swift-migration-evidence` tree](https://github.com/brampf/resut-engine/tree/swift-migration-evidence/docs/validation).
Their speeds, memory figures and commands do not apply to 0.7.
Version IDs in records from before 9 December 2026 were updated on 1 January 2027, after an earlier clean-up of the Git history.
