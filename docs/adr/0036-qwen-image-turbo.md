# 0036 Recommend the pinned Qwen-Image-2.1-Turbo profile

Accepted by the decision owner on 2026-12-29 for T1 (MOD-010).
The 40-step base was too slow in use. Recommend the publisher's Turbo
checkpoint at eight fixed steps and retain base as a separate model.

Both identities use the same Rust inference crate. Turbo selects the
fixed sigma grid and widens its BF16 decoder coefficients to FP32. The
base follows [ADR 0033](0033-qwen-image-inference.md) and its frozen Q4
record. The existing `qwen_image_euler` identifier denotes the shared
integrator. Each pin supplies its own schedule, assets and license link.
[Turbo spec delta](../specs/qwen-image-2.1-turbo.md)

Apply [ADR 0031](0031-hugging-face-cache.md). A complete verified snapshot
is immediately usable without import or conversion. Explicit loose-file
import remains available. The catalog verifies all files required by the
pin, including inactive tensors. This excludes the publisher's preview
images. The Engine leaves Qwen acquisition and license review to the user.

Charge 30,379,334,224 active bytes at runtime, including
1,012,281,936 FP32 decoder bytes. Also reserve the full active BF16 VAE
payload (506,140,968 bytes) while widening, in addition to the Q3 load
scratch and workspace. Private conversion size includes the stored BF16
VAE, so add its FP32 size increment to the private residency charge.
The memory estimate is conservative across staged component lifetimes.

The public revision remains 1. Turbo precedes base in the registry, which
drives offline and live list order, capabilities and the daemon's
deterministic eviction iteration. A list cursor identifies the preceding
pipeline. Earlier issued cursor IDs still work. Resuming after FLUX 3
now reaches Turbo before base. The existing schemas permit this order and
the extra row. A Studio 0.4.0 consumer conforming to the schemas can read
the new row and capabilities. The schema check cannot establish Studio's
display order or selection behavior.

Turbo's runtime and visual smoke are separate from numerical qualification.
The publisher supplies a fixed schedule and has not evaluated alternatives.
T1 has no independent Turbo captures or frozen error ceilings.
