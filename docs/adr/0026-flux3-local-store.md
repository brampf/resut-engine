# 0026 FLUX 3 local acquisition and mixed-precision conversion

[ADR 0031](0031-hugging-face-cache.md) supersedes mandatory import and BF16 conversion for verified Hub snapshots.

N3, MOD-001–007 and GOV-003/006. Extends [0009](0009-offline-flux-model-store.md)
and [0025](0025-model-management.md) for the [N1 pin](../specs/flux3-image-klein.md).
The [license inventory](../provenance/license-inventory.md#n1--flux-3-image-klein)
identifies a gated release with separate terms for the language assets.

The bundle is local-only. A user supplies the complete audited file set in
a directory or makes the authorized, pinned snapshot available for offline
import. Snapshot links use the existing descriptor-based checks. An unrelated
loose cache blob cannot replace a missing snapshot member. Online staging
fails before creating a store or invoking a transfer. The Engine neither
handles credentials nor accepts terms. The existing license field carries
the terms pointer. A plan with missing local inputs reports zero transfer
bytes and `supported: false`, lists the expected files and budgets a copy of
the missing files. An offline install error identifies the missing file.

Use `mlx-safetensors` revision 3 with quantization mode `none`. This identifies
the mixed-dtype recipe independently of the BF16-only and FP32-to-BF16 recipes.
Keep active language and transformer tensors in BF16 and the active decoder
and normalization statistics in FP32, all in original payload order within
their shards. Omit empty output shards. The canonical headers and 64-byte
alignment are unchanged. Existing pins retain their conversion revisions.

Originals-only removal preserves the tokenizer, runtime configs, licenses,
notice and attribution files under `runtime/` at their source-relative paths.
The full receipt still binds each retained file. Verification and cached
file identity checks cover the same set. Other pins retain their existing
tokenizer-only policy. No weights or third-party assets are distributed
with the Engine source.
