# 0013 Pinned Z-Image-Turbo bundle and BF16 conversion

[ADR 0031](0031-hugging-face-cache.md) supersedes mandatory import and BF16 conversion for verified Hub snapshots.

G6a implements MOD-002/004/006/007 and AT-06 for
`Tongyi-MAI/Z-Image-Turbo@f332072aa78be7aecdf3ee76d5c247082da564a6`.
The [asset receipt](../../swift/Sources/ResutEngine/Assets/z-image-assets.json) pins
19 files from the local cache, including both sharded-component indexes.
The original manifest pairs the receipt with the approved tensor-role table
and the recorded Apache-2.0 license. Both indexes must agree with the
component's pinned tensor membership and payload totals.

The pinned bundle catalog belongs in `resut-model-store`, where ADR 0009
and the domain-purity test already place model registration. Catalog
records select each model's receipt, conversion policy and directory.
The store applies the same path handling, lock, checksums and atomic
publication to both bundles. G7a uses the descriptor-based APFS clone
and byte-copy fallback from ADR 0009 for the 19 original files. Both
paths seal the independently owned files with mode 0400. Offline
verification receipts and `--rehash` apply equally to both catalogs. No model mapping is needed in the shared CLI,
IPC contracts or daemon transport. The offline catalog exposes both
bundles and uses the previous bundle's stable pipeline identifier as
the continuation cursor. The existing daemon lease still serves the
FLUX generation profile.

## Conversion representation

The Z-Image entry lives under `models/z-image-turbo/<revision>/` and uses
the original and converted manifest layout from ADR 0009. It publishes
`mlx-safetensors` conversion revision 2. Converted shards retain their
upstream names, tensor names and shapes, and use the same canonical header
ordering and 64-byte payload alignment as revision 1. Only active tensors
are written. An all-unused source shard stays in the originals. The
conversion declares quantization mode `none`.

Following the [G3a precision decision](../validation/G3-reference.md#decision-z-image-reference-precision),
each active FP32 transformer parameter is rounded once to BF16,
round-to-nearest with ties to even. BF16 text encoder and VAE tensors
retain their original bytes. Conversion streams at most 1 MiB of
payload per chunk and verifies the original SHA-256 before publication.
The original manifest lists each tensor's source dtype and the conversion
manifest lists its stored dtype. The converted Safetensors header also
records each performed cast in its `__metadata__` string map, keyed by
tensor name with value `F32->BF16`. Canonical header verification checks
those records. The existing G4 manifest schema describes both views.

The FLUX entry retains its original path, conversion revision 1 and
byte-for-byte header and payload representation. A store can hold both
entries under the same lock.
