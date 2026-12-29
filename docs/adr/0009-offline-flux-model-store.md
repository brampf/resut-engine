# 0009 Offline FLUX model store

[ADR 0031](0031-hugging-face-cache.md) supersedes mandatory import and BF16 conversion for verified Hub snapshots.

Requirements MOD-001–007, API-003/006, DAT-003 and AT-06.

The first catalog pins the 18-file Diffusers bundle for
`black-forest-labs/FLUX.2-klein-4B@e7b7dc27f91deacad38e78976d1f2b499d76a294`.
The original package includes both text encoder shards, the Diffusers
transformer and VAE, and tokenizer and config assets. The R1 tensor-role
table defines the weight names, shapes, original dtypes and active tensors.
All files are checked against the compiled receipt before an import commits.
The text encoder index must map the pinned tensor names to their expected
shards and agree with the tensor counts and byte totals. The source template
and other pinned assets are stored as data.

The source is an explicitly supplied local directory. Plain bundles contain
regular files. For the pinned Hugging Face snapshot layout, the importer
recognizes exact revision-to-blob and blob-to-Xet link targets from the
receipt. It opens the corresponding pinned basename beneath separate
directory descriptors with no-follow semantics. Import attempts
`fclonefileat` using the open source descriptor and private destination
directory. APFS clones share blocks copy-on-write and have independent
inodes. Cross-volume or unsupported clones fall back to streaming a byte
copy. The importer validates the pinned index and headers, verifies SHA-256
on both paths, and seals and syncs each original with mode 0400 before
publication. Source writes and unlinking leave the committed originals
intact.

## Store and publication

The data root defaults to `~/Library/Application Support/de.brampf.resut.engine`.
`--store-root` supplies an absolute alternate root. The root and managed
subdirectories are owned by the effective user with mode 0700. Store access
uses directory-relative no-follow opens, regular-file checks and exclusive
creation. One kernel lock on the stable `store.lock` file serializes all
store operations. The 30-minute model-operation budget covers lock acquisition
and streaming with checks between chunks and before publication.

A committed revision lives under `models/flux2-klein-4b/<revision>/`.
The root manifest records immutable originals under `original/`. The
`converted/` subdirectory holds derived shards and a complete manifest
with the same original entries. Paths in either manifest are relative
to the committed revision directory. Import and conversion fill distinct,
private staging directories and sync files and directories before a
same-parent, no-replace rename publishes them. Removal first renames the
selected revision out of the committed namespace. The next mutation under
the lock reclaims any interrupted stage or removal tombstone. A lock
vanishes on process exit while its inode remains in place for later callers.

The store reserves one original bundle and one conversion per revision.
A retry verifies committed files or reclaims the old stage before writing
a replacement. `store_bytes` sums committed asset file lengths. Directory
blocks, manifests and uncommitted stages are outside that count. Artifacts
account for about 28 GiB of logical lengths for this revision. Physical
allocation depends on shared APFS blocks. A kernel write can fail
when space runs out. The corresponding stage remains unpublished.
Durability measures include file and directory fsync. AT-06 exercises
process interruption.

## Conversion format 1

`mlx-safetensors` revision 1 is four standard Safetensors files named for
their upstream shards under `converted/`. Headers contain the original
tensor names, shapes and BF16 dtype for the 609 active tensors selected by
the R1 role table. The transformer, VAE and each text encoder shard retain
their own file. Tensor payloads follow the original byte-offset order with
unused regions omitted. Offsets are relative to the beginning of the
payload. Header keys are sorted and the header is padded with spaces so that
the payload starts on a multiple of 64 bytes. Payload words retain their
original little-endian bytes. The manifest declares quantization mode
`none`. Load each file on the MLX CPU stream following the verified
Safetensors load path from G1. The original component configs remain under
`original/`; the runtime can obtain shard membership from the converted
manifest.

The converter is original Rust. It decodes bounded Safetensors headers and
checks the pinned tensor roster, dtype, shape, contiguous size-checked
ranges and full SHA-256. It streams payload bytes through a 1 MiB buffer
with no full-shard allocation. Format 1 accepts the BF16 and I64 checkpoint
dtypes used by this pinned bundle. The unused I64 VAE training counter
stays in the original shard.

## Public contract

ADR 0004 revision 1 remains applicable. Success uses the existing
`ipc-response` `models` and `model` replies and the existing model manifest
schema. Failures use the revision 1 structured error and exit codes.
List contains the pinned catalog entry even when the store is empty.
Inspect shows expected assets, size and license before acquisition. A
committed import alone has state `absent` and positive `store_bytes`.
Only a verified conversion is `available`. Offline list and inspect read
and validate the manifests on each invocation. A private receipt in the
Engine data root binds a complete successful verification to the manifest
and the open files' device, inode, length, nanosecond mtime and ctime, and
mode. An identity change triggers full verification for the entry.
`--rehash` always performs full SHA-256 verification. A missing, busy or
unreadable receipt also falls back to full verification. The daemon
verifies the entire committed entry before a cold load.
Repeated import verifies the explicitly selected source and the committed
store, and repeated conversion verifies and reuses the committed conversion.
Removal is idempotent and reports the resulting absent state.
References and residency are false or absent for this offline milestone.
The CLI checks for a JSON object with unique members before decoding
persisted manifests, shard headers or the index. Strict contract decoding
compares input arrays to the serialized contract shape to reject positional
struct arrays, including inside Serde's buffered tagged enums.
