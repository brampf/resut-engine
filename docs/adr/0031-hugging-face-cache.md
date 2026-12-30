# 0031 Use verified Hugging Face snapshots directly

E5, MOD-001–007, RUN-005/008 and AT-06. The owner decision of 2026-12-20
supersedes the import and BF16 conversion prerequisites in ADRs 0009,
0013, 0025 and 0026. Explicit imports, their conversion formats, packed
recipes, the FLUX 3 local-only policy and ADR 0028 arithmetic remain valid.

## Resolution and verification

An installed Engine conversion wins for its precision. This preserves
the existing primary conversion, including a packed one. Skip Hub work
entirely when the store supplies BF16. Otherwise resolve the compiled
repository and commit under HF_HUB_CACHE, HF_HOME/hub or the default
user Hub cache in that order. Never scan branches or choose a newer pin.
The daemon inherits its starter's environment. Live inventory and
generation use that setting until restart. Explicit store roots, rehash,
model event streams and acquisition use the invoking CLI's environment.

A snapshot needs every pinned file, including inactive shards and notices.
Open through directory handles with the existing exact-link resolver.
Hash the open files, validate indexes and headers, and resolve again before
recording a private receipt. Bind the receipt to the pin, paths, digests,
device, inode, length, mode, mtime and ctime with nanosecond precision.
Rehash on a miss or explicit request. Receipt storage is best effort.
A hello checks identities against memory or a receipt within the handshake
deadline. Inventory and submission can verify outside the queue mutex.
A failure reading one snapshot affects only that model. A working private
precision remains available. Only cancellation or deadline expiry during
cache verification aborts the inventory. Inspection preserves the file
error when the model has no usable alternative. The capabilities
CLI obtains inventory before reading the refreshed hello. Dispatch rechecks
availability, including on a resident hit. Invalidate changed handles and
release them on the worker, checking idle residents every two seconds.
Work already using isolated verified data can finish.

## Weight lifetime and budget

[ADR 0037](0037-staged-direct-weight-reads.md) updates the loading mode
for Qwen and FLUX 3. Snapshot verification and isolation still apply.

Isolate every active shard at load when cloning is supported. Clone from
the verified descriptor into the private store with `fclonefileat`, open
read-only, unlink and recheck the original identity against the receipt.
APFS can update the source ctime after a sibling clone closes. If ctime
alone changed, take one fresh clone and check its catalog SHA-256 with
stable identities for both descriptors. Refuse any further change.
The private descriptor owns an independent snapshot. Later changes to the
shared file, including unlink, chmod or a new hard link, leave even the
late FLUX 3 FP32 decoder read intact.

Choose the read mode independently of isolation. Map BF16 text in both
Klein models and the FLUX 3 transformer to retain ADR 0016 reclaimable
pages. Buffer the other private clones, including the Z-Image cast and
both BF16 and FP32 VAEs. Never map a shared inode.

Across volumes or without clone support, buffer directly from verified
open descriptors. Check the shared identity after parsing the header and
after each tensor read. A ctime-only mismatch triggers one catalog
SHA-256 check on that descriptor and one fresh read under the verified
identity. A short read, failed hash or other identity change rejects
the data before MLX receives it. This requires reliable local identity
and timestamps.
The private root and receipts share the store trust boundary.

Read active ranges in source order. The existing converter rounds Z-Image
FP32 chunks once, nearest with ties to even. Both paths use that same Rust
function. Preserve original BF16 and native FP32 decoder bits. Charge the
full active payload at its runtime storage dtype, independently of logical
disk usage. The largest temporary tensor is 777,912,320 bytes and the read
buffer at most 1 MiB. Both fit the existing fixed workspace during loading.
Mapping prefix and staged widening allowances still apply. GPU image and
memory comparisons are outstanding.

## Explicit acquisition and ownership

This replaces ADR 0025's read-only acquisition and mandatory store
publication for Hub files. Follow the [Hub local cache specification](https://huggingface.co/docs/hub/en/local-cache)
and [cache guide](https://huggingface.co/docs/huggingface_hub/en/guides/manage-cache).
Use the catalog blob identifier (Git object ID or large-file digest)
and verify the file itself against the separate pinned SHA-256. Read
flat snapshots, repository blob links and supported shared Xet links
through the constrained resolver. Only a complete snapshot counts.

For FLUX.2 and Z-Image, serialize staging by repository and acquire one
Hub `.locks/<repository>/<blob>.lock` at a time. Check the locked inode
and recheck local files under the lock. Keep resumable prefixes in the
Engine's private staging directory. A cache client sweeping unlocked
`*.incomplete` files cannot discard them. Sync and publish verified
blobs by no-replace rename. Create relative snapshot links exclusively.
A retry can reuse a blob published before its link.

Across volumes, copy the verified staged file into an exclusive
`<blob>.resutenginev1.incomplete` beside the destination, verify the
copy and sync before renaming. Hold the blob lock throughout. A crash
leaves an ordinary reclaimable partial and the private source. Under the
same lock a retry removes only this reserved name for this blob after
checking ownership, type, permissions and link count. It also checks for
such copies before refusing a retry for low space. Never sweep other
clients' files. Inventory ignores partial siblings entirely.

The [documented refs](https://huggingface.co/docs/hub/en/local-cache#refs--branch-and-tag-references)
represent named upstream revisions. Even a catalog URL containing
`main` selects a fixed commit without resolving the publisher's branch.
The Engine therefore creates no ref and never changes an existing one.
This also applies to snapshots discovered on disk. A pin without a
branch or tag is detached and [eligible for pruning](https://huggingface.co/docs/huggingface_hub/en/guides/manage-cache#clean-your-cache).
Preview with `hf cache prune --dry-run`. After pruning, normal discovery
and explicit reacquisition apply. Conflicts require the user's cache
manager. FLUX 3 has no network path.

Private conversions still require a stopped daemon. Pack U8 or U4 directly
from verified inputs and publish the first conversion with its manifest
and required runtime files. Further conversions share those files.
Removal affects only private entries. A surviving shared snapshot can
immediately supply BF16 after removal. A packed variant remains usable
after shared originals disappear.

## Compatibility

As in ADR 0004 before first publication, refresh the closed revision 1
schemas and strict readers together. The optional precision source is
`engine_store` or `hugging_face_cache`. Model summaries and capabilities
report `cache_bytes` for the selected verified snapshot. Capabilities also
report total `store_bytes`. A cache precision owns zero store bytes.
The existing state reports readiness. Removal targets only private files.
No persisted model manifest, generation request or evidence revision changes.
