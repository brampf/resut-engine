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
A hello checks file identities against memory or a receipt to respect the handshake deadline. Inventory
and submission can verify new files outside the queue mutex. The capabilities
CLI obtains inventory before reading the refreshed hello. Dispatch rechecks
availability, including on a resident hit. Invalidate changed handles and
release them on the worker, checking idle residents every two seconds.
Work already using isolated verified data can finish.

## Weight lifetime and budget

Use the verified descriptors. For mapped BF16 text in both Klein models
and the FLUX 3 transformer, clone from the open descriptor in the private
store with fclonefileat, open read-only, unlink, then check the source
identity against the receipt again. This retains ADR 0016 clean reclaimable
pages without exposing mappings to shared-file truncation. Never map a
shared inode, even one with read-only permissions. On another volume or
without clone support use the same buffered path as other components.
A short read or changed descriptor identity after reading a tensor rejects
it before MLX receives the data. This requires reliable local file identity
and timestamps. The private root and receipts share the store trust boundary.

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

For FLUX.2 and Z-Image, take the private download lock, then one Hub
`.locks/<repository>/<blob>.lock` at a time. Check the locked inode and
recheck local files under the lock. Resume in private staging. Sync and
publish each verified blob by a no-replace rename. Across volumes copy
into an exclusive temporary file beside the blob and verify again before
publication. A hard crash during that copy can leave a hidden temporary
file. Create relative snapshot links exclusively. A retry can reuse a blob
published before its link. Leave existing entries, locks and refs intact.
Conflicts require the user's cache manager. FLUX 3 has no network path.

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
