# 0025 Model acquisition and installed precisions

[ADR 0031](0031-hugging-face-cache.md) supersedes read-only Hub acquisition and mandatory store publication for verified snapshots.

E4, MOD-001–007 and NFR-005. Extends the store in [ADR 0009](0009-offline-flux-model-store.md) and precision and residency decisions in [ADR 0019](0019-8-bit-qualification.md), [ADR 0020](0020-4-bit-qualification.md) and [ADR 0023](0023-pressure-aware-residency.md).

Each revision has one set of immutable originals. The existing `converted/`
slot stays readable and keeps its manifest and paths for BF16, U8 or U4.
Additional conversions publish to `converted-bf16/`, `converted-q8/` or
`converted-q4/`. Each keeps its existing tensor layout and conversion recipe.
The manifest identifies the legacy slot's precision. Each installed precision
owns a separate daemon handle and memory charge. Dispatch preserves the
conversions needed by queued jobs and can evict idle conversions to fit the
existing combined limit. All queued and resident state is local to the daemon.

Originals-only removal retains the pinned tokenizer in `runtime/` so
conversions can still be checked and loaded. The original manifest continues
to record the full upstream receipt. A new conversion needs the original
bundle again. Committed files are published or detached by directory rename.
The endpoint lock excludes publication, import, conversion and removal while
the daemon is running. The model-store lease also protects a store opened from
another endpoint. Per-bundle staging uses its own lock and remains writable
during daemon operation.

Only explicit CLI acquisition invokes `/usr/bin/curl`. This uses the
platform TLS implementation and avoids a new HTTP dependency. The CLI
passes an argument array with `--disable` first, an empty process
environment, HTTPS-only transfers and redirects, no proxy, and bounded
redirects, connection time and stalls. Transfers can continue while making
progress. Three consecutive attempts without progress stop a file transfer.
Pinned paths, sizes and SHA-256 come from
the existing catalog. Only a verified file can be used for import. Matching
Hugging Face cache files are read through constrained local descriptors and
cloned or copied by the importer. Staged data can resume by byte range or
be reclaimed by removal. SIGINT and SIGTERM cancel at chunk and publication
boundaries and reap any active curl child. A committed conversion survives a
later cancellation.

The public additions use the unpublished CLI and IPC revision 1. See the
[model management contract](../../schemas/README.md#model-management) for
commands and examples.
