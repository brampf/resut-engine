# 0031 Use the Hugging Face cache directly

Requirements MOD-001–007, RUN-005/008, NFR-005, AT-06. Decided by the owner on 2026-12-20.

Models in the shared cache work at once, without an import or a second copy.

## Finding and checking a model

- Each model is pinned to one commit, with a list of files, sizes and SHA-256 digests in
  `swift/Sources/ResutEngine/Assets`. The Engine never looks for a newer version.
- It searches `HF_HUB_CACHE`, `HF_HOME/hub`, then the default folder. The daemon uses the environment
  it was started with.
- All listed files must be present, including licenses and notices. Every file is hashed once. A
  private receipt remembers the file's identity (device, inode, size, mode and times). Any
  change leads to a new check. `--rehash` forces one.
- Links are followed only in the forms the cache uses, folder by folder without following others.
- A private full-precision copy from an earlier version is preferred over the cache.

## Reading safely while others use the cache

- The Engine clones a file privately (`fclonefileat`), removes the clone's name, and compares it
  with the receipt. Later changes to the shared file cannot reach a running job.
- Only such a clone is mapped into GPU memory, never the shared file. On disks without cloning, the
  Engine reads into its own memory and checks the file's identity afterwards.
- FLUX 3 and Qwen bind one component at a time and release it before the next one.
- Z-Image publishes its transformer in FP32. The Engine rounds it to BF16 while loading, to nearest with ties to even.

## Downloads

- Only `resut model download` goes online, and only for FLUX.2 klein and Z-Image, over HTTPS.
  It resumes, and three attempts in a row without progress end it.
- The cache's own lock is held while publishing. Files are checked first and never
  overwritten. The Engine creates no branch references, so cache cleaners may treat its
  snapshot as unused.
- FLUX 3 and Qwen have terms the user must accept. The Engine shows them, never accepts them, handles
  no credentials and does not download these models.

## Private copies

`model import` and `model convert` can still make private copies, for example from a loose folder. The daemon must be
stopped for that. They are written to a staging folder, synced and renamed in one step, so an
interrupted run leaves nothing half done. `model remove` deletes only these copies, never the shared cache.

[Commands and formats](../../schemas/README.md#model-management)
