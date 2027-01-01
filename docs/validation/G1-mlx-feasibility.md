# G1 — Rust and MLX feasibility on the reference Mac

> Record of the Rust Engine, 0.1 to 0.5.1. Its commands and measurements do not apply to 0.7.0. [Overview](README.md)

Historical commands using drafts or paired comparisons refer to the
[`swift-migration-evidence` tree](https://github.com/brampf/resut-engine/tree/swift-migration-evidence).

## Recommendation

**Go for Rust and MLX on the tested reference configuration.** Recommend
mlx-rs 0.34.0 with the narrow C calls used for stream synchronization and
device limits. Evaluate Safetensors loading on a CPU stream before submitting
GPU consumers. The CPU and Metal tiers passed, including oversized-buffer
rejection and continued use of the same stream. This spike informs
ARC-001, ARC-006, MOD-003, RUN-006, NFR-007,
OD-02 and OD-07.

## Environment

| Item | Observed version or identity |
| --- | --- |
| Host | Mac mini, Apple M5 Pro, 64 GB, arm64 |
| macOS | 27.2.1 (26B131) |
| Xcode and SDK | Xcode 27.2 (27B52), SDK 27.2, Apple Clang 21.0.0 (clang-2100.4.1.1) |
| Metal compiler | Apple Metal 32023.922 (metalfe-32023.922.4), Xcode component 27.2.47.0 |
| Rust and Cargo | rustc 1.99.1 (58cf8f9c3), host `aarch64-apple-darwin`, Cargo 1.99.1 (5f94df478) |
| CMake | 4.2.3, Kitware universal archive checked against its release SHA-256 list and unpacked under ignored `build/` |
| Rust and C binding | `mlx-rs 0.34.0`, `mlx-sys 0.7.0`, mlx-c 0.7.0 (`a341b4925024b88b2c593468f16e12f5e17315da`) |
| MLX core | 0.32.2 (`1f8e74e3f12f31365464a6867c6579f0e9b29d85`) |

The pinned native versions come from the binding release notes and upstream tag
metadata. The fetched MLX checkout reported the same core revision. The draft's
Cargo.lock pins the Rust packages. Public interfaces
consulted on 2026-12-05 include [mlx-rs API][mlx-rs],
[mlx-rs 0.34.0 release notes][mlx-rs-changelog],
[mlx-sys 0.7.0 build instructions][mlx-sys-build], and the
[Safetensors format][safetensors].

## Reproduction

Use the repository root with native Rust, Xcode and CMake on PATH. Cargo may
fetch the locked crates and CMake's native dependencies on the first build.
The source is in [the standalone draft](https://github.com/brampf/resut-engine/blob/swift-migration-evidence/drafts/g1-mlx/Cargo.toml).

```sh
export CARGO_TARGET_DIR="$PWD/build/g1-target"
export MLX_RS_METAL_PATH="$PWD/build/g1-metallib-cpu"
cargo test --locked --manifest-path drafts/g1-mlx/Cargo.toml -- --nocapture
cargo fmt --manifest-path drafts/g1-mlx/Cargo.toml --check
cargo clippy --locked --manifest-path drafts/g1-mlx/Cargo.toml --all-targets -- -D warnings
```

With a working compiler reported by `xcrun -sdk macosx metal --version`, run
from a session that can open the reference Mac's GPU:

```sh
mkdir -p build/g1-tmp
export TMPDIR="$PWD/build/g1-tmp"
export CARGO_TARGET_DIR="$PWD/build/g1-target-metal"
export MLX_RS_METAL_PATH="$PWD/build/g1-metallib"
ulimit -c 0
RESUT_GPU_TESTS=1 cargo test --locked --manifest-path drafts/g1-mlx/Cargo.toml \
  --features metal --test feasibility reference_gpu -- --exact --ignored --nocapture
RESUT_GPU_TESTS=1 cargo test --locked --manifest-path drafts/g1-mlx/Cargo.toml \
  --features metal --test feasibility reference_gpu_oversize -- --exact --ignored --nocapture
```

The `metal-jit` feature selects the alternate kernel build. Give it a separate
`MLX_RS_METAL_PATH` from the default Metal feature. JIT changes when most shaders
compile and can change rounding, so it needs its own GPU evidence if selected.

The installed tool resolved with `xcrun -f metal`, while the SDK-qualified
invocation selected a fallback launcher that reported a missing component.
The successful Metal build prepended a local `xcrun` wrapper from
`build/g1-tools/bin` to PATH. It forwarded just the `-sdk macosx metal` calls to
the compiler located by `/usr/bin/xcrun -f metal`, passing `-isysroot` with
`/usr/bin/xcrun -sdk macosx --show-sdk-path` and `-fmodules-cache-path` under
`build/g1-tools/metal-module-cache`. Other calls passed through unchanged.
No Xcode settings were changed. The managed run linked successfully but could
not acquire a device. MLX reported `[metal::load_device] No Metal device available`
and an independent `MTLCreateSystemDefaultDevice()` probe returned nil. Outside
the managed sandbox, the Apple API returned `Apple M5 Pro` and both GPU tests ran.

## Observations

The CPU run reported one test passed. Formatting and Clippy also passed.
`file` identified
the test executable as Mach-O 64-bit arm64. `otool -L` showed native system
dependencies including Accelerate and libc++, with no Python linkage. The draft
uses no Python code or model weights.

| Check | Observed on the reference Mac, CPU tier |
| --- | --- |
| BF16 tensors and matmul | Shape `[2, 2]`, dtype BF16, output `[13, 4, 31, 7]` against exact integer arithmetic. |
| Scaled dot-product attention | A nonuniform two-key softmax at scale 0.125 returned `4.9375` in all 64 channels against the scalar FP32 witness `(2 + 6e)/(1 + e)`. |
| RMSNorm and LayerNorm | Outputs `[0.44726563, 1.34375]` and `[-1, 1]` against independent scalar formulas. |
| RoPE | Offset 1, two frequencies, output `[0.5390625, 0.83984375, 1.0, 0.010009766]` against sine and cosine at 1 and 0.01 radians. |
| Fixed-key normal noise | Normal sampling in FP32 followed by a BF16 cast. Seed 42 repeated all 32 words bit for bit and seed 43 differed. First words for seed 42 were `c001 3c0d c005 3f72 bd99 3e60 3fdf 3fb9`. Saving and reopening Safetensors preserved shape and every BF16 word. |
| Synthetic Safetensors load | Independently authored 4-word BF16 file loaded directly as an MLX array. A matmul using that array returned `[-4, 7.5]`. The loading path needs no Rust-side staging buffer or dtype conversion. The test readback intentionally copies the four words for comparison. |
| Safetensors backing storage | The aligned 1 MiB BF16 fixture added zero active MLX bytes at open and 1,048,576 on evaluation. Darwin identified the source file behind the positive-control mapping and returned no file backing for the live MLX payload pointer. This demonstrates materialization into separate storage on the CPU path. Summing the loaded array returned 3 and raised the observed active and peak delta to 1,048,578 bytes, including the BF16 scalar result. |
| Evaluation and synchronization | Warmed operands, drained the test's stream, queued one 512×512 BF16 matmul, then synchronized the same stream before stopping the completion clock. One CPU sample was 48.042 µs to submission return and 247 µs to completion, before readback. Every result element was 512. |
| Active, peak, cache and release | After a 4 MiB FP32 allocation with intermediates, active bytes rose from 0 to 4,194,312 and peak reached 4,194,336. After dropping the arrays and synchronizing, active was 0 and cache was 4,194,336. Clearing cache and resetting peak brought both to 0. These are MLX counters. |

The Metal build produced an arm64 Mach-O linked to Metal.framework, along with
an `mlx.metallib`. Both opt-in tests passed in the unsandboxed session.

| Check | Observed on the reference Mac, Metal tier |
| --- | --- |
| BF16 computations and deterministic noise | BF16 matmul, attention, RMSNorm, LayerNorm and RoPE passed the scalar witnesses. The 32 seed-42 words repeated, differed from seed 43 and survived the Safetensors round trip. The logged BF16 values and seed-42 words matched the CPU samples. |
| Safetensors load and first GPU consumer | Direct evaluation on the GPU stream returned `[Load::eval_gpu] Not implemented`. CPU-stream evaluation of the aligned fixture used one 1,048,576-byte MLX buffer, backed separately from the source file. The GPU sum returned 3. Active bytes increased by 4 and peak by 260 over the loaded baseline. This rules out a second payload-sized allocation visible to the MLX allocator for this consumer. |
| Stream completion | The 512×512 BF16 matmul took 513.458 µs to submission return and 688.542 µs to stream completion before readback. All 262,144 elements were 512. The values are one sample of the synchronization method. |
| Allocator lifecycle | Active and peak reached 4,194,312 and 4,194,336 bytes. After drop and synchronization active returned to 0 and cache retained 4,194,336 bytes. Clear and reset returned cache and peak to 0. |
| Oversized allocation and recovery | The child read a single-buffer limit of 41,747,087,360 bytes and requested 41,747,103,744 bytes, an excess of 16,384. MLX returned the synchronous `[metal::malloc]` size-limit error with both exact byte counts. A BF16 matmul passed on the same stream afterward and the child exited 0. The probe did not exercise general memory pressure or asynchronous allocation failure. [Apple Metal buffer limit][metal-limit], [MLX allocator error report][mlx-limit]. |

The spike's numeric bounds compare synthetic examples to scalar witnesses.
G3 owns model tolerances and cross-run reference evidence.

## Binding boundaries and remaining limits

| Gap or boundary | Smallest follow-up |
| --- | --- |
| Safetensors file copies | Use the measured CPU-load/GPU-consume path. The probe observes storage identity and MLX allocator bytes. It cannot count native transient copies or measure Metal transfer traffic. If profiling real shards justifies file-backed ingestion, assess the C managed-buffer API for compatible payloads. Validate ranges and alignment, retain the mapping through the last MLX reference and pending work, and release ownership exactly once without unwinding across C. |
| Stream completion | mlx-rs exposes array eval and async eval. The inspected public API has no safe whole-stream synchronizer. The draft uses one checked `mlx_sys::mlx_synchronize` call with a live borrowed stream handle on its owning thread, and validates the status. Keep submission, synchronization and drop on the owning thread unless a supported alternative is independently checked. |
| Allocator failures | Device limits come from the C metadata API. Preflight individual buffer sizes using checked arithmetic. The probe validates synchronous single-buffer rejection and recovery. Asynchronous failures and behavior under memory pressure need separate evidence. Keep native status handling fallible and avoid changing a process-global error handler until its lifetime and concurrency contract has been checked. |

The storage probe's C calls query a known live array pointer and a read-only
mapping owned by the test. The oversize probe uses GPU device index 0 and frees
the native metadata and device handles before evaluating the request.

Raw build and test logs are in the local ignored `build/` directory.
Compatibility across other Apple Silicon chips, SDKs and MLX revisions remains open.

[mlx-rs]: https://oxiglade.github.io/mlx-rs/mlx_rs/
[mlx-rs-changelog]: https://docs.rs/crate/mlx-rs/0.34.0/source/CHANGELOG.md
[mlx-sys-build]: https://docs.rs/crate/mlx-sys/0.7.0/source/README.md
[safetensors]: https://huggingface.co/docs/safetensors/index
[metal-limit]: https://developer.apple.com/documentation/metal/mtldevice/maxbufferlength
[mlx-limit]: https://github.com/ml-explore/mlx/issues/3082

## Milestone record

Moved verbatim from `PLAN.md` on 2026-12-07 (last full version at commit
`9330b49`); only heading levels and relative links were adjusted. Requirement
IDs, decisions, candidates and review wording are unchanged.

### G1 — MLX Rust backend on the reference Mac

- **Status:** done (Claude review 2026-12-05: approve, no blocking findings; merged to `main`) · **Role:** Codex implementation session
- **Outcome:** a go/no-go on Rust + MLX (mlx-rs or minimal FFI to MLX's C API) for the
  Engine runtime.
- **Do:** in `drafts/g1-mlx/` (never a production dependency) demonstrate on this Mac:
  native arm64 build; BF16 tensors and matmul; scaled-dot-product attention; RMS/LayerNorm;
  RoPE-style ops; deterministic random normal noise with a fixed key, serialized and
  reloaded; Safetensors loading of a small synthetic file into MLX arrays without copies
  where possible; explicit evaluation/synchronization and timing at sync boundaries
  (RUN-006); MLX memory counters (active / peak / cache) and resetting peak; releasing
  memory; error behavior on an oversize allocation request. Note every binding gap and
  FFI safety concern.
- **Deliver:** `docs/validation/G1-mlx-feasibility.md` with versions (macOS, Xcode, Rust,
  MLX, binding), commands, observed outputs and a recommendation; tests for the spike
  code that run with `cargo test` in the draft.
- **Acceptance:** every bullet above is either demonstrated with evidence or recorded as a
  gap with the smallest proposed remedy. No Python anywhere in the Engine path.
- **Candidate:** `2b97a5817a826f6ad86ffdcf7cd2a45b8c1440b8` on
  `spike/g1` in the primary checkout.
- **Evidence:** [G1 findings](G1-mlx-feasibility.md). The native
  arm64 CPU tier, formatting, and Clippy with and without Metal passed. Both
  opt-in Metal tests passed on the unsandboxed M5 Pro. CPU-stream Safetensors
  loading needs one destination buffer. The measured GPU consumer used no
  additional payload-sized MLX allocation. Single-buffer oversize rejection
  returned a synchronous error and the same stream ran a subsequent matmul.
- **Limits:** synthetic tensors, one host and one Metal build mode.
  Allocator counters do not measure transfer traffic or prove general
  memory-pressure recovery.
- **Review:** candidate `2b97a58` (+ status commit `61f3562`). Reviewer re-ran the CPU tier
  and both Metal tests on the M5 Pro: all passed; oversize child exited 0 with the
  synchronous `[metal::malloc]` error. Follow-ups carried forward (not blocking a spike):
  1. `xcrun -sdk macosx metal` still reports a missing toolchain after the component
     download; the Metal build relied on an uncommitted wrapper in `build/g1-tools`.
     Production builds need a committed, documented solution (G9 reproducibility).
  2. `reference_gpu_oversize` also passes if the child aborts with SIGABRT, so it does not
     guard the observed synchronous-error behavior. Make it strict when RUN-004/005
     depend on it.
  3. MLX cannot evaluate Safetensors loads on the GPU stream; weights load through a CPU
     stream into separate (non file-backed) memory. Memory planning (RUN-004) must count
     full resident weights, not mapped file pages.
  4. Reconcile `docs/provenance/license-inventory.md` with the selected tuple (mlx-rs 0.34.0,
     mlx-sys 0.7.0, mlx-c `a341b49`, MLX 0.32.2) — G0 follow-up.
  5. CHANGELOG should hold user-visible changes only; fold the spike entry out at the first
     real release entry.
- **Stop:** do not start the model pipeline or Cargo workspace for production.
