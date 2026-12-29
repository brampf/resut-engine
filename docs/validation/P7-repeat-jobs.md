# P7 repeat jobs as fast as the first

Phase 1 is an experiment on `m/p7-repeat-jobs` for RUN-004/005/007.
[T1](T1-qwen-turbo.md#later-jobs-in-the-same-daemon) found a later-job
slowdown in both Qwen profiles. In the follow-up supplied to P7, Turbo
at 640² took 18.6 s after a full SHA-256 verification read and 26.6 s
on immediate repeat. Text rose from 3.55 s to 9.09 s, step 1 from 4.32 s
to 6.09 s, and mean steps 2–8 from 1.209 s to 1.320 s. Idle did not
restore those timings. A sequential shard read partly restored text and
step 1, while later steps remained slower. Refaulting is a candidate for
stage startup. The physical page layout hypothesis for later steps remains
unproven.

## Variants and memory

The first staged pipeline load reads `RESUT_P7_VARIANT` once per process.
The selected mode applies to Turbo, Qwen base and FLUX 3. The other
adapters use their existing loaders. All variants use the original
coefficient bits, dtypes, widening, and inference operations.

| Variant | Weight lifetime and physical memory | What to look for |
| --- | --- | --- |
| `mapped` (default) | Read-only mappings cover the active BF16 text and transformer ranges. Stage exit releases the views. Clean file pages can be reclaimed. The decoder and non-mappable sources use their existing paths. | Reproduce the slowdown for the chosen request and quantify run-to-run variation. |
| `keep` | Keep the loaded BF16 text and transformer arrays for both Qwen models. FLUX 3 keeps only its BF16 transformer backing and widens again each job. Eligible mappings still use reclaimable clean pages. If the source requires the existing buffered fallback, any retained arrays from that path use dirty allocator memory. | Faster text or step 1 supports a cost from recreating views or faulting pages. Stable later steps would also implicate something about lifetime or residency. A slowdown with live mappings weakens the remapping hypothesis, although clean pages may still be reclaimed. |
| `buffered` | Read each active range in file order directly into an MLX allocator buffer, in positional reads up to 8 MiB. Stage exit releases the arrays. Metal builds use shared storage. The weights occupy dirty allocator pages and the source may also occupy reclaimable file cache. There is no second full userspace tensor copy. | A stable later-step mean while stage startup still costs time supports a difference in the memory backing used for inference. A comparable later-step penalty weakens the specific file-backed layout hypothesis. This comparison alone cannot isolate physical page layout from allocator reuse or other memory effects. |
| `keep-buffered` | Use direct reads with the same retention limits as `keep`. Dirty allocator pages remain live across jobs. This has the highest sustained footprint and can increase compression or swap pressure. | Compare with `buffered` for the effect of reuse with the same backing, and with `keep` for the effect of backing with retention. If only this variant is stable, backing and lifetime may both matter. If it also slows down, both proposed changes are insufficient for this workload. |
| `preread` | Read active mappable ranges in offset order through the existing bounded scratch buffer immediately before mapping. Release at each stage as in `mapped`. The additional reads warm clean file pages on the actual serving descriptor, including a private clone. They do not pin pages. | If text and step 1 improve but later steps stay slow, it supports a startup fault/read cost with a separate later-step cause. If later steps improve too, initial page population may matter. Compare total time to include the preread itself. |

The admission planner charges exactly the same bytes in all variants.
Qwen charges 30,379,334,224 bytes of weights, including its FP32 decoder
charge, plus the existing load, widening, activation and cache allowances.
Both retention modes can hold 29,367,052,288 bytes of Qwen BF16 across
jobs. The decoder is staged in every variant. FLUX 3 charges the full
conversion plus its 13 GiB fixed widening allowance and shape, text and
cache allowances. Its retained transformer backing is 9,756,494,848
bytes. Keeping both BF16 components alongside the FP32 transformer
would exceed the existing fixed allowance. Keeping only the BF16
transformer allows its raw and widened tensors to fit during denoising
and permits the text encoder to widen one tensor at a time as before.

The same admission refusal applies on smaller Macs. A fitting estimate
can still see host pressure, particularly when clean pages are replaced
with dirty allocations. Mapped modes let macOS reclaim the clean file
pages. The direct-read mode raises pressure during a stage, and
`keep-buffered` can sustain that pressure while the daemon is idle.
Allocator cache limits and the usual pressure checks still apply.

Full unload, staleness and daemon exit drop the cache with its handle.
Dispatch to a different model drops the kept arrays even when the
planner can retain the verified handle. Running-job cancellation or
execution failure releases the cache before the terminal outcome.
Pressure recovery drops cached references even from queue-protected
handles. During inference it also drops the active pipeline's cached
references and suppresses further retention for that inference. Live
stage references remain valid until the stage finishes or unwinds.
Shared Hub inodes still use checked reads with a post-read identity
fence. The native allocator bridge uses the pinned MLX headers.

Design preference before GPU results is `keep`, conditional on better
same-daemon timings and acceptable footprint. It avoids per-job
reconstruction for the mapped components and leaves the backing clean
and reclaimable. `preread` is a useful diagnostic because it changes page
population without retaining an array. The Phase 2 design depends on
measurements and will remove this switch.

## CPU verification

The sandboxed headless build passed with an empty Hub and offline
dependencies. The workspace suite ran 153 tests and compiled and skipped
35 opt-ins. The tests exercise exact BF16 and FP32 bits in the new MLX
allocation, direct-read identity and truncation checks, and cache
release during a component load.

- `cargo fmt --check` and `git diff --check`
- `cargo clippy --locked --workspace --all-targets -- -D warnings`
- `cargo clippy --locked --workspace --all-targets --no-default-features -- -D warnings`
- `cargo test --locked --workspace`
- `ruby -c tools/p7-repeat` and `ruby -c tools/q4-support.rb`

## GPU measurement

Use the complete pinned snapshots already present in the authorized Hub
cache. Build one Standard release from the candidate commit. The
measurement driver starts a fresh daemon and isolated private store for each
invocation, and uses the same prompt and seed for each job in that daemon.
It records the daemon's run time, CLI wall time, text, step 1, average of
steps after the first, MLX peak, current and lifetime peak physical
footprint from `vmmap`, and the exported PNG hash. Text includes its
weight preparation. Step 1 includes denoiser preparation. Store/Hub
inspection happens before the timed generation, and the first inspection
may warm file pages through verification. Compare first-to-repeat changes
within each daemon as well as the absolute repeat times across variants.
Check post-job `mlx_active_bytes` alongside footprint to see whether the
retention modes still hold their arrays. The measurements do not identify
physical page addresses.

```sh
unset RESUT_CPU_ONLY RESUT_MEMORY_BUDGET_BYTES RESUT_P7_VARIANT
export CARGO_TARGET_DIR=build/p7-metal CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0
export CARGO_BUILD_JOBS=6 CMAKE_BUILD_PARALLEL_LEVEL=6
. ./tools/native/env.sh
cargo build --locked --release --target aarch64-apple-darwin -p resut --bins
cp "$MLX_RS_METAL_PATH/mlx.metallib" "$CARGO_TARGET_DIR/aarch64-apple-darwin/release/"
export RESUT_CANDIDATE_CLI="$PWD/$CARGO_TARGET_DIR/aarch64-apple-darwin/release/resut"
export RESUT_GPU_TESTS=1
: "${RESUT_GPU_LOCK:?set to the shared GPU lock file}"

# Run from the repository root in zsh or bash.
p7_compare() {
  local model="$1" size="$2" jobs="$3" variant log expected=""
  for variant in mapped keep buffered keep-buffered preread; do
    log="build/p7-${model}-${size}-${jobs}-${variant}.log"
    lockf -n -k "$RESUT_GPU_LOCK" env RESUT_P7_EXPECT_SHA256="$expected" \
      ruby tools/p7-repeat "$variant" "$model" "$size" "$jobs" > "$log"
    local status_code=$?
    cat "$log"
    if [ "$status_code" -ne 0 ]; then return "$status_code"; fi
    if [ -z "$expected" ]; then
      expected=$(ruby -rjson -ne 'if $_.start_with?("job-01 "); puts JSON.parse($_.split(" ", 2).last).fetch("png_sha256"); end' "$log") || return
      [ -n "$expected" ] || return 1
    fi
  done
}
```

Run the 256² Turbo smoke first, then inspect its first exported PNG. A
hash mismatch or a job failure stops a comparison. The driver checks
each later PNG against the first and accepts the baseline hash from
`RESUT_P7_EXPECT_SHA256` for cross-daemon equality. Each model here has
one served weight precision. GPU arithmetic still follows the selected
model's existing profile. The 256² cases precede the 640² comparisons.

```sh
p7_compare turbo 256x256 1
p7_compare turbo 640x640 3
p7_compare base 256x256 2
p7_compare flux3 256x256 2
# If the smaller cases pass, check whether the timing pattern generalizes.
p7_compare base 640x640 3
p7_compare flux3 640x640 3
```

The quick standalone Turbo case takes a fresh lock and daemon for one
variant.

```sh
lockf -n -k "$RESUT_GPU_LOCK" ruby tools/p7-repeat keep turbo 640x640 3
```

GPU timing, footprint and byte equality across variants await Claude's
reference run.
