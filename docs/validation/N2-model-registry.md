# N2 · Built-in model registry

**Reviewed and accepted, 2026-12-19.** [Review](#independent-review). Base `d7fe61d`, branch `m/n2-model-registry`.
Git denied the index lock. The uncommitted implementation patch has SHA-256
`97cfab47067ec8ec3398a7fdc9189f50d6670b36c4c9137306756d442500b6bd`.
It combines `git diff --binary d7fe61d -- crates` with the new daemon runtime
test file as a Git new-file diff.

## Scope and compatibility

MOD-001–005, RUN-001–005/007 and API-004. The ordered list in
`crates/model-store/src/catalog.rs` binds each bundle to a typed service. It drives
offline order, daemon handles, dispatch and slot counts. Non-final pipeline
IDs are the only valid cursors. Both paths use the same page calculation.
Store verification, retention, mapping and affine selection use the selected
bundle. Unsupported precisions fail before acquisition, mutation or queuing.

CPU checks cover the middle and final pages, missing installations, exact
admission boundaries, queued protection, cancellation before and during
load, eviction, retry and simulated pressure. Conversion tests preserve FP32
payload bytes and verify a retained tokenizer under `text_encoder/`. The
next import owns the actual receipt, role table, shard selection, license
handling and digest qualification. Pipeline math, runtime FP32 decoding and
measured admission costs remain future work.

The CLI tests retain the original cursor order and walk to exhaustion.
Geometry, residency, packed profiles, affine totals, casting and QHD costs
are checked by identity because positions and catalog length cannot identify
a workload. R3 comparisons keep the existing channel axes and explicit model
names. The packed refusal probe now respects the P4 area ceiling so it can
reach admission. The expected refusal and budget are unchanged.

## Verification

With the README native environment and locked dependencies, formatting,
workspace Clippy with warnings denied (default, no defaults and default
all targets), all 22 schema exports and all four release variants passed.
The builds shared `build/target` and were checked separately with
`--version --json` and offline listing. Empty-store listing and inspection
of each pin matched the base CLI byte for byte. Rehashing the existing G6a
store without reconversion gave identical listing SHA-256
`b8d9b6d62911ef23875666b2aa8bdb6b51cf3db30ceab5f452d02262371bfcf3`.

`cargo test --locked --workspace --no-fail-fast` reached five MLX failures.
The remaining workspace run passed 80 tests including all live socket tests,
with 21 ignored and five filtered. Daemon Minimal and Research tests passed
16 and 18 respectively. No model or GPU run was performed.

Claude should rerun these targets on the reference Mac. The mapped BF16
test failed at MLX handle creation. The other four reported no Metal device.

```sh
cargo test --locked -p resut-flux --lib mapped::tests::bf16_view_preserves_bits_and_lives_past_the_shard_handle
cargo test --locked -p resut-flux --test exact
cargo test --locked -p resut-flux --test model metrics_use_each_channels_reference_norm_and_linear_quantile
cargo test --locked -p resut-z-image --test exact schedule_and_small_noise_fixtures_are_bit_exact
```

The FLUX exact tests are `packed_positions_and_schedules_match_all_three_cases`
and `serialized_small_case_noise_preserves_the_original_bf16_bits`.
Review the real BF16 mapping, packed selection, output parity and switching
under the existing GPU regression procedure. No tolerance, fixture, schema,
conversion format, cache allowance or budget changed.

## Independent review

Claude reviewed the code and tests at `a818632` and found no blocking defect. On the M5 Pro,
64 GB, macOS 27.3, under the shared GPU lock:

| Check | Result |
| --- | --- |
| `cargo test --locked --workspace` | 85 passed, 21 ignored, including the five MLX tests the sandbox blocked |
| Frozen BF16 suites of both models | Passed |
| Public two-model daemon acceptance | Passed |
| Public 8-bit and 4-bit daemon acceptance | Passed |
| Six 1024 × 1024 BF16 images, three per model | Byte-identical to build `a89106a` |

The changed tensor-axis conditions in the packed model tests were constant before the change, so
they select the same axes. The packed paired acceptance suites and the 2048 tests did not run.
