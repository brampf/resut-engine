# Verification strategy

How we check that the Engine calculates correctly. Implements NFR-002, MOD-004 and AT-02.
[In plain words](../accuracy.md) · [The accuracy rule and who approved it](../adr/0038-compute-and-accuracy.md#accuracy-rule)

## 1. Two kinds of checks

| Kind | Stages | Rule |
|---|---|---|
| **Exact** | Tokens, masks, starting noise, schedule, sizes | Every bit matches the reference. Any difference is a defect. |
| **Distance** | Text encoder, recorded denoising steps, scheduler, decoder, final image | The distance to the FP32 witness stays within its limit. |

For FLUX 3 and both Qwen models, the exact check regenerates the noise from the seed. FLUX.2 and Z-Image
use their own generator, so their exact check reads recorded noise. CPU tests cover the generator:

- Threefry against its published test values.
- The conversion to a normal distribution against a calculation in double precision, over every possible input.
  The largest error is 3.83 units in the last place for Z-Image (FP32, limit 4). FLUX.2 (BF16) is
  correct to the nearest value, except for near ties.
- Checksums of the finished noise, so that a change cannot go unnoticed.

The Z-Image noise is not bit-identical to that of the Rust version. In a sample of 32,768 values, 427 differed,
by at most 0.0000005. Both were equally close to the exact values.

Check shape, type and finite values first. Report mean absolute error, RMSE, cosine distance, largest error and the
error per channel. One broken channel must not hide inside a good average.

References come from independent Python programs, run as black boxes by [`tools/oracle`](../../tools/oracle).
Inputs and small fixtures are in Git. The recorded tensors are too large, so each Mac needs its own copy,
checked against pinned digests.

## 2. What the tools check today

| Command | Needs | Decides |
|---|---|---|
| `sh swift/build.sh test` | `RESUT_GPU_LOCK` set to a shared lock file | Pass or fail |
| The same with `RESUT_GPU_TESTS=1` | Same lock and an Apple GPU | Pass or fail |
| `resut-dev verify … --stage exact` | Model files and recorded references | Pass or fail |
| `resut-dev verify … --stage reference` | The same, and the GPU | Pass or fail for all five models |
| `sh swift/Tests/accuracy.sh REFERENCES OUTPUT [MODEL...]` | Pinned cache snapshots, recordings, GPU and shared lock | Pass only if every requested case passes |
| `sh swift/Tests/accuracy-test.sh` | Nothing. Tests the script above with made-up results | Pass or fail |
| `resut-dev verify … --stage isolated --stage-reference FOLDER` | The same, and the FP32 recordings of single stages | **FLUX.2 klein only:** pass or fail |

Set `RESUT_LOOPBACK_TESTS=1` for the local download test. For GPU tests with real models,
set `RESUT_SNAPSHOT` to the pinned model folder. Run once per Qwen model to test prompt processing.
For the FLUX 3 service test, also set `RESUT_REFERENCE` to the folder containing `flux3-image-klein`.

**Full replay.** At each stage the Engine's RMSE against the FP32 witness must be no larger than
the BF16 recording's RMSE against that witness. FLUX.2 klein must also meet its frozen limits.
The last JSON line reports the final image, the weakest stage and all failed stages. An incomplete
replay has no verdict.

**Change since release.** `accuracy.sh` shows the smallest `log2(baseline_rmse / engine_rmse)` across stages
and exits nonzero for a loss over 0.5 bits (`WORSE`), a stage missing from the
[baseline](../../tests/fixtures/reference/accuracy-baseline.json) (`NOT RUN`) or a failed check (`FAIL`, which takes priority).
Rounding errors can add up by chance, and differences are expected on another chip or macOS version.
For `WORSE`, explain the change and check single stages before the owner decides whether to
[replace the baseline](../../swift/Tests/accuracy-baseline.sh).

**Single stages.** `isolated` runs the text encoder, three denoising steps, three scheduler steps and the decoder
alone, each on the recorded inputs of the reference. An error in one stage therefore cannot hide behind another.
Each stage must be at least as close to the exact result as Rust 0.5.1 was, in all three measures. There are two
independent recordings of the exact result, and both must agree.
[Limits and checksums](../../tests/fixtures/reference/flux2-klein-4b-stages.json)

[Commands and cases](../accuracy.md#check-it-yourself)

## 3. Frozen limits

Limits are fixed before a candidate is tested. [Where this did not hold, and why](../accuracy.md#two-kinds-of-checks)

- Only the owner may change a limit, never an agent. Each change needs a new revision of the tolerance file.
- Results close to a limit are published with their numbers.
- Only `tolerances.toml` is read by the current tools, for FLUX.2 klein. The other files record the limits of the Rust version.

## 4. What blocks a release

1. A stage above its limit, or an exact check that is no longer exact.
2. A wrong or damaged image, judged by eye.
3. A job that used more memory than its plan announced.

## 5. After a change

| Change | Run |
|---|---|
| Documentation | Link check and a look at the page |
| Commands, service, files, formats | CPU tests in all four variants, installer test |
| Kernels, graphs, order of operations, precision | The above, GPU tests, `sh swift/Tests/accuracy.sh REFERENCES OUTPUT [MODEL...]` for every affected model, images by eye, memory peaks |
| macOS, Xcode or Metal toolchain | The two smallest cases of all five models. All cases before the next release |

For changes to FLUX.2 klein, also run `--stage isolated`. [Commands and cases](../accuracy.md#check-it-yourself)

Record the commit, macOS and Xcode versions, and say which checks were **not** run. Never report a result
from hardware it did not run on.

## 6. Order of long runs

Reference runs and large images can take hours, and the GPU does one job at a time. Once, a
reference that ignored the prompt was noticed only after four GPU hours, although the smallest case showed
it within a minute. Therefore:

1. **Smoke check first.** Run the smallest cases in BF16 and FP32, compare each stage and look at the images.
   Stop if the prompt's subject is missing or a distance is far beyond rounding.
2. **Small before large.** When recording references, run the largest size after all others pass.
   When replaying them, `accuracy.sh` runs every requested case even after a failure.
3. **Lock each case, not the whole run.** Hold `$RESUT_GPU_LOCK` for one case at a time, so short jobs can run in between.
4. **Draw an Engine image early** and compare it with the reference by eye.
5. **Repeat only what helps.** Small and medium cases are enough to show that results repeat.

## 7. Limits of this method

It covers a few prompts per model, on one Mac. Bytes can differ between macOS versions. It shows that the
Engine follows the model, not that the model draws well.
