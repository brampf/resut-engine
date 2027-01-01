# Verification strategy

How we check that the Engine calculates correctly. Implements NFR-002, MOD-004 and AT-02.
[In plain words](../accuracy.md) · [The accuracy rule and who approved it](../adr/0038-compute-and-accuracy.md#accuracy-rule)

## 1. Two kinds of checks

| Kind | Stages | Rule |
|---|---|---|
| **Exact** | Tokens, masks, starting noise, schedule, sizes | Every bit matches the reference. Any difference is a defect. |
| **Distance** | Text encoder, recorded denoising steps, scheduler, decoder, final image | The distance to the FP32 witness stays within its limit. |

For FLUX.2 and Z-Image, the exact check reads recorded starting noise. It does not test how the
Engine generates noise from a seed. For FLUX 3 and both Qwen models, it regenerates the noise.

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
| `resut-dev verify … --stage reference` | The same, and the GPU | **FLUX.2 klein:** pass or fail. **Other models:** prints distances only |

Set `RESUT_LOOPBACK_TESTS=1` for the local download test. For GPU tests with real models,
set `RESUT_SNAPSHOT` to the pinned model folder. Run once per Qwen model to test prompt processing.
For the FLUX 3 service test, also set `RESUT_REFERENCE` to the folder containing `flux3-image-klein`.

**Known gap.** The rule for the other four models compared Swift with Rust, and Rust is no longer
here. Until they have limits of their own, compare the printed distances with those of the last release on the same
Mac. If one is larger, report it. The reviewer and the owner decide. New limits need the owner's approval.

[Commands and cases](../accuracy.md#check-it-yourself)

## 3. Frozen limits

Limits are fixed before a candidate is tested. Three times the owner approved a change after a measurement had missed its
limit: on 6 and 14 December 2026 for the Rust version ([cases and reasons](tolerances.toml)), and during the Swift rewrite for
the Qwen decoders ([rule 4](../adr/0038-compute-and-accuracy.md#accuracy-rule)).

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
| Kernels, graphs, order of operations, precision | The above, GPU tests, `verify` for all cases of every affected model, images by eye, memory peaks |
| macOS, Xcode or Metal toolchain | The two smallest cases of all five models. All cases before the next release |

Record the commit, macOS and Xcode versions, and say which checks were **not** run. Never report a result
from hardware it did not run on.

## 6. Order of long runs

Reference runs and large images can take hours, and the GPU does one job at a time. Once, a
reference that ignored the prompt was noticed only after four GPU hours, although the smallest case showed
it within a minute. Therefore:

1. **Smoke check first.** Run the smallest cases in BF16 and FP32, compare each stage and look at the images.
   Stop if the prompt's subject is missing or a distance is far beyond rounding.
2. **Small before large.** The largest size runs last, after all others passed.
3. **Lock each case, not the whole run.** Hold `$RESUT_GPU_LOCK` for one case at a time, so short jobs can run in between.
4. **Draw an Engine image early** and compare it with the reference by eye.
5. **Repeat only what helps.** Small and medium cases are enough to show that results repeat.

## 7. Limits of this method

It covers a few prompts per model, on one Mac. Bytes can differ between macOS versions. It shows that the
Engine follows the model, not that the model draws well.
