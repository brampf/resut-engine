# Verification strategy (proposal, to be frozen at G3)

Status: **proposed**. This turns NFR-002, MOD-004, §14.1 and AT-02 into a concrete
method. G3 freezes the numbers; changing a frozen bar afterwards needs a user decision.
Concepts were inspired by the public Siliconed engine documentation (REF-02,
`docs/ENGINE.md`, read 2026-12-05). Only ideas are adopted, no implementation or text.

## 1. Two kinds of stage checks

| Kind | Stages | Rule |
|---|---|---|
| **Exact** | tokenizer token IDs and attention masks; serialized initial noise / RNG output; timestep and sigma schedule; resolution/latent-shape derivation | Bit-for-bit equal to the pinned reference fixture. Any difference is a defect, never a tolerance question. |
| **Toleranced** | text-encoder hidden states; denoiser output at specified steps; scheduler update; VAE decode; final image | Compared with the metrics in §2 against the bar in §3. |

## 2. Metrics: per channel, each relative to its own norm

For every toleranced tensor, compute the error per channel (or per head / feature
group where that is the natural unit) relative to that channel's reference norm, and
report the maximum and a high quantile across channels in addition to global
RMSE/cosine. One broken channel must not hide inside a healthy global average. Always
check shape, dtype and finiteness (no NaN/Inf) first.

## 3. The bar: relative to the precision baseline

Where a higher-precision witness can be produced (FP32, or FP64 on CPU for small
slices), measure the distance of the **official BF16 reference** to that witness. Our
BF16 pipeline passes a stage for a given model and case if its distance to the
corresponding witness is at most the BF16-to-witness distance for that same model,
case and stage plus a declared margin (proposal: **+25 %**). Where no witness is feasible,
use reference self-variation (repeat runs, alternative valid kernels) as the baseline
and document it. This gives tolerances derived from evidence, set before any
candidate is evaluated (NFR-002, OD-08).

Quantized modes (G8) are judged per stage against the BF16 pipeline with their own
predeclared bars; their final image is checked for validity and quality review, not
for numerical closeness, because low-bit trajectories legitimately diverge.

### Qwen-Image-2.1-Turbo

The user set the Turbo-only rule on 2026-12-30 after reviewing the
measurements. The FP32 Engine trajectory starts from the witness text
and noise and stays within 0.05 times the recorded BF16-to-FP32
distance at every stage and metric. Zero baseline requires zero
distance. The BF16 isolated stages on recorded inputs stay within
1.25 times that baseline, subject to the four case-, step- and
metric-specific caps in the pinned tolerance fixture. The isolated
gate exercises the Engine text encoder. Complete BF16 free trajectories
are measured and visually reviewed. Their numerical distances are
report-only. Repeat determinism remains required.
[Decision and exception](T2-qwen-turbo-qualification.md#acceptance-decision)

## 4. Release blockers

Any of these blocks a release (and a milestone acceptance):

1. A toleranced stage clearly above its frozen bar.
2. An exact stage that is no longer exact.
3. A wrong image (invalid, non-finite, or failing the visual review on fixture prompts).
4. A run that exceeded the memory plan it announced at admission (RUN-004/005).

## 5. Borderline results are published, the bar does not move

Stages that pass within a small margin of the bar are listed with their numbers in
`docs/validation/RESULTS.md` (per model, per build, per macOS version). Thresholds are
never loosened to turn a fail into a pass; a change needs a user decision and a new
tolerance-file revision.

## 6. Test tiers

| Tier | Needs | Runs |
|---|---|---|
| Pure | no weights, no GPU assumptions (synthetic tensors, fixtures, contract tests, state machines) | every change, any Mac, CI |
| GPU | MLX on Apple Silicon, small synthetic weights | opt-in `RESUT_GPU_TESTS=1`, physical Mac |
| Model | real pinned weights + reference fixtures | opt-in, reference Mac; results recorded with build identity |

Reports always state which tiers ran (REL-005).

## 7. Memory-plan check on every run

Each generation records its admission estimate (peak, headroom) and the observed
peak; verification reports whether the run stayed within its announced plan. A
watchdog that refuses or stops a job exceeding its budget is part of core resource
safety and stays in the Minimal build.

## 8. Reference oracle and fingerprints

Reference fixtures are produced by isolated Python tooling in `tools/oracle/` running
the pinned independent reference as a black box. Fixtures store inputs, token IDs,
noise, schedules and compact **fingerprints** (shape, dtype, per-channel norms and
sampled values) of intermediate tensors; full tensors stay in `artifacts/`.
Possible later scope (needs approval, not a requirement): a `resut check <model> <stage>`
command that re-runs the comparison on a user's Mac against shipped fingerprints.

## 9. Domain-purity check

A pure-tier test asserts that shared runtime crates contain no model-family or
image-specific vocabulary outside the model and pipeline crates, protecting ARC-003
and ARC-005 (reuse for training/video later).

## 10. Stated limits

Same seed and request give the same image to the eye on the same machine, but bytes
may differ across macOS/MLX versions because kernel rounding can change. Results are
always recorded with OS, MLX and build identity; cross-version bitwise equality is not
claimed.

## 11. Order of long reference and model runs

Reference passes and model-tier runs can take hours, and the GPU runs one job at a
time. A defect found at the end of a long pass wastes the whole pass (Q1, 2026-12-21:
a BF16 reference that ignored the prompt went unnoticed through two passes, about four
GPU hours, although the smallest case showed it within a minute). Therefore:

1. **Smoke gate first.** Before any multi-hour pass, run the smallest fixture cases in
   both the primary precision and the witness precision, compare every stage with the
   metrics in §2, and look at the images. Stage distances far beyond rounding (for
   example a text-encoder cosine distance above about 0.05 where 0.001–0.005 is
   expected) or a missing prompt subject stop the run before the long passes start.
2. **Smallest cases first, native size last.** Order cases by cost; the native-size
   case, usually most of a pass, runs only after all smaller cases have passed their
   checks. Review each finished case while later ones run instead of waiting for the
   whole pass.
3. **Lock per case, not per pass.** Take `$RESUT_GPU_LOCK` around each case or worker,
   so short jobs (an Engine smoke image, a regression comparison) can run between
   cases instead of waiting hours behind a pass.
4. **Engine image early.** As soon as a candidate builds, generate one fixture image
   with the Engine and compare it visually with the reference. Disagreement on which
   one follows the prompt is investigated before more passes run.
5. **Repeat passes are proportionate.** A determinism repeat covers the small and
   medium cases; repeating the native case needs a stated reason in the validation
   record.

## 12. Replay after numerical platform changes

A change to the pinned MLX version or its patches, or a macOS or Metal
toolchain update on the reference Mac, can change kernel rounding or
behavior. After any such change, run the two smallest cases of every
catalog model against its existing references and inspect the images.
Before the next Engine release, run every case of every catalog model.
For Turbo, verify the pinned CPU evidence, then run both the FP32 and
isolated BF16 gates for each selected case. Review the report-only BF16
trajectory and images and check the repeat verdict where applicable.
[Turbo replay procedure](T2-qwen-turbo-qualification.md#model-tier-on-the-reference-mac)

Record the macOS, MLX and toolchain versions with the results. Apply
[§4](#4-release-blockers) and [§5](#5-borderline-results-are-published-the-bar-does-not-move)
to exceedances. A platform change leaves the limits in force. Capture the
original again only when the model pin or the independent reference
stack changes.
