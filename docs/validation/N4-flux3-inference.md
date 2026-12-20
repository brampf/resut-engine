# N4 · FLUX 3 Image Klein inference

**Long-prompt candidate `20369d8` · 2026-12-20 · 260/260 frozen comparisons passed.**
The served arithmetic is FP32. The conversion, [frozen limits](tolerances-flux3.toml)
and reference captures remain unchanged.
[ADR 0028](../adr/0028-flux3-fp32.md) records the product policy.
The [isolated limits](#proposed-teacher-forced-limits-for-fp32) are proposals.
Only the decision owner can freeze them. The investigation and failed
BF16 candidate are retained below for audit.

## Long prompts

Follow-up to [Claude's review](#independent-review-of-the-fp32-profile)
at `6a46198`, 2026-12-20. [ADR 0029](../adr/0029-flux3-prompt-length.md)
supersedes the original length limit and text charge below. The seven
qualified sizes now accept **8,192 rendered tokens**. This is the
pipeline's cap. The underlying language model has a larger context.
No prompt expansion, truncation or other rewriting takes place.

### Method

Each row is one public CLI request to a fresh local daemon, 1024²,
seed 42, 16 steps, FP32 with TF32 disabled, full conversion charged,
default 48 GiB budget. The first scene depicts a fishing port. The
next two depict a bakery, once without and once with a final sentence.
The three longer descriptions expand a single illustrated island race
with distinct scenes around the waterfront, gardens, railway and bay.
The last prompt contains 7,280 whitespace-separated words and 38,101
ASCII characters. It occupies 38,484 bytes in the request file. The
previous 16,384-scalar bound would have rejected even the 3,925-token
scene. Every prompt file matched the string in its request exactly.

The local measurement build raised the two bounds and logged current
and peak MLX bytes at existing evaluation boundaries. It kept the
previous 1 MiB per padded slot for admission. No forced evaluations,
peak resets between stages or inference changes were added. The probe
column gives actual admitted plans. The final column for memory gives
the recalculated product plans at 512 KiB per padded slot. Physical is
the daemon lifetime peak footprint, checked by the guard and process
accounting. Run is the Engine's cold elapsed time including load. Step
is the mean over the 16 denoiser steps, including preparation.

Forecasts were logged before each launch. They start from
the accepted 240-slot result, then use measured increments with a
reserve for run variation and growing attention cost. The two bakery
inputs have identical padded extent. Forecasts are planning estimates,
not admission limits. Memory is GiB and time is seconds.

| Rendered | Padded | Predicted MLX | Predicted physical | Predicted run |
| ---: | ---: | ---: | ---: | ---: |
| 499 | 560 | 19.45 | 20.00 | 156 |
| 974 | 1,040 | 19.55 | 20.05 | 186 |
| 1,003 | 1,040 | 19.55 | 20.01 | 180 |
| 1,996 | 2,000 | 20.05 | 20.45 | 227 |
| 3,925 | 4,000 | 20.60 | 21.00 | 344 |
| 8,192 | 8,192 | 21.65 | 22.30 | 570 |

| Rendered | Padded | MLX | Physical | Probe plan | Final plan | P4 margin | Text | Step | Run |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 499 | 560 | 19.413 | 19.898 | 33.934 | 33.660 | 59.8% | 2.61 | 9.42 | 161.9 |
| 974 | 1,040 | 19.546 | 20.004 | 34.402 | 33.895 | 60.4% | 3.23 | 10.49 | 179.6 |
| 1,003 | 1,040 | 19.722 | 20.001 | 34.402 | 33.895 | 60.4% | 3.25 | 10.69 | 183.0 |
| 1,996 | 2,000 | 19.810 | 20.305 | 35.340 | 34.363 | 60.2% | 5.31 | 13.33 | 227.4 |
| 3,925 | 4,000 | 20.269 | 20.786 | 37.293 | 35.340 | 62.0% | 9.12 | 18.34 | 311.1 |
| 8,192 | 8,192 | 21.376 | 21.992 | 41.387 | 37.387 | 62.7% | 21.32 | 32.16 | 544.5 |

### Where memory grows

Peak MLX through the indicated point on the first pass, in GiB.
Whole-job peaks can rise later, even at identical shapes.

| Slots | Stacked text | Caption projected | Early text | Early image | Third joint block |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 560 | 13.671 | 18.269 | 18.406 | 19.176 | 19.411 |
| 1,040, control | 13.834 | 18.288 | 18.604 | 19.188 | 19.544 |
| 1,040, final sentence | 13.967 | 18.306 | 18.592 | 19.188 | 19.544 |
| 2,000 | 14.162 | 18.397 | 18.725 | 19.210 | 19.808 |
| 4,000 | 14.849 | 18.527 | 19.184 | 19.257 | 20.267 |
| 8,192 | 16.283 | 18.896 | 20.241 | 20.241 | 21.374 |

The eight FP32 taps and their concatenation each take 80 KiB per slot,
640 MiB each at the limit. The Boolean causal mask takes 64 MiB per
copy at that length. They contribute to text-stage growth. The text
weights drop before the denoiser loads. The stack drops once projected
to 3,072 features, leaving a 96 MiB caption at maximum length.

The high-water mark occurs during joint processing. Each additional
slot extends the activations in every joint block, with the outputs
reused or released between blocks. At 12,288 joint slots one FP32
3,072-wide stream takes 144 MiB. The 18,432-wide feed-forward projection
alone takes 864 MiB and its gated result takes 432 MiB. These are tensor
sizes, not a sum of simultaneous allocations. The pinned MLX full
attention dispatch accepts matching 128-wide heads and the Boolean
mask. Its long-sequence inference fallback for 192 or 256 does not
apply. A materialized FP32 joint score array would take 13.5 GiB
across 24 heads, inconsistent with the measured growth.

From 560 to 8,192 slots MLX grew by 270 KiB per extra slot and
physical footprint by 288 KiB per slot, averaged between endpoints.
The 512 KiB charge leaves room for variation. This reduces the
reservation at the limit by 4 GiB. It does not reduce actual use.
The full plan leaves 10.61 GiB under 48 GiB. The [P4 calculation](#admission-and-measured-footprint)
uses the larger peak less 9,756,494,848 bytes, with no deduction for
cache, mappings or baseline. The new allowance exceeds the measured
rise by at least 59.8% in the sweep. Repricing the earlier small-shape
rows leaves at least 13.9%, above the required 10%. The same text
stage runs at smaller sizes and the joint stream has fewer image slots.
The 8,192-token measurement is at 1024² only. No kernel or tensor
lifetime change was needed.

### Last-sentence checks

At 974 rendered tokens the center of the bakery counter is clear.
Adding only the final sentence brings the count to 1,003. A vivid
pink flamingo with a curved neck and dark-tipped beak appears centrally
between the bakers. Its legs are hidden. The request to show it
standing on the marble is not clearly met. Both images have the same
seed, dimensions and 1,040 padded slots. Other details also change.
The standalone switching fixture preserves the bakery description
with a trailing line break and still renders to 1,003 tokens.

At 8,192 tokens the last sentence alone asks for a gigantic bright
scarlet hot air balloon with a golden wicker basket dominating the
upper center. A red balloon and a small tan basket are clearly visible
in the sky slightly left of center. The balloon does not dominate
the composition. The harbor, lighthouse, market, sailboats and
breakfast table are visible. I cannot identify the requested train or
viaduct. This single result is consistent with use of the last sentence.
It has no paired omission control at 8,192. Neither scene establishes
reliable compliance with every detail.

### Verification of the long-prompt candidate

The clean Standard build of `20369d8` uses the final 512 KiB charge
and omits the probe logging. Use the same [locked build and test
selections](#verification-and-reproduction-at-the-original-candidate)
as before. To reproduce the scenes, supply the saved request files
to `resut generate --request` and export the artifact through the CLI.
Use fresh private roots for each sweep row. The count order is 499,
974, 1,003, 1,996, 3,925, 8,192. The local evidence contains all six
unchanged prompts, requests, results, PNGs, footprint records,
forecasts and the lock ledger. The two bakery prompts differ only by a
space and the last sentence.

The pinned tokenizer replay covered 79–81, 239–241, 8,159–8,161 and
8,191–8,193 rendered tokens, including masks, padding positions,
literal padding IDs and the four N1 fixture inputs. The CLI rejected
a 49,110-character request prompt rendering to 8,193 with
`rendered prompt has 8193 tokens, maximum is 8192` at `/prompt`. No
job was queued. Both installed and missing-model discovery exposed
the 8,192 limit. The exact-budget test admitted the full length at
the plan boundary, refused it one byte below and admitted the shorter
8,160-slot shape at that reduced budget. The original profiles still
accept 16,384 Unicode scalars and reject 16,385 in settings validation.

The public 256² sequence used the 1,003-token bakery fixture, FLUX.2,
Z-Image, then the same bakery request. Both bakery PNGs were identical.
The four peak / plan pairs in GiB were 18.60 / 30.14, 13.57 / 30.94,
19.31 / 29.50 and 18.86 / 30.14. The daemon retained FLUX 3 on the
first switch, evicted both on the next and unloaded Z-Image on return.
Active 1024² cancellation passed. The entire sequence used 138.16 s
under the default budget.

Public CLI requests for C6 and R3 at 1024², seed 42, were identical
to the accepted gallery requests. Both exported PNGs compared equal
byte for byte. The respective SHA-256 prefixes are `0f59328de3e87355`
and `0eb66e494ac891f5`. The two generations took 144.69 and 132.55 s
on the CLI. The earlier FP32 and BF16 galleries were left intact.

Formatting and the four Clippy variants passed with warnings denied.
The headless workspace and all 27 Metal-linked test executables passed
100 tests with 26 ignored, counting the precision startup child once.
The schema exporters reproduced all 22 files. Eight unpublished
revision 1 schemas changed as described in
[ADR 0004](../adr/0004-compatibility.md#n4-long-prompts-before-first-publication).
The original profiles' arithmetic, MLX startup, tensor lifetimes and
kernel selection are unchanged.

All 260 frozen trajectory comparisons passed again. The 260 trajectory
and 240 isolated metric lines matched the accepted FP32 run exactly,
as did all four exported replay PNGs. Worst ratios remain 0.00065595
for pear, 0.00078172 for boat, 0.00044355 for pitcher and 0.00113667
for repairs. The new acceptance-process footprint reached 20.842 GiB.
Charging its full lifetime peak to each case leaves a minimum P4 margin
of 13.04% at 256². The frozen limits and teacher-forced proposals stand.

The separate follow-up ledger totals **2,514.617 s** under the GPU lock
out of 2,700 s, leaving 185.383 s unused. It includes all six scene
runs, switching, identity, Metal workspace tests and frozen replay.
The single idle swap baseline was 1,380,909,056 bytes. Peak swap did
not exceed baseline, pressure stayed at level 1, and the highest thermal
state was fair. Every observed MLX peak stayed inside its plan. All
private daemons stopped and the retained lock was free at the final
check.

## Served FP32 profile

The decision owner selected full precision over speed. The only served
FLUX 3 profile is `reference` with BF16 storage for the language model
and transformer. The service widens one coefficient at a time, evaluates
that copy, then releases the mapped source view. It checks cancellation
and deadlines between tensors. The widened transformer is reused across
the 16 steps. Recasting it for every block of every prediction would
repeat the same conversions. Only the handle and tokenizer persist
between jobs. The decoder uses native FP32 weights.

See [ADR 0028](../adr/0028-flux3-fp32.md). MLX runs eligible FP32
products at full precision. The daemon, model tests and tools inherit
the policy from the shared crate's macOS startup initializer. There
is no per-job switch. In the release acceptance test an FP32 matrix of
fractions multiplied by a 512² identity must remain exact. The test
and public drivers start with a conflicting parent setting of `1`.

### Differences from the N1 primary

The [sanitized specification](../specs/flux3-image-klein.md) describes
the primary BF16 capture. The served implementation follows the N1
**FP32 witness** in the following places.

- Draw the same host FP32 noise using the low 32 seed bits, round to
  the primary BF16 realization and pack in the same order. Widen
  exactly once before denoising. Both captures agree with this draw.
- Retain the rendering, right padding, attention mask, position IDs and
  eight taps. Use FP32 throughout the language and prediction paths,
  including rotary tables, gains, activations, attention and modulation.
  The arithmetic starts from the original stored BF16 coefficients.
- Keep the 17 FP32 sigmas and 16 FP32 scheduler times. Divide each time
  by 1,000 in FP32 to obtain the source or next target. Use zero for
  the last target. Multiply by 1,000 in FP32 inside the embedding.
  Keep both the velocity term and updated state in FP32.
- Invert batch normalization in FP32. Keep unpacking, VAE, clipping and
  normalized RGB in FP32. Only the export rounds pixels to even.
- Both manifest checks and all eight tensor-file checks remain in the
  suite. The free trajectory starts from Engine-generated noise. The
  teacher map resolves inputs and expected outputs in the FP32 file.
  It never injects captured features into the free trajectory.

At `9985691` the serving envelope capped the rendered turn at 240 tokens.
The [long-prompt qualification](#long-prompts) lifts that cap to 8,192.
No service truncation is permitted. The service counts before padding
and checks before queueing. N1 repairs and N0 C6 exercise the 240-slot
shape at 1024². The other N0 requests use 160 slots.

### Product path comparison

Both diagnostic runs used the same staged FP32 binary with the original
Metal library, Winograd enabled, the earlier 37 GiB MLX limit and the
same preflight and peak checks. Only the process-start TF32 setting
varied. A step here averages the 32 predictions and updates at 1024²,
including first-step transformer preparation and excluding reference
comparisons. The public timings below use the served build.

| TF32 | Over / 260 | Worst ratio | RGB RMSE | Isolated VAE RMSE | s/step |
| --- | ---: | ---: | ---: | ---: | ---: |
| On | 0 | 0.32988795 | 0.0007254319–0.0025620498 | 0.0006224978–0.00097007719 | 3.691 |
| Off | 0 | 0.0011366741 | 1.9775456e-06–7.883976e-06 | 5.4105162e-07–2.4716517e-06 | 8.207 |

Largest ratio per case, with unrounded comparisons. All distances and
limits below are to the same frozen FP32 witness.

| TF32 | Case / stage / metric | Distance | Limit | Ratio | RGB RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| On | pear / denoiser_15 / max_absolute | 0.29844189 | 0.96537322 | 0.30914664 | 0.0016774713 |
| On | boat / text_encoder / max_channel_relative_l2 | 0.02442423 | 0.19422366 | 0.12575311 | 0.00075470619 |
| On | pitcher / text_encoder / max_absolute | 12.086914 | 104.04663 | 0.11616824 | 0.0007254319 |
| On | repairs / final_image / max_absolute | 0.31845832 | 0.96535299 | 0.32988795 | 0.0025620498 |
| Off | pear / denoiser_15 / max_absolute | 0.00063323975 | 0.96537322 | 0.0006559533 | 3.5486795e-06 |
| Off | boat / denoiser_08 / max_absolute | 0.00013804436 | 0.17658956 | 0.00078172432 | 3.9619054e-06 |
| Off | pitcher / final_image / max_absolute | 0.00030955672 | 0.69791187 | 0.00044354701 | 1.9775456e-06 |
| Off | repairs / final_image / max_absolute | 0.0010972917 | 0.96535299 | 0.0011366741 | 7.883976e-06 |

**Decision.** Keep TF32 off. The maximum final RGB RMSE fell from
0.00256205 to 0.000007884. The largest ratio to any ceiling fell by a
factor of 290. The speed advantage of reduced-precision products does
not override the fidelity decision.

**Winograd.** Keep MLX's normal selection. With TF32 off and Winograd
available, isolated decoder RMSE was at most 2.472 × 10⁻⁶. The earlier
full FP32 diagnostic without NAX or Winograd gave 2.375 × 10⁻⁶.
Worst final RGB RMSE was 7.884 × 10⁻⁶ versus 7.873 × 10⁻⁶.
The earlier controlled decoder runs also separated Winograd from the
product path. The small residual at full precision does not justify
maintaining a custom convolution dispatcher.

### Frozen acceptance of the served build

The release integration test for `9985691` ran with full-precision
products. It exercised the generated initial sample and the same
pipeline as the adapter. Each cell below is the largest of the five
distance-to-limit ratios. All 260 comparisons passed. All 20 isolated
updates and all four inverse-BN unpacks were exact. All 260 trajectory distances
and 240 isolated distances matched the TF32-off control exactly.

| Stage | pear | boat | pitcher | repairs |
| --- | ---: | ---: | ---: | ---: |
| text_encoder | 9.2183317e-05 | 0.00022624999 | 0.00022751302 | 0.00042075082 |
| denoiser_00 | 0.00020648291 | 0.00013563611 | 0.00030816823 | 0.00019502957 |
| scheduler_00 | 3.9699357e-05 | 5.0332755e-05 | 2.6187727e-05 | 3.6278943e-05 |
| denoiser_04 | 0.0001489133 | 0.0003133392 | 0.00011192242 | 0.00066805262 |
| scheduler_04 | 5.6396562e-05 | 0.00010727538 | 7.5455588e-05 | 0.00023004675 |
| denoiser_08 | 0.00017309223 | 0.00078172432 | 4.36032e-05 | 0.00054614905 |
| scheduler_08 | 0.00011397131 | 0.00031271969 | 5.5771394e-05 | 0.00037526597 |
| denoiser_12 | 0.00049315529 | 0.00028930737 | 5.5092466e-05 | 0.00029384637 |
| scheduler_12 | 0.00045659439 | 0.00051329326 | 4.7556684e-05 | 0.00029872545 |
| denoiser_15 | 0.0006559533 | 0.00072701031 | 7.5506596e-05 | 0.00065463483 |
| scheduler_15 | 0.00060999991 | 0.00057669038 | 6.5746351e-05 | 0.00052551501 |
| vae_decode | 0.0004992407 | 0.00060028575 | 0.00044353633 | 0.0011366596 |
| final_image | 0.00049924068 | 0.00060052317 | 0.00044354701 | 0.0011366741 |

### Proposed teacher-forced limits for FP32

These limits are **proposed only**. Use 1.25 times the largest
distance across the four FP32-input replays per stage and metric.
Keep exact zeros. The record rounds to eight significant digits.
The logs retain all 240 distances. These proposals replace the earlier
BF16 proposals for the served profile. No frozen limit changed.

| Stage | Max abs | RMSE | 1 − cosine | Max relative L₂ | P99 relative L₂ |
| --- | ---: | ---: | ---: | ---: | ---: |
| text_encoder | 0.0061035156 | 1.5469559e-05 | 1.2850832e-13 | 5.9265547e-05 | 2.584251e-05 |
| denoiser_00 | 0.00010933727 | 7.9052148e-06 | 8.6818053e-12 | 7.9247948e-06 | 7.6678797e-06 |
| scheduler_00 | 0 | 0 | 0 | 0 | 0 |
| denoiser_04 | 9.9688768e-05 | 5.3831455e-06 | 8.1792906e-12 | 6.2972687e-06 | 6.1569905e-06 |
| scheduler_04 | 0 | 0 | 0 | 0 | 0 |
| denoiser_08 | 4.4107437e-05 | 3.1889201e-06 | 3.0357661e-12 | 3.5942693e-06 | 3.5891404e-06 |
| scheduler_08 | 0 | 0 | 0 | 0 | 0 |
| denoiser_12 | 5.5059791e-05 | 4.3132068e-06 | 5.5216942e-12 | 5.4680438e-06 | 5.1132986e-06 |
| scheduler_12 | 0 | 0 | 0 | 0 | 0 |
| denoiser_15 | 0.00038355589 | 9.4345302e-06 | 2.7670782e-11 | 1.1323472e-05 | 1.0694757e-05 |
| scheduler_15 | 0 | 0 | 0 | 0 | 0 |
| vae_decode | 4.2542815e-05 | 3.0895647e-06 | 6.3868355e-12 | 5.867645e-06 | 5.8523772e-06 |

### Admission and measured footprint

Historical plans at `9985691`. The [long-prompt follow-up](#long-prompts)
replaces the text charge and qualifies 8,192 tokens in FP32.

Use the complete 17,192,561,420-byte conversion as the residency charge
and 384 MiB for cache. Charge `13 GiB + 4,096 × width × height +
1,048,576 × T` for widening and workspace, where T is the padded length.
The fixed term plus residency covers even three times the transformer
file bytes during buffered widening. The area and length terms cover
the simultaneous image and language activations. On dispatch, recheck
the current residency, including the outgoing model on a switch.

For the [P4 margin](P4-qhd.md#how-the-allowance-was-chosen), subtract
only 9,756,494,848 bytes from MLX and physical high-water marks.
This is half the live, non-file-backed FP32 transformer payload, equal
to its original BF16 payload. Thus the entire extra copy due to widening
counts against the allowance. No mapped weight bytes, text weights,
cache or process baseline are subtracted. Take the larger rise, divide
the allowance by it and subtract one. The acceptance minimum is 10%.
The plan includes full conversion, allowance and cache.

The 8,192-token BF16 measurement does not qualify FP32. An extrapolation
of the served formula to that length at 1024² would use 41.39 GiB before
any additional quadratic attention workspace. For scale, one dense
FP32 attention score tensor across 24 heads and 12,288 joint slots
would take 13.5 GiB. Reserving even one such extra buffer would exceed
the default budget. This is a conservative fallback scenario. Fused
attention need not allocate it. A full stress run would also compete
with required regression and gallery runs under the remaining lock
allowance. No long-context memory or timing claim is made for FP32.

The first two rows use the acceptance process, including retained
captures and the full physical high-water mark across all four cases.
Their per-case MLX peaks were reset separately. The four intermediate
sizes use fresh foreground daemons with 232 repetitions of a space and
`a` plus eight rendering tokens. The gallery rows use the highest
MLX peak per T and charge each row the entire gallery daemon lifetime
footprint. The time shown is the run with that MLX peak. All sizes
are GiB except the dimensions, slot count T, percentages and seconds.

### Shape measurements

At `9985691` the longest approved 1024² rendering had a 33.62 GiB solo plan.
This leaves 14.38 GiB of admission headroom. The public 1024² runs
peaked at 19.325 GiB MLX and 19.819 GiB physical. A handle hit still
widens the coefficients again. No additional GPU tuning was attempted
after the full-precision comparison.

| Shape | T | MLX | Physical | Larger rise | Allowance | Plan | Margin | Run, s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256×256 | 80 | 18.326 | 20.747 | 11.660 | 13.328 | 29.715 | 14.3% | — |
| 320×256 | 80 | 18.405 | 20.747 | 11.660 | 13.391 | 29.777 | 14.8% | — |
| 512×512 | 240 | 18.511 | 19.092 | 10.005 | 14.234 | 30.621 | 42.3% | 44.419 |
| 768×768 | 240 | 18.850 | 19.343 | 10.257 | 15.484 | 31.871 | 51.0% | 81.173 |
| 768×1024 | 240 | 19.054 | 19.549 | 10.463 | 16.234 | 32.621 | 55.2% | 104.761 |
| 1024×768 | 240 | 19.054 | 19.534 | 10.447 | 16.234 | 32.621 | 55.4% | 105.129 |
| 1024×1024 | 240 | 19.325 | 19.819 | 10.733 | 17.234 | 33.621 | 60.6% | 145.599 |
| 1024×1024 | 160 | 19.303 | 19.819 | 10.733 | 17.156 | 33.543 | 59.9% | 135.602 |

### Compatibility with the existing models

One 256² R2 image per model and installed precision, seed 42. A fresh
foreground daemon and the public CLI generated and exported each PNG.
The pre-change Standard build was `a1f8716`. The comparison build
contained the new code before commit. Both launched with the parent
setting TF32 to 1. Request bytes, effective settings and full PNGs
matched in all six pairs. Times include cold model load. Single cold
observations are not a throughput estimate.

| Model | Storage | Shared SHA-256 prefix | Before, s | After, s |
| --- | ---: | ---: | ---: | ---: |
| FLUX.2 | bf16 | f2950405a0135c82 | 13.185 | 13.175 |
| Z-Image | bf16 | 5365cca2c668a108 | 22.510 | 22.430 |
| FLUX.2 | u8 | 66ef00483c471414 | 11.819 | 11.982 |
| Z-Image | u8 | 01c129ac03695406 | 20.510 | 20.431 |
| FLUX.2 | u4 | a76d5be003baae13 | 11.557 | 11.175 |
| Z-Image | u4 | cc1eb3cb79e5fbb0 | 19.050 | 19.012 |

### Verification

Repeat the [build and test selections](#verification-and-reproduction-at-the-original-candidate)
on `9985691`. Build outside the GPU lock, then run the test binaries
under the same guard. For a conflicting-environment check add
`MLX_ENABLE_TF32=1` to the launch environment. It is not a user setup
step. The current N1 test writes `build/n4-fp32-<case>.png`. The two
diagnostic variants used the ignored widened copy described in the
[precision investigation](#precision-investigation-after-independent-review),
the stock Metal library and no NAX or convolution overrides.

Formatting, four Clippy configurations with warnings denied, headless
workspace tests and the pinned tokenizer replay passed. Both schema
exports matched all 22 files. Minimal, Standard, Observable and Research
release variants reported a clean `9985691`. All four daemon executables
contained the startup initializer. Compilation was outside the lock and
some builds overlapped GPU measurements.

Both the headless workspace and the 27 Metal test executables passed
98 tests with 26 ignored. The startup test also re-ran itself in a
child with the conflicting environment, counted once here. All 255
FLUX.2 and 315 Z-Image frozen metric lines matched the previous run.
The missing-installation test returned local import help without a
load. A first switching test failed at daemon startup with a nonprivate
test store root. Recreating the private copy-on-write store with a
private root and lock file at creation resolved it. No installed model
or system permission changed.

Public switching at the default 48 GiB budget produced the following
MLX peaks in bytes. Both FLUX 3 exports were identical. The test
checked five FP32 arithmetic rows, two BF16 and one FP32 learned
storage rows and the corresponding telemetry. It refused a rendered
241-token prompt and guidance with an empty queue, and cancelled a
running 1024² FLUX 3 request.

| Model | MLX peak | Plan | Retained | Unloaded |
| --- | ---: | ---: | ---: | ---: |
| FLUX 3 | 19,632,860,480 | 31,906,179,852 | 0 | 0 |
| FLUX.2 | 14,571,639,330 | 33,222,538,450 | 17,192,561,420 | 0 |
| Z-Image | 20,735,034,018 | 31,673,791,698 | 0 | 31,271,138,514 |
| FLUX 3 | 20,252,043,398 | 31,906,179,852 | 0 | 20,252,118,470 |

The last peak includes the outgoing Z-Image allocation at job start.
The daemon continued to use its original combined residency policy.

### Public gallery at 1024²

Each request used the original N0 JSON prompt, seed 42, the same
reference profile, a fresh gallery daemon for the first job and the
same daemon for subsequent jobs. The driver verified request equality
with the BF16 run, checked each peak against admission, exported the
artifact through the CLI and saved a separate copy in `images-fp32/`.
The original exports stayed untouched. Times below are daemon seconds.
The first step includes transformer widening. The load column is store
verification and handle creation.

| N0 | Load | Text | 16 steps | Mean step | VAE | Run | PNG SHA-256 prefix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C6 | 5.755 | 2.005 | 135.210 | 8.451 | 2.518 | 145.599 | 0f59328de3e87355 |
| R3 | 0.000 | 2.578 | 130.465 | 8.154 | 2.463 | 135.602 | 0eb66e494ac891f5 |
| C4 | 0.000 | 2.519 | 132.570 | 8.286 | 2.476 | 137.663 | 2b87161a88db355b |
| R4 | 0.000 | 2.557 | 129.306 | 8.082 | 2.628 | 134.585 | cb57e4d68bb60386 |

The cold CLI time was 145.70 s. The three warm requests took
134.60–137.68 s, with median 135.63 s. These are measurements on
the reference Mac with 160 or 240 padded slots. The speed target
from the BF16 review no longer applies.

The gallery completed C6, R3, C4 and R4 in order. The driver had
111 s left from this round’s 43 usable minutes when it checked R2.
The fastest warm image had taken 134.60 s. It stopped before R2 to
preserve the mandatory reserve. R2, C2, C3, R1, C1 and C5 were not run.

### Visual observations for review

- **C6** Both adults are head to toe. The green apron, brass bell held
  with both hands, red coat and folded blue umbrella are present. Two
  stools flank the opening, a black cat lies just in front of the left
  stool and a partly occluded white bicycle is inside. A clock hangs
  above. Gold REPAIRS appears against the brickwork inside the opening.
  The open door is at the left and does not carry the word.
- **R3** Two cyclists in yellow and dark gray are fully framed with
  both bicycles. The wet road reflects the riders and all four wheels.
  The front wheels face each other across a small gap. The scene reads
  as a head-on meeting. I cannot verify both feet on both sets of pedals.
- **C4** The centered white sign reads NORTH & SON over OPEN 08:30 in
  the green window frame. There are small print-like markings on the
  books, contrary to the request for plain covers without other text.
- **R4** The spoon narrows and shifts at the waterline. The leftward
  shadow contains bright curved bands. Scratches and drops are visible.
  The view looks down into the glass despite the eye-level request.

These observations are for Claude's review. Passing the numerical
suite does not establish that the generated scene obeys every detail.

### Final GPU accounting

The FP32 serving round used 19 acquisitions totaling 2,465.982 s, including
the private-store retry. Charging 0.1 s per acquisition and rounding
up gives **41 min 08 s** in this round and **114 min 36 s of 120 min**
over all 69 acquisitions. The remaining **5 min 24 s** includes the
mandatory three-minute reserve. Pressure remained at level 1, thermal
state nominal and swap below the original idle baseline. All reported
MLX peaks remained within admission. The private daemons stopped and
the retained GPU lock was free at handoff.

---

## Historical BF16 implementation and evidence

See the [contract](../specs/flux3-image-klein.md), [N1 procedure](N1-flux3-reference.md),
[N3 conversion](N3-flux3-store.md) and [staging decision](../adr/0027-flux3-inference.md).
The third typed adapter runs the Qwen3-VL language path through block
31. It preserves all eight taps, padding queries and explicit positions.
Five early blocks per stream precede 28 joint blocks. The two time
embeddings condition 16 updates. Attention calls MLX fused SDPA.
The loaded conversion supplies native FP32 decoder weights. Inverse BN
rounds the mean, standard deviation, product and sum in BF16 before
widening. PNG quantization uses ties to even. No prompt expansion,
guidance, packed path, edit mode or size above 1024² is enabled.

Shared changes move the existing sealed mapping boundary into
`resut-model-mapped`, expose component selection and pinned tokenizer
verification in the store, and generalize position inputs, stage
checkpoints, Euler updates, profile validation and output rounding in
`resut-model-mlx`. Previously shipped adapters retain their defaults.
The daemon charges actual padded length on submission, rechecks
residency on dispatch, and checks cancellation and the execution deadline
between evaluated blocks or groups, updates and output stages. A running
Metal command can finish before cancellation takes effect.

Reference Mac, M5 Pro, 64 GB, macOS 27.3, Rust and Cargo 1.99.1,
mlx-rs 0.34.0. Standard release unless specified. The clean baseline
was built from `84268e5` in the same worktree. No external runtime image
was used as numerical evidence. Both model stores and the N1 attempt 2
captures were read without modification. The switch test used private
copy-on-write clones of the existing conversions. No acquisition ran.

## BF16 method and isolation

The native harness verifies both manifest hashes, all eight tensor file
hashes, shapes, dtypes and finite values. It checks tokens, padding,
positions, initial noise, schedule arrays and recorded time pairs.
All 16 predictions and updates run. At the 13 selected stages, Engine
output is compared with the FP32 witness following its own trajectory
from identical BF16 noise. The isolated path instead supplies all the
recorded BF16-run inputs named in the teacher map and measures against
the primary output. The shared G3a comparison code uses host FP64,
the fixture channel axes and the frozen norm floor. RGB is checked
before PNG conversion.

The first differing learned stage is the text encoder. Only repairs
exceeds a text limit, with maximum relative channel L₂ 0.0962245 against
0.0841292. The first denoiser and update are inside all ceilings.
All four step-04 and step-08 predictions exceed at least one ceiling.
On recorded inputs the 20 scheduler updates and four decoder input
unpacks reproduce the reference exactly. Isolated FP32 decode RMSE
ranges from 0.000622 to 0.000977. This rules out the update rule and
unpacking as sources of independent error on the captured examples.

Three bounded diagnostic runs examined the remaining differences.

1. Replacing just the caption with the recorded BF16 tensor while
   integrating from the same noise reduced pear step-08 cosine distance
   to 0.000183963, below 0.000187234. Pitcher step 04 still reached
   0.00370620 against 0.00245421 and repairs step 08 reached 0.00218453
   against 0.000981829. On repairs step 08, velocity RMSE to the primary
   fell from 0.0560066 with that evolving sample to 0.00695209 when
   the sample was also teacher-forced. Caption differences and accumulated
   denoiser differences both contribute.
2. Widening Qwen RMS or SDPA explicitly did not change measured
   distances. Forming rotary frequencies by reciprocal positive powers
   moved the errors in both directions and still missed the repairs
   channel ceiling. Kept the specified negative power.
3. At steps 04 and 08, widening SDPA produced the same velocities.
   Explicit centered layer normalization and device exponential time
   features moved isolated results without consistently closing the gap.
   On repairs step 08, respective RMSEs were 0.006870 and 0.006926.
   No alternate computation was selected to fit individual cases.

The follow-up [precision investigation](#precision-investigation-after-independent-review)
isolates a separate decoder error in accelerated FP32 products. Correcting
that error leaves the same 70 frozen failures. Widening the learned
pipeline gives near agreement with the FP32 witness across all four
requests. The accumulated BF16 trajectory differences remain unresolved
for acceptance.

The initial and optimized runs gave identical values for all 260 trajectory
and 240 isolated comparisons. The candidate still fails the numerical gate.

## BF16 frozen trajectory results

**70 of 260 comparisons exceed their ceilings** across 33 of 52 case and stage pairs. The counts for pear, boat, pitcher and repairs are 16, 15, 12, 27 respectively. Each cell below shows the largest of the five measured-to-limit ratios. Bold means above 1 before rounding. Steps are zero-based.

| Stage | pear | boat | pitcher | repairs |
| --- | ---: | ---: | ---: | ---: |
| text_encoder | 0.80000 | 0.94209 | 0.80000 | **1.14377** |
| denoiser_00 | 0.87378 | 0.83735 | 0.96860 | 0.85604 |
| scheduler_00 | 0.80193 | 0.80000 | 0.80389 | 0.80241 |
| denoiser_04 | **1.10284** | **1.03881** | **1.42580** | **1.12826** |
| scheduler_04 | 0.81444 | 0.84250 | **1.06027** | 0.84101 |
| denoiser_08 | **1.68786** | **1.23495** | **1.04304** | **1.72136** |
| scheduler_08 | 0.94807 | 0.87088 | **1.04517** | **1.13471** |
| denoiser_12 | **1.10917** | 0.99734 | 0.99858 | **1.39708** |
| scheduler_12 | **1.32606** | **1.08971** | **1.01407** | **1.50699** |
| denoiser_15 | **1.03856** | 0.96471 | **1.00595** | **1.24772** |
| scheduler_15 | **1.15216** | **1.11781** | **1.00723** | **1.37325** |
| vae_decode | **1.13830** | **1.34039** | **1.11398** | **1.29250** |
| final_image | **1.12344** | **1.40203** | **1.11363** | **1.28845** |

## Superseded BF16 teacher-forced proposal

Historical only. For each stage and metric take 1.25 times the largest isolated distance to the BF16 run over the four cases. Keep exact zeros. These are separate from the frozen trajectories. The table shows proposals rounded to eight significant digits. The underlying log retains all 240 measurements. The two right columns give the maximum and interpolated 99th percentile of relative channel L₂.

| Stage | Max abs | RMSE | 1 − cosine | Max L₂ | P99 L₂ |
| --- | ---: | ---: | ---: | ---: | ---: |
| text_encoder | 20 | 0.074964507 | 4.1324845e-06 | 0.33807742 | 0.13079543 |
| denoiser_00 | 0.20751953 | 0.018982136 | 5.0093788e-05 | 0.018068164 | 0.016929384 |
| scheduler_00 | 0 | 0 | 0 | 0 | 0 |
| denoiser_04 | 0.14160156 | 0.011448589 | 3.5695559e-05 | 0.014765108 | 0.012971202 |
| scheduler_04 | 0 | 0 | 0 | 0 | 0 |
| denoiser_08 | 0.17578125 | 0.0088959519 | 2.3998418e-05 | 0.01046122 | 0.0096997539 |
| scheduler_08 | 0 | 0 | 0 | 0 | 0 |
| denoiser_12 | 0.20019531 | 0.010871513 | 3.5393228e-05 | 0.014753571 | 0.013854734 |
| scheduler_12 | 0 | 0 | 0 | 0 | 0 |
| denoiser_15 | 0.32226562 | 0.025149887 | 0.00019167364 | 0.029062257 | 0.028015039 |
| scheduler_15 | 0 | 0 | 0 | 0 | 0 |
| vae_decode | 0.036943017 | 0.001221544 | 1.1664323e-06 | 0.0023989652 | 0.0023916601 |

## BF16 admission and speed

Charge 17,192,561,420 conversion bytes and 384 MiB of allocator cache.
Activation bytes are `2 GiB + 10,240 × width × height + 524,288 × T`
for padded length T. The fixed reserve covers host and small-shape
costs. The area term covers the FP32 decoder. The length reserve covers
the stacked caption, projected streams, causal mask and attention work
up to T = 8,192. Discovery reserves that full length for its largest
square. The exact seven pairs are checked separately because the schema
expresses side intervals and area. An available conversion is required
for the tokenizer check. A missing installation returns local import help.

Following [P4](P4-qhd.md#how-the-allowance-was-chosen), the table uses
whole-request high-water marks and a minimum 10% margin. Each smaller
size used R2 and a fresh foreground daemon. The length stress case used
8,184 repetitions of a space followed by `a` plus the eight rendering
tokens. For the ten-image run use the largest MLX peak at each T and
charge the entire daemon lifetime peak footprint against each allowance.
All sizes are in GiB except the pixel dimensions. MLX less DiT subtracts
only the 9,756,494,848 transformer payload bytes known to be simultaneous
during prediction. This increment describes the transformer stage. Decode runs separately. Physical uses the full `time -l` peak without
subtracting even the decoder or process baseline. Margin is allowance
divided by the larger increment minus one. MLX active bytes after each
request were zero. A cache hit reuses the verified handle, while each
stage still incurs mapping, file access or loading costs.

| Size | T | MLX | MLX less DiT | Physical | Allowance | Margin | Plan |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256×256 | 160 | 9.169 | 0.082 | 1.640 | 2.703 | 64.8% | 19.090 |
| 320×256 | 160 | 9.181 | 0.095 | 1.563 | 2.859 | 82.9% | 19.246 |
| 512×512 | 160 | 9.315 | 0.229 | 2.926 | 4.578 | 56.5% | 20.965 |
| 768×768 | 160 | 9.558 | 0.472 | 5.163 | 7.703 | 49.2% | 24.090 |
| 768×1024 | 160 | 9.640 | 0.554 | 6.695 | 9.578 | 43.1% | 25.965 |
| 1024×768 | 160 | 9.640 | 0.554 | 6.698 | 9.578 | 43.0% | 25.965 |
| 1024×1024 | 8192 | 10.837 | 1.750 | 8.870 | 16.000 | 80.4% | 32.387 |
| 1024×1024 | 160 | 9.802 | 0.716 | 8.947 | 12.078 | 35.0% | 28.465 |
| 1024×1024 | 240 | 9.791 | 0.705 | 8.947 | 12.117 | 35.4% | 28.504 |

All times below are seconds. Load includes cold store verification and
handle creation. Text includes the encoder read. The first step includes
transformer preparation, with a warm median of 3.768 s versus 2.090 s
for the pooled remaining steps. VAE includes loading and unpacking.
Run includes work between measured stages. CLI is elapsed generation
time excluding the later export. Cold means a new daemon with no
resident handle. The filesystem cache was not purged.

**All nine warm CLI requests met 41.6 s.** Median 39.01 s, range
38.47–40.40 s. Median daemon run 38.976 s. The separate maximum-length
stress request took 148.76 s cold. The speed result describes the N0
prompts. Longer prompts cost more. The 41.6 s comparison is the
user-supplied local figure. No external runtime ran in N4.

The smaller-size and length probes preceded the extraction of the shared
mapping crate. The optimized arithmetic was the same. The gallery,
public switches and final reference suite used the committed candidate.

The first version took 44.92 s warm on C6. Compiling just the gate
and product gave 45.01 s. Keeping FP32 head normalization and rotation
on the contiguous head dimension before transposing, and compiling
the pointwise rotation, brought the same prompt to 40.27 s. R2 and C6
were byte-identical across those trials and the clean gallery. No
further tuning after the speed and footprint targets were met.

| Prompt | Load | Text | 16 steps | Mean step | VAE | Pixels + PNG | Run | CLI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R1 | 5.401 | 1.281 | 35.356 | 2.210 | 2.477 | 0.065 | 44.634 | 44.75 |
| R2 | 0.000 | 1.307 | 35.994 | 2.250 | 2.322 | 0.066 | 39.720 | 39.75 |
| R3 | 0.000 | 1.491 | 36.554 | 2.285 | 2.233 | 0.069 | 40.374 | 40.40 |
| R4 | 0.000 | 1.351 | 35.298 | 2.206 | 2.240 | 0.060 | 38.976 | 39.01 |
| C1 | 0.000 | 1.325 | 34.853 | 2.178 | 2.231 | 0.157 | 38.594 | 38.61 |
| C2 | 0.000 | 1.308 | 34.864 | 2.179 | 2.240 | 0.086 | 38.527 | 38.53 |
| C3 | 0.000 | 1.347 | 34.750 | 2.172 | 2.253 | 0.061 | 38.438 | 38.47 |
| C4 | 0.000 | 1.674 | 34.953 | 2.185 | 2.261 | 0.075 | 38.996 | 39.02 |
| C5 | 0.000 | 1.318 | 34.677 | 2.167 | 2.277 | 0.150 | 38.450 | 38.48 |
| C6 | 0.000 | 1.288 | 35.376 | 2.211 | 2.250 | 0.068 | 39.012 | 39.02 |

## BF16 visual observations for review

The four Engine replays and corresponding N1 BF16 and FP32 captures
have closely similar layouts at inspection scale. A green pear lies
sideways on a white plate with its stem at the right edge. The red
folded boat has a dark rippled reflection in gray water. No clear sky
or horizon is visible. The speckled blue pitcher is backlit and one of
the three lemon pieces is a cut half. Repairs shows two adults with the
bell and folded umbrella, two stools, clock, bicycle and black cat.
The cat is in front of the left stool. Gold REPAIRS appears in the
opening instead of on the open door. These placement issues are
visible in both N1 precisions too. I saw no blank frame or abrupt
edge of a decoded tile. This inspection does not resolve numeric drift.

The ten public CLI images below use the original N0 captions, 1024²
and seed 42. The repair caption therefore has a different seed than
the N1 capture. Full-resolution PNGs and per-request receipts remain
in the N4 review logs. Claude owns the verdict.

| ID | Observation |
| --- | --- |
| R1 | Cool light from the left window picks out loose gray hair and skin texture. The navy cardigan, blurred cupboards and kettle are visible. |
| R2 | Two wet, clay-streaked hands surround a ridged cup on the wheel. The nearer hand is cropped at the left. Some fingers are hidden. |
| R3 | Both cyclists and bikes are in frame with reflections and the requested jacket colors. They face each other with nearly touching front wheels. The image reads as a meeting head-on. |
| R4 | Spoon, droplets, scratched wood and a curved bright pattern in the left shadow are visible. The glass is seen somewhat from above. The handle shifts slightly at the waterline. |
| C1 | Four separated red discs above three separated blue squares on white. |
| C2 | Yellow cube at left, blue sphere at right and a red cone behind. The sphere occludes the lower center of the cone, leaving part of its base visible on the right. |
| C3 | Glossy blue pitcher with one handle and spout. Three whole lemons to its right, warm window light and long shadows on wood. |
| C4 | The white sign reads “NORTH & SON” over “OPEN 08:30” in the green frame. Small print-like marks remain on the books behind it. |
| C5 | The white ticket has two centered black lines, “BERLIN 27” and “北京南站”, on a dark gray background. |
| C6 | Both adults are head to toe with the requested clothing, bell and blue umbrella. There are two stools, a clock, a black cat at the left stool and a partially occluded white bicycle. Gold REPAIRS appears on the dark brick surface inside the opening. |

## Verification and reproduction at the original candidate

After the documented native setup, use the locked workspace and
`CARGO_TARGET_DIR=build/target`. Build outside the GPU lock. Run compiled
test executables under the lock on the reference Mac with
`RESUT_GPU_TESTS=1` for explicitly selected GPU tests. These commands
show the test selection. Supply the executable paths printed by Cargo
and a private store with all three pins for the switching test.

```sh
cargo fmt --all --check
cargo clippy --locked --workspace -- -D warnings
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo clippy --locked --workspace --no-default-features -- -D warnings
cargo clippy --locked --workspace --no-default-features --all-targets -- -D warnings
RESUT_CPU_ONLY=1 cargo test --locked --workspace --no-fail-fast --target aarch64-apple-darwin
cargo test --locked --workspace --no-run
cargo test --locked --release -p resut-flux3 --test model --no-run
cargo test --locked --release -p resut --test daemon --no-run
cargo test --locked -p resut-flux -p resut-z-image --test model --no-run
lockf -k "$RESUT_GPU_LOCK" env RESUT_GPU_TESTS=1 "$flux3_test" n1_reference_acceptance --exact --ignored --nocapture
lockf -k "$RESUT_GPU_LOCK" env RESUT_GPU_TESTS=1 RESUT_THREE_MODEL_STORE="$store" "$daemon_test" public_three_model_daemon_acceptance --exact --ignored --nocapture
for suite in "$flux_test" "$z_image_test"; do
  lockf -k "$RESUT_GPU_LOCK" env RESUT_GPU_TESTS=1 "$suite" g3a_reference_acceptance --exact --ignored --nocapture
done
```

At `a1f8716` the N4 harness expects `build/n3-flux3-store` and
`artifacts/n1-attempt2/flux3-image-klein`. It writes four review PNGs
under `build/`. The N0 gallery used a private foreground daemon with
the default budget, one `resut generate --request … --json` per prompt
then `resut artifact export`. A separate guard logged elapsed lock time,
pressure, thermal state, swap and process-tree footprint. Its stop limits
were pressure other than level 1, serious thermal state, swap growth
above 128 MiB over one idle baseline or the lock time cap. The test
harness checks MLX peaks at stage boundaries and the CLI driver checks
each completed result against its admitted plan.

Formatting, the four Clippy invocations with warnings denied, headless
workspace tests (95 passed, 26 ignored), the 22 byte-identical exported
schemas and Minimal, Standard, Observable and Research release builds all
passed. Each CLI reported a clean candidate and the expected features.
The release builds shared the target directory. The private gallery used
the saved default Standard pair. Some test and variant compilation outside
the GPU lock overlapped the first gallery requests. No time correction
has been applied.

The public missing-installation test returned local acquisition guidance.
With the three-model store the overlong rendering (8,193 tokens) and
guidance were refused before queueing. The model remained available and
the job list empty. Four 256² requests succeeded. The two FLUX 3 PNGs
matched byte for byte, and a running 1024² request cancelled. These
are reported bytes including the starting residency in the switch plan.

| Request | MLX peak | Plan | Other retained | Unloaded |
| --- | ---: | ---: | ---: | ---: |
| FLUX 3 | 9,828,184,332 | 20,455,729,932 | 0 | 0 |
| FLUX.2 | 14,571,639,330 | 33,222,538,450 | 17,192,561,420 | 0 |
| Z-Image | 20,735,034,018 | 31,673,791,698 | 0 | 31,271,138,514 |
| FLUX 3 | 20,252,043,398 | 20,654,771,654 | 0 | 20,252,118,470 |

The last peak reflects the outgoing Z-Image model. The admission decision
accounts for the larger of starting residency with cache and the incoming
plan after eviction. A FLUX 3 handle is conservatively charged the full
conversion even when all stage arrays have already dropped.

Both previous frozen BF16 suites passed, including flagged near-limit
values. FLUX.2 passed 135 trajectory and 120 teacher-forced comparisons.
Pear final-image cosine and boat text cosine were borderline. Z-Image
passed 150 trajectory and 150 teacher-forced comparisons. Pitcher text
P99 relative channel L₂ was borderline. All six G3a output rasters
matched the previously generated files in the worktree.

The 27 prebuilt standard workspace test executables ran from their
crate directories under the lock with opt-in tests disabled. 95 passed,
26 ignored and zero failed. Doc tests were included in the headless
workspace run. The public CLI byte comparison used identical requests
and conversions on clean Standard builds `84268e5` and `a1f8716`.
All six exported PNGs compared equal. SHA-256 prefixes follow.

| Model | R2, seed 42 | C4, seed 8675309 | C6, seed 42 |
| --- | --- | --- | --- |
| FLUX.2 | `fec545a0dffbdb53` | `9d81320903f4d807` | `6f5143b4326fc55a` |
| Z-Image | `117ed46705ff66cb` | `86d6565997987743` | `2f8d574e8df6b606` |

With the budget lowered to exactly 20,455,729,932 bytes, 256² pear
(T = 80) succeeded and R2 (T = 160) was refused before queueing.
The second case required 20,497,672,972 bytes, exactly 40 MiB more.
Discovery reported a conservative maximum square of zero at this
budget because no square fits the longest legal rendering. The daemon
peak footprint for the successful request was 1,535,395,304 bytes.

A separate foreground daemon repeated the first three switches, then
loaded FLUX 3 for 1024² C6 after Z-Image. Process lifetime peak physical
footprint was 21,242,478,000 bytes (19.784 GiB) for the entire sequence.
The last job took 46.95 s cold including 5.839 s model load. Its PNG
matched the gallery exactly. None of the switching or speed runs raised
the 48 GiB default.

## Initial GPU accounting

The guard logged 28 acquisitions totaling 2,077.404 s. Charging an
additional 0.1 s per acquisition and rounding up gives **34 min 41 s
of 120 min**. This includes the baseline, initial unregistered-model
attempt, both full N4 runs, diagnostic variants, qualification, the
ten exports, regression tests and harness retries. Three harness
attempts stopped on a driver invocation, request path or directory
name error and were corrected. The two complete N4 runs failed on the
frozen comparisons reported here. Pressure stayed at level 1, thermal
state nominal, with no measured swap growth over the one idle baseline
of 1,431,240,704 bytes. No observed MLX peak exceeded its plan. The
private daemons stopped and the retained lock file was free at handoff.

## Precision investigation after independent review

Claude independently recomputed the decoder on CPU from the recorded
inputs. The reported RMSE to the reference was 3.5–4.6 × 10⁻⁷ in FP32
and 1.3 × 10⁻⁷ in FP64. This puts the much larger isolated error on the
Engine side. FP32 weights and activations alone do not guarantee that
the backend uses full precision for each product.

### Controls and measurements

The controls use the same pinned native inputs on the reference Mac.
Only disposable copies under ignored `build/` were varied. The product
build, native setup, Cargo lock, N1 files, coefficients and limits stayed
unchanged. No external inference implementation was consulted. The
diagnostic harness uses the candidate math and the release compiler.
The default control reproduced all 500 original distances exactly.

- **Default** uses the original Metal library. The pinned MLX
  `enable_tf32()` defaults to true. For eligible operations, dispatch
  can select the accelerated NAX kernels even with FP32 inputs.
- **Descriptor false** keeps that dispatch and changes only the
  relaxed-precision argument from true to false in both tile shapes
  in each of `steel/gemm/nax.h` and `steel/attn/nax.h`. The library
  was rebuilt offline and colocated with the test executable.
- **NAX off** makes `is_nax_available()` return false in the diagnostic
  copy. The default Metal library remains available for regular kernels.
- **TF32 off** uses the original library with `MLX_ENABLE_TF32=0` set
  before process start. This bypasses NAX for eligible FP32 products
  while retaining the BF16 path. It is process-wide.
- **Direct** bypasses the Winograd selection in the diagnostic copy of
  `conv.cpp`. The 3×3 shapes below then take the implicit GEMM path.
  The standard Winograd path transforms tiles, calls `steel_matmul` and
  inversely transforms the result. It can amplify product error.

Each cell gives **RMSE to the host FP64 result / median milliseconds**.
The host sums products in FP64 after representing both inputs in the
tested dtype. It computes softmax in FP64. No output rounding is applied
to the reference in this table. Timings cover one full operation through
synchronous evaluation, 11 calls after four warmups, excluding input
generation, readback and host checking. Submillisecond timings include
launch overhead. The same seeded bounded inputs were used across variants.

| Operation | Default | Descriptor false | NAX off | TF32 off |
| --- | ---: | ---: | ---: | ---: |
| early fp32 | 0.0007139 / 1.586 | 1.416 / 2.392 | 9.862e-07 / 2.375 | 9.862e-07 / 2.999 |
| vae_proj fp32 | 0.0007777 / 0.238 | 1.404 / 0.439 | 4.033e-07 / 0.873 | 4.033e-07 / 0.952 |
| joint fp32 | 0.0001214 / 1.437 | 0.1249 / 1.625 | 4.508e-08 / 1.103 | 4.508e-08 / 1.174 |
| vae_attn fp32 | 8.362e-05 / 1.286 | 0.06555 / 1.418 | 4.532e-08 / 1.309 | 4.532e-08 / 1.359 |
| conv32 fp32 | 1.158e-06 / 2.474 | 1.158e-06 / 1.748 | 1.158e-06 / 1.745 | 1.158e-06 / 1.822 |
| conv64 fp32 | 0.006281 / 2.580 | 1.344 / 2.989 | 8.114e-06 / 3.009 | 8.114e-06 / 3.116 |
| early bf16 | 0.00166 / 1.191 | 0.00166 / 1.383 | 0.00166 / 1.961 | 0.00166 / 1.190 |
| vae_proj bf16 | 0.001654 / 0.250 | 0.001654 / 0.256 | 0.001654 / 0.311 | 0.001654 / 0.192 |
| joint bf16 | 0.0001511 / 0.317 | 0.1195 / 1.289 | 0.0001479 / 1.658 | 0.0001511 / 0.278 |
| vae_attn bf16 | 0.0002482 / 1.031 | 0.0002482 / 1.074 | 0.0002482 / 0.546 | 0.0002482 / 1.114 |
| conv32 bf16 | 0.001624 / 1.749 | 0.001624 / 2.109 | 0.001624 / 1.773 | 0.001624 / 2.488 |
| conv64 bf16 | 0.05764 / 2.148 | 0.05764 / 2.115 | 0.05763 / 2.532 | 0.05764 / 1.895 |

- Early projects 256×3072 by the transpose of 3072×3072. VAE projection
  uses 1024×512 and 512×512. We checked 32,768 deterministic output positions
  per matrix.
- Joint uses 24 heads, 336 slots and width 128, the 256² image plus
  80 caption slots. VAE attention uses one head, 1,024 slots and width
  512. Both call MLX SDPA. The former qualifies for fused attention,
  the latter exercises its fallback. We checked all channels of 128 queries.
- Convolution uses 3×3, unit stride, padding one, 512 channels in and
  out, at 32² and 64². We checked 16,384 deterministic output positions
  directly. The second shape reaches the Winograd size threshold.
  BF16 convolution is a control for the older models. FLUX 3 decodes
  in FP32.

### What the controls isolate

**The literal descriptor edit breaks correctness.** For a 512² FP32
identity matrix I and an exactly representable integer pattern X, the
default and NAX-off runs returned exact I×I, X×I, I×X and X×Iᵀ. With
the descriptor edit alone, 768 entries of I×I and 259,826 of 262,144
entries of X×I were wrong. All four pure BF16 identity checks passed
in each variant, but the modified joint attention still failed badly.
The pinned kernels copy fixed register indices to and from cooperative
tensors. The SDK describes lane distribution as implementation-defined.
The failures are consistent with an incompatible layout. The experiment
proves that flipping the bit is invalid in this implementation. It does
not measure accurate FP32 at the original accelerated speed.

**FP32 dispatch is the dominant isolated decoder error.** On the 64²
convolution, switching off TF32 alone reduced FP32 RMSE from 0.006281
to 0.000008114. Direct convolution gave 0.000001213 with either
dispatch. The 32² control never went through Winograd and remained at
0.000001158. At 64² in BF16, direct convolution reduced RMSE from
0.05764 to 0.001653. This last result characterizes the synthetic
operation only. No BF16 decoder change is proposed.

Full-output digests of all six FP32 microbenchmarks with TF32 off matched
NAX off. All six BF16 digests with TF32 off matched the default.
Disabling NAX entirely changes even BF16 products. For example, on
the 3,072-wide projection, default RMSE to full FP64 was 0.001660 and
RMSE to the same result rounded to BF16 was 0.00002176. For NAX off
these were 0.001660 and 0.00002502. Most of the per-product distance
in this example comes from rounding the result to BF16. Small differences
in the underlying reduction can still choose different BF16 neighbors.

### Four-case replays

Counts are out of 65 frozen comparisons per case, 260 overall. All four
worst ratios are cosine distances. The isolated path also measured all
240 teacher-forced distances per variant. Seconds per step average the
32 evaluated updates across pitcher and repairs at 1024², including
transformer preparation at step zero. The timer excludes the host
comparisons between boundaries. This instrumented test differs from
the public CLI timings below.

| Variant | Pear | Boat | Pitcher | Repairs | Total | Worst case / stage | Ratio | s/step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default | 16 | 15 | 12 | 27 | 70 | repairs / denoiser_08 | 1.721364 | 2.482 |
| Descriptor false | 65 | 65 | 65 | 64 | 259 | boat / text_encoder | 73631.797123 | 2.749 |
| NAX off | 0 | 19 | 0 | 46 | 65 | repairs / denoiser_08 | 4.776305 | 7.497 |
| TF32 off | 16 | 15 | 12 | 27 | 70 | repairs / denoiser_08 | 1.721364 | 2.399 |

Isolated decoder RMSE to the same primary outputs, with the recorded FP32 input.

| Variant | Pear | Boat | Pitcher | Repairs |
| --- | ---: | ---: | ---: | ---: |
| Default | 0.0006228 | 0.00062203 | 0.00078712 | 0.00097724 |
| Descriptor false | 0.46447 | 0.61499 | 0.57722 | 0.53517 |
| NAX off | 5.8289e-07 | 5.4001e-07 | 1.8523e-06 | 2.4154e-06 |
| TF32 off | 5.8289e-07 | 5.4001e-07 | 1.8523e-06 | 2.4154e-06 |
| Direct only | 0.00013377 | 0.00015102 | 0.00012852 | 0.00013125 |
| NAX off + direct | 3.5197e-07 | 3.7385e-07 | 1.7937e-06 | 2.3179e-06 |

Worst teacher-forced RMSE across cases, against the primary captures.
All 20 isolated updates per variant were exact. These distances have
no frozen pass threshold.

| Stage | Default | Descriptor false | NAX off | TF32 off |
| --- | ---: | ---: | ---: | ---: |
| text_encoder | 0.0599716 | 62.5982 | 0.0518336 | 0.0599716 |
| denoiser_00 | 0.0151857 | 1.64078 | 0.0121462 | 0.0151857 |
| denoiser_04 | 0.00915887 | 1.25849 | 0.00890783 | 0.00915887 |
| denoiser_08 | 0.00711676 | 1.08651 | 0.00737169 | 0.00711676 |
| denoiser_12 | 0.00869721 | 1.17652 | 0.00759671 | 0.00869721 |
| denoiser_15 | 0.0201199 | 1.30689 | 0.0233844 | 0.0201199 |

The isolated decoder shows two effects. Direct convolution alone
reduced the isolated RMSE to 0.000129–0.000151. Bypassing reduced
precision for FP32 products alone cut it by factors of 405–1,152.
Maximum absolute error fell from 0.02955 to 0.0000515 with TF32 off.
With NAX and Winograd off, RMSE ranged from 3.52 × 10⁻⁷ to 2.32 × 10⁻⁶.
Winograd magnifies the product error, especially in the transformed
domain. It is not the only source. Even the VAE projections and spatial
attention outside those convolutions use eligible products. These
effects interact, so their RMSE reductions cannot be added.

**The decoder discrepancy and the trajectory failures are distinct.**
TF32 off changed all 20 isolated decoder measurements and all 40
decode and final-image trajectory measurements. The other 440 distances
were identical to the default. The same 70 comparisons failed. Final
RGB RMSE to the witness moved by at most 0.0000351. Each of the 40 changed ratios
moved by at most 0.01005. Disabling NAX in BF16 too changes the trajectory
itself. It cleared pear and pitcher while increasing the worst repairs
cosine distance from 0.00169008 to 0.00468951 against 0.000981829.
A lower count with a larger worst error is not an accuracy win.

### Widened FP32 diagnostic

A separate ignored copy retained the same staged pipeline, input tokens,
positions, initial noise and 16-step schedule. It promoted the stored BF16
weights without inventing extra bits. It kept the embeddings, rotary
tables, gains, activations, both normalized times, modulation, state,
updates, inverse BN and decoder in FP32. NAX and Winograd were both
disabled. For isolation the test used the FP32 witness inputs. For
trajectories it generated every boundary from the common realized noise.
This is a numerical control, outside the served BF16 profile.

MLX was limited to **37 GiB**. Before execution, the plan took the
larger of three times the converted transformer bytes during widening
and twice those bytes plus image workspace and twice the text allowance
during evaluation. The plan added 2 GiB for replay buffers and 384 MiB
for cache. Both the 37 GiB ceiling and the default 48 GiB budget applied.
Only one learned component was live at a time.

The first four numeric columns give free-running RMSE to the FP32
witness. The last column gives the largest isolated RMSE across cases.
Only the trajectory has a final RGB stage.

| Stage | Pear | Boat | Pitcher | Repairs | Isolated max |
| --- | ---: | ---: | ---: | ---: | ---: |
| text_encoder | 8.9944e-06 | 1.042e-05 | 1.0235e-05 | 1.2376e-05 | 1.2376e-05 |
| denoiser_00 | 6.6094e-06 | 5.6904e-06 | 3.6128e-06 | 5.8562e-06 | 6.3242e-06 |
| scheduler_00 | 7.1712e-08 | 6.3442e-08 | 4.6296e-08 | 6.5005e-08 | 0 |
| denoiser_04 | 5.5118e-06 | 7.1984e-06 | 8.8957e-06 | 1.7296e-05 | 4.3065e-06 |
| scheduler_04 | 2.181e-07 | 2.9122e-07 | 2.5937e-07 | 4.2531e-07 | 0 |
| denoiser_08 | 4.196e-06 | 7.2497e-06 | 5.3457e-06 | 1.9849e-05 | 2.5511e-06 |
| scheduler_08 | 4.5066e-07 | 8.3001e-07 | 6.0756e-07 | 1.7362e-06 | 0 |
| denoiser_12 | 1.1567e-05 | 8.4729e-06 | 6.3478e-06 | 2.7294e-05 | 3.4506e-06 |
| scheduler_12 | 1.9498e-06 | 2.3805e-06 | 1.6695e-06 | 6.4251e-06 | 0 |
| denoiser_15 | 2.8267e-05 | 1.7754e-05 | 1.3076e-05 | 5.8875e-05 | 7.5476e-06 |
| scheduler_15 | 1.3829e-05 | 9.3125e-06 | 6.541e-06 | 3.0464e-05 | 0 |
| vae_decode | 7.0952e-06 | 7.9084e-06 | 3.9331e-06 | 1.5747e-05 | 2.3749e-06 |
| final_image | 3.547e-06 | 3.9543e-06 | 1.9664e-06 | 7.8731e-06 | — |

All 20 isolated scheduler outputs and all four inverse-normalized
decoder inputs were exact. Across the four final images, the maximum
absolute error was 0.001097, the largest cosine distance 2.83 × 10⁻¹⁰
and the largest channel-relative L₂ 2.54 × 10⁻⁵. The largest free-running
velocity RMSE was 0.0000589 at repairs step 15. The corresponding
worst isolated step-15 RMSE was 0.00000755. The 1024² mean was 8.214 s
per step. Peak MLX was 19.665 GiB against a 32.782 GiB maximum plan.
Peak physical footprint was 20.832 GiB. None of the 260 distances
exceeded the BF16 ceilings. This is a scale comparison only.

**Mathematics.** Agreement across the 13 stages on four different
requests strongly supports the implemented equations, order, indexing
and update rule. It does not prove bit equivalence or cover every input.
The following comparison separates the scale of native BF16 drift from
the small FP32 implementation difference. Each cell is final normalized
RGB RMSE to the same FP32 witness. The N1 column is the frozen RMSE
ceiling divided by its 1.25 multiplier.

| Case | N1 BF16 | Engine BF16 | BF16 with TF32 off | Widened FP32 |
| --- | ---: | ---: | ---: | ---: |
| Pear | 0.00665007 | 0.00785347 | 0.00781840 | 0.000003547 |
| Boat | 0.00534954 | 0.00689174 | 0.00690321 | 0.000003954 |
| Pitcher | 0.01901251 | 0.02243170 | 0.02242668 | 0.000001966 |
| Repairs | 0.01540823 | 0.01957946 | 0.01957558 | 0.000007873 |

**Remaining BF16 error.** With accelerated FP32 products excluded,
the final distances are still 0.00690–0.02243. Both the N1 baseline
and the large reduction on widening show the effect of repeatedly
rounding learned features, time inputs, predictions and updated states.
The NAX-off results demonstrate that changing BF16 kernels
can move a trajectory in either direction. The controls do not
assign every excess above N1 to a particular rounding site. By the
triangle inequality, the final RMSE between the BF16 and widened
Engine outputs differs from the BF16-to-witness distance by at most
0.00000788 in every case. No frozen threshold is replaced by this diagnostic.

### Public timing and output checks

Each model and mode used a fresh daemon with the default budget.
The public CLI submitted R2 then C6, both 1024² with seed 42, and
exported the PNGs. The table compares PNG bytes against the original
Standard candidate. Its existing-model outputs had already matched
`84268e5`. Times are daemon seconds. The warm step mean includes the
first prediction. With one warm observation per cell, small differences
cannot establish a repeatable speed change.

| Model | Variant | R2 cold | C6 warm | Warm step | VAE | Identical R2 / C6 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| FLUX.2 | Default | 22.148 | 10.584 | 2.134 | 1.779 | yes / yes |
| FLUX.2 | TF32 off | 22.076 | 10.725 | 2.154 | 1.837 | yes / yes |
| FLUX.2 | NAX off | 39.141 | 27.562 | 6.242 | 1.974 | no / no |
| Z-Image | Default | 52.370 | 32.910 | 3.417 | 1.844 | yes / yes |
| Z-Image | TF32 off | 50.473 | 32.071 | 3.333 | 1.764 | yes / yes |
| Z-Image | NAX off | 112.917 | 93.148 | 10.044 | 1.987 | no / no |
| FLUX 3 | Default | 44.060 | 38.634 | 2.194 | 2.152 | yes / yes |
| FLUX 3 | TF32 off | 44.530 | 39.222 | 2.223 | 2.356 | no / no |
| FLUX 3 | NAX off | 124.430 | 121.767 | 7.378 | 2.391 | no / no |

### Recommendation before the FP32 decision

Keep the shipped settings unchanged. The literal descriptor change
fails exact identity tests. Disabling all NAX changes both existing
models, misses the speed target and worsens the largest numerical miss.
Neither variant is a release candidate.

For a separate decoder-accuracy experiment, the smallest maintainable
option is the pinned backend's existing `MLX_ENABLE_TF32=0` setting at
process launch. It removes 99.75–99.91% of the isolated decoder RMSE
and keeps the fast BF16 kernels. The invalid descriptor experiment
prevents attributing that improvement to the descriptor bit alone.
The improvement measures the whole FP32 dispatch change.

Both older models produced byte-identical PNGs on R2 and C6 with TF32 off.
Warm run times changed by +0.14 s for FLUX.2 and −0.84 s for Z-Image.
Both FLUX 3 PNGs changed. Its warm run took 39.22 s, up 0.59 s and
within the 41.6 s target on C6. MLX caches this setting on first use
in `utils.h`. Toggling it per job in a shared daemon would be unreliable.
The samples cannot guarantee identity on every existing profile.
Any process-wide default needs a separate user decision and renewed
regression checks. The option resolves none of the 70 misses and gives
no basis for a tolerance change.

### Reproduction and follow-up checks

The precision probes used the locked release test build described above.
For an unmodified Engine replay with the selective control, set the
variable before starting the compiled test in a fresh process under
the same memory and time guard.

```sh
lockf -k "$RESUT_GPU_LOCK" env MLX_ENABLE_TF32=0 RESUT_GPU_TESTS=1 "$flux3_test" n1_reference_acceptance --exact --ignored --nocapture
```

For review, the ignored `build/n4/precision/` directory holds the
diagnostic harnesses, the offline native copy and the control libraries.
The `stock`, `strict` and `off` directories have matching executable
digests. The descriptor control uses a different colocated Metal library.
The host copy checks `N4_NO_NAX=1` in `is_nax_available()` and
`N4_NO_WINO=1` at the Winograd selection. Neither hook exists in the
product. Raw logs use `p-micro-*`, `p-id-*`, `p-suite-*`, `p-decoder-*`,
`p-wide` and `p-old-*` or `p-new-*` for daemon checks. All four BF16
suite processes completed all measurements and failed the frozen
assertion as expected.

The shared-code cleanup in `e7fe50c` removed four blank lines.
Formatting, the four Clippy configurations with warnings denied and the
headless workspace suite (95 passed, 26 ignored) passed again. The
handoff hashes matched, including the frozen tables and N1 manifests.

### GPU accounting through the precision investigation

The follow-up used 22 lock acquisitions totaling 2,325.543 s. With the same
0.1 s charge per acquisition and rounding up, this is **38 min 48 s
of the 60 min review allocation** and **73 min 28 s of 120 min overall**
across 50 acquisitions. Pressure remained at level 1, thermal state
nominal and swap below the original idle baseline. Every measured MLX
peak stayed within its plan. All nine private daemon runs stopped
and the retained GPU lock was free at handoff.

## Historical BF16 exceedances

Distances and ceilings rounded here to nine significant digits. All comparisons use unrounded values. Relative L₂ columns in the proposal use the same definitions as the last two metric names below.

| Case | Stage | Metric | Observed | Frozen | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| pear | denoiser_04 | cosine_distance | 0.000420854944 | 0.000381611237 | 1.102837 |
| pear | denoiser_08 | max_absolute | 0.396122098 | 0.336574763 | 1.176922 |
| pear | denoiser_08 | rmse | 0.0300885027 | 0.0262313971 | 1.147042 |
| pear | denoiser_08 | cosine_distance | 0.000316025564 | 0.000187234145 | 1.687863 |
| pear | denoiser_08 | max_channel_relative_l2 | 0.0436664606 | 0.0316412333 | 1.380049 |
| pear | denoiser_08 | p99_channel_relative_l2 | 0.0409625633 | 0.0306425657 | 1.336786 |
| pear | denoiser_12 | cosine_distance | 0.000546316702 | 0.000492547001 | 1.109167 |
| pear | scheduler_12 | max_absolute | 0.11912322 | 0.0945775211 | 1.259530 |
| pear | scheduler_12 | rmse | 0.0101202692 | 0.0098380901 | 1.028682 |
| pear | scheduler_12 | cosine_distance | 9.37662369e-05 | 7.07102728e-05 | 1.326062 |
| pear | scheduler_12 | max_channel_relative_l2 | 0.0191796119 | 0.0191596574 | 1.001041 |
| pear | scheduler_12 | p99_channel_relative_l2 | 0.0187342573 | 0.0181160337 | 1.034126 |
| pear | denoiser_15 | cosine_distance | 0.00154404235 | 0.00148671017 | 1.038563 |
| pear | scheduler_15 | cosine_distance | 0.000697875786 | 0.000605713427 | 1.152155 |
| pear | vae_decode | cosine_distance | 0.000648956192 | 0.000570109072 | 1.138302 |
| pear | final_image | cosine_distance | 9.56787613e-05 | 8.51656809e-05 | 1.123443 |
| boat | denoiser_04 | max_channel_relative_l2 | 0.0365146275 | 0.035150563 | 1.038806 |
| boat | denoiser_08 | max_absolute | 0.218079805 | 0.176589563 | 1.234953 |
| boat | denoiser_08 | cosine_distance | 0.000119508402 | 0.000107803578 | 1.108575 |
| boat | denoiser_08 | max_channel_relative_l2 | 0.025287604 | 0.0246608403 | 1.025415 |
| boat | scheduler_12 | cosine_distance | 4.35770314e-05 | 3.99893866e-05 | 1.089715 |
| boat | scheduler_12 | max_channel_relative_l2 | 0.0143362051 | 0.0139060039 | 1.030936 |
| boat | scheduler_15 | cosine_distance | 0.000263740182 | 0.000235943906 | 1.117809 |
| boat | vae_decode | rmse | 0.0137834817 | 0.0133738629 | 1.030628 |
| boat | vae_decode | cosine_distance | 0.000339171164 | 0.000253039537 | 1.340388 |
| boat | vae_decode | max_channel_relative_l2 | 0.0269166177 | 0.0258642311 | 1.040689 |
| boat | vae_decode | p99_channel_relative_l2 | 0.0268939455 | 0.0258501086 | 1.040380 |
| boat | final_image | rmse | 0.00689174069 | 0.00668693099 | 1.030628 |
| boat | final_image | cosine_distance | 5.80191152e-05 | 4.13822976e-05 | 1.402027 |
| boat | final_image | max_channel_relative_l2 | 0.0121190881 | 0.0116463002 | 1.040596 |
| boat | final_image | p99_channel_relative_l2 | 0.0121124501 | 0.0116398302 | 1.040604 |
| pitcher | denoiser_04 | rmse | 0.0982546805 | 0.0920245619 | 1.067701 |
| pitcher | denoiser_04 | cosine_distance | 0.00349922094 | 0.00245421045 | 1.425803 |
| pitcher | denoiser_04 | max_channel_relative_l2 | 0.109675662 | 0.106899686 | 1.025968 |
| pitcher | denoiser_04 | p99_channel_relative_l2 | 0.108422534 | 0.103680472 | 1.045737 |
| pitcher | scheduler_04 | max_absolute | 0.0636527538 | 0.0600346923 | 1.060266 |
| pitcher | denoiser_08 | cosine_distance | 0.00443650213 | 0.00425344925 | 1.043036 |
| pitcher | scheduler_08 | cosine_distance | 9.24792121e-05 | 8.8482445e-05 | 1.045170 |
| pitcher | scheduler_12 | cosine_distance | 0.00138251119 | 0.00136333071 | 1.014069 |
| pitcher | denoiser_15 | cosine_distance | 0.016184915 | 0.0160891471 | 1.005952 |
| pitcher | scheduler_15 | cosine_distance | 0.0106129183 | 0.010536717 | 1.007232 |
| pitcher | vae_decode | cosine_distance | 0.00392974572 | 0.00352766787 | 1.113978 |
| pitcher | final_image | cosine_distance | 0.000707325235 | 0.000635155339 | 1.113626 |
| repairs | text_encoder | max_channel_relative_l2 | 0.0962244756 | 0.0841292297 | 1.143770 |
| repairs | denoiser_04 | cosine_distance | 0.000651976827 | 0.000577861824 | 1.128257 |
| repairs | denoiser_08 | max_absolute | 2.50294805 | 2.36138046 | 1.059951 |
| repairs | denoiser_08 | rmse | 0.0695808634 | 0.0593700745 | 1.171985 |
| repairs | denoiser_08 | cosine_distance | 0.00169008451 | 0.000981828654 | 1.721364 |
| repairs | denoiser_08 | max_channel_relative_l2 | 0.0884198763 | 0.0767106066 | 1.152642 |
| repairs | denoiser_08 | p99_channel_relative_l2 | 0.0856159366 | 0.072158152 | 1.186504 |
| repairs | scheduler_08 | max_absolute | 0.185396671 | 0.163386464 | 1.134713 |
| repairs | scheduler_08 | cosine_distance | 3.03496026e-05 | 2.77921276e-05 | 1.092022 |
| repairs | denoiser_12 | rmse | 0.107498012 | 0.101668448 | 1.057339 |
| repairs | denoiser_12 | cosine_distance | 0.00437550077 | 0.00313189889 | 1.397076 |
| repairs | denoiser_12 | p99_channel_relative_l2 | 0.13950704 | 0.138000902 | 1.010914 |
| repairs | scheduler_12 | rmse | 0.0262053159 | 0.023868078 | 1.097923 |
| repairs | scheduler_12 | cosine_distance | 0.000606721669 | 0.000402604885 | 1.506990 |
| repairs | scheduler_12 | max_channel_relative_l2 | 0.0531922423 | 0.0504038504 | 1.055321 |
| repairs | scheduler_12 | p99_channel_relative_l2 | 0.0516201708 | 0.0484247781 | 1.065987 |
| repairs | denoiser_15 | cosine_distance | 0.0120495782 | 0.00965726172 | 1.247722 |
| repairs | denoiser_15 | p99_channel_relative_l2 | 0.204615007 | 0.201397988 | 1.015973 |
| repairs | scheduler_15 | max_absolute | 3.74909759 | 3.67689475 | 1.019637 |
| repairs | scheduler_15 | rmse | 0.107287316 | 0.102364095 | 1.048095 |
| repairs | scheduler_15 | cosine_distance | 0.00562275974 | 0.0040944762 | 1.373255 |
| repairs | vae_decode | rmse | 0.0391627978 | 0.038524146 | 1.016578 |
| repairs | vae_decode | cosine_distance | 0.00214557283 | 0.00166001779 | 1.292500 |
| repairs | final_image | rmse | 0.0195794582 | 0.0192602923 | 1.016571 |
| repairs | final_image | cosine_distance | 0.00178558896 | 0.00138584115 | 1.288451 |
| repairs | final_image | max_channel_relative_l2 | 0.0683636829 | 0.0649097428 | 1.053211 |
| repairs | final_image | p99_channel_relative_l2 | 0.0681587401 | 0.0647643288 | 1.052412 |

## Independent review of the FP32 profile

Claude reviewed code, tests and records at `83b08f7` on 2026-12-20 and accepts the implementation. No blocking code
defect was found. The acceptance, identity and timing results are Codex's runs on the reference Mac and were
not repeated. Limits, fixtures and schemas are unchanged.

**Visual verdict.** C6, R3, C4 and R4 were compared at full size with the BF16 images. Composition is the same and
so are the failures: the word on no door (C6), riders head-on (R3), writing on books (C4), no eye-level view (R4).
R2 also fails in BF16 because one hand is cropped. These are model errors. Arithmetic precision does not fix them.

**Required before N6.** The serving limit of 240 rendered tokens is too short for a model that expects full scene
descriptions. Measure longer prompts and raise it.

**Open for a decision.** FP32 arithmetic with accelerated products also passed all 260 comparisons, at 3.69 instead
of 8.21 s per step and at most 0.33 of a limit. Its images have not been compared visually.

## Independent review of the prompt limit

Claude reviewed `20369d8` and `6d01a59` on 2026-12-20 and accepts the 8,192-token limit. Measurements and
regression results are Codex's runs on the reference Mac. The bakery pair was compared at full size: the flamingo appears only
with the last sentence. It sits on the counter instead of standing. At 8,192 tokens the balloon is
visible but smaller than asked, and other details are missing. Long prompts take effect, without a promise that
every detail is followed.
