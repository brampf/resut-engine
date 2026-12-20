# N5 · FLUX 3 Image Klein image sizes

20 December 2026 · Candidate `1e5c078` after N4 review `5e83461`.
Use **256 to 2560 on each side in multiples of 16**, up to
**4,194,304 pixels**. Revision 1 already describes this domain.
[ADR 0030](../adr/0030-flux3-sizes.md) replaces the seven-pair
restriction. No change to inference arithmetic or tensor lifetimes.

## Method and observations

M5 Pro, 64 GiB, Standard release, default 48 GiB budget. Use the same
verified conversion, FP32 arithmetic and TF32 policy as
[N4](N4-flux3-inference.md#served-fp32-profile). Each row used a fresh
private foreground daemon, one public CLI generation at seed 42, 16
steps, no guidance, and artifact export. R3, C6, R1 and C3 are the
unmodified N0 prompts. The last row uses the N4 harbor scene, including
the final sentence. The run duration includes cold load and excludes
CLI startup and export. Step is the mean of 16 denoising intervals.
Physical is daemon lifetime peak footprint. All memory figures are
GiB. Times are seconds.

The baseline used the accepted `20369d8` executable. The other seven
short requests used a local measurement build with the target range,
regular admission and MLX high-water readings at existing evaluation
boundaries. It added no evaluation or arithmetic operations. The
short-request probe reserved 4 KiB per pixel. The final column of
plans reprices those requests at 3.5 KiB. The maximum-length run used
the clean candidate and the final admission rule directly.

We logged forecasts before requesting the lock. The initial forecast
used the N4 measurement at 240 slots. For each subsequent run we used
area, step times at nearby sizes and an allowance for increasing
attention cost. The portrait exceeded its memory forecast when the
final upsampler ran. We used that peak to predict landscape, then
scaled by area for the square. For the maximum prompt we accounted
for the longer text stage and the increase from 16,544 to 24,576
joint slots. The decoder shape stayed fixed.

| Size | Scene | Padded slots | Forecast MLX / physical / run | MLX | Physical | Probe plan | Final plan | Load | Step | Decode | Run |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024×1024 | C6 | 240 | 19.40 / 19.90 / 146 | 19.424 | 19.833 | 33.504 | 33.004 | 5.41 | 8.64 | 2.58 | 148.7 |
| 1280×720 | R3 | 160 | 19.30 / 19.80 / 129 | 19.172 | 19.631 | 32.981 | 32.541 | 5.76 | 7.37 | 2.28 | 128.3 |
| 1344×768 | C6 | 240 | 19.45 / 19.95 / 147 | 19.308 | 19.756 | 33.442 | 32.949 | 5.74 | 8.48 | 2.51 | 146.5 |
| 1536×1024 | R3 | 160 | 20.05 / 20.60 / 231 | 19.846 | 20.234 | 35.465 | 34.715 | 5.74 | 13.84 | 3.89 | 233.5 |
| 1920×1088 | C6 | 240 | 20.65 / 21.20 / 340 | 20.400 | 20.760 | 37.473 | 36.477 | 5.66 | 18.53 | 5.16 | 309.4 |
| 1440×2560 | R1 | 160 | 22.10 / 22.70 / 660 | 26.259 | 28.191 | 43.527 | 41.770 | 5.61 | 40.69 | 9.80 | 668.5 |
| 2560×1440 | R3 | 160 | 26.50 / 28.60 / 675 | 26.259 | 27.849 | 43.527 | 41.770 | 5.52 | 40.63 | 9.84 | 667.5 |
| 2048×2048 | C3 | 160 | 30.20 / 32.40 / 805 | 29.906 | 31.570 | 45.465 | 43.465 | 5.64 | 49.13 | 11.32 | 805.1 |
| 2048×2048 | Harbor | 8192 | 30.00 / 32.60 / 1510 | 29.906 | 32.144 | — | 47.387 | 5.96 | 86.51 | 11.37 | 1421.3 |

## Visual inspection

I inspected the exported scenes, including full-resolution details
from the larger images. Each short-prompt row represents one seed and
one scene. These checks can find visible failures but cannot establish
a success rate across the grid.

| Size | Observation |
| --- | --- |
| 1024×1024 | Two distinct adults, two stools, cat, bicycle and clean verticals. The gold lettering appears suspended in the open doorway. The baseline C6 bytes match N4. |
| 1280×720 | Two full cyclists, four round wheels, wet reflections and a continuous apartment facade. Riders approach one another almost wheel to wheel. The feet and pedals overlap, making contact hard to verify. |
| 1344×768 | Two distinct full figures and a sharp shop front out to the edges. Readable lettering, cat and two stools. The clock is cropped and the door appears closed behind the bicycle. |
| 1536×1024 | Two complete riders, recognizable hands on the bars, coherent wheels, puddles and straight building edges. The riders still appear headed for a collision. |
| 1920×1088 | Two complete figures, distinct bell and umbrella, readable lettering on the open door, one white bicycle partly occluded by the doorway. The cat is in front of the left stool. Straight brick and timber edges. |
| 1440×2560 | One face turned toward the window with coherent eyes, ear, fine hair, wrinkles and cloth texture. The kitchen and kettle are defocused as requested. No visible bottom-edge breakup. |
| 2560×1440 | Two complete riders, four round wheels, wet reflections and continuous building lines out to the sides. As at lower resolutions, the riders seem on a collision course. Hand overlap and pedal mechanics are hard to verify. |
| 2048×2048 | One blue pitcher with a continuous handle and spout, exactly three lemons to its right. Detailed peel, consistent rim and cast shadows, clean edges around the foreground fruit. |
| 2048×2048, full prompt | The red balloon and small basket from the last sentence are centered high over the harbor. Lighthouse, market, sailboats and breakfast table are visible. I cannot identify the train or viaduct. Some distant figures are indistinct and a figure lies on the quay away from the edge. |

I saw no new duplicated subjects, obvious extra limbs, stretched
borders, repeated strips, seams or progressive edge noise at the
larger sizes. In particular the cycling composition issue is already
visible at 720p. There is no observed quality threshold below the
tested maximum. Extreme aspect ratios and other prompts remain
unsampled.

## Admission

Let A be the area and T the prompt length padded as in
[ADR 0029](../adr/0029-flux3-prompt-length.md). Add the full
17,192,561,420-byte conversion, 384 MiB cache and the allowance
`13 GiB + 3584 × A + 524288 × T` in bytes. At both maxima the
solo plan is **50,881,211,148 bytes**, leaving 0.613 GiB under 48 GiB.
At the original 4 KiB rate the same request would need 49.387 GiB.
Changing the reservation does not shrink any allocation. The daemon
also checks starting residency and eviction. Discovery reserves the
maximum T for the square bound. Submission uses the actual padded T.

**Text and denoising.** N4 measured 288 KiB of physical growth per
extra slot between sweep endpoints at 1024². Keep 512 KiB per slot.
At 160 slots the MLX peak through denoising rose from 19.172 GiB at
1280×720 to 22.370 GiB at 2048², about 1,049 bytes per added pixel.
No long-sequence change to attention was needed. At sizes through
1920×1088 the high-water mark persisted through decode. For these
requests the [P4 margin](P4-qhd.md#how-the-allowance-was-chosen)
uses the larger of MLX and physical peaks less 9,756,494,848 bytes,
half the nonmapped transformer payload as in N4. Divide the allowance
by that rise and subtract one. This counts the rest of the widened
copy, mappings, cache and host overhead. The minimum required is 10%.
The five margins are 54.6%, 53.2%, 55.2%, 64.4% and 72.1%.

**Decode.** At both QHD orientations the cumulative MLX peak was
21.867 GiB after denoising and through the first twelve decoder
checkpoints. It rose to 26.259 GiB at the convolution that upsamples
to full resolution. At 2048² it rose from 22.370 to 29.906 GiB at
the same boundary. This localizes the change to the repeat and
convolution interval. Attention ran earlier. Decode took under 12 s
for these scenes. Neither the timing nor the memory measurements
justify changing model operations.

The transformer is gone before decode. Compare with the **entire**
physical or MLX peak, whichever is larger, including weights, cache
and process overhead. The largest short-scene cost at these three
sizes is about 8,211 bytes per pixel. Round up to 10 KiB per pixel
and add 2 GiB for shape and allocation variation. This independent
large-decoder check gives 37.156 GiB at QHD and 42 GiB at 2048²,
with 31.8%, 33.4% and 33.0% margin respectively. At the area cap
the full conversion and fixed term already reserve 29.012 GiB.
Covering 42 GiB requires another 12.988 GiB. Rounding the image
rate up to half-KiB increments gives 3.5 KiB per pixel. This covers
the decoder bound over the entire range because the gap is smallest
at maximum area. Even excluding both text and cache, the resulting
43.012 GiB at 2048² exceeds the full short-scene footprint by 36.2%.
No released weight payload was subtracted to obtain this margin.

**Both limits together.** The clean candidate advertised 2048 as the
admissible square and 8,192 rendered tokens. Its public request used
the exact N4 prompt and seed. The text stage took 19.52 s. The MLX
peak matched the short square and the lifetime footprint increased
by 0.574 GiB. Even the independent 42 GiB decoder check leaves 30.7%
margin against this entire request. The 1,421.3 s elapsed run fits
the 1,800 s job deadline on the test machine. This leaves less time
for contention than the shorter requests.

## Safety and verification

The first idle swap reading was 1,366,163,456 bytes. The first four
requests used 660.047 s under the lock. After waiting 42 min 42 s
for the next lock the guard saw 3,019,964,416 bytes, up 1,577.19 MiB,
and stopped before launching 1920×1088. The coordinator attributed
the change to a separate Qwen comparison that finished during the
interruption and authorized one fresh idle baseline. The new reading
was 2,902,458,368 bytes. No subsequent reset was made. Both phases
used the same 128 MiB growth threshold, normal pressure only, stop
at serious thermal state and no MLX peak above the admitted plan.
Waiting and compilation are excluded from GPU time. Compilation ran
outside the shared lock. The resumed runs used 4,781.674 s of the
authorized 6,480 s. Total N5 use was **5,441.721 s of 7,200 s**
(90 min 41.721 s). All resumed guard records show normal pressure,
nominal thermals and swap no higher than the fresh baseline.

The interim bound at `ea3b1cc` stopped at 1536×1024. The following
checks used the final candidate `1e5c078`.

- Formatting, Clippy with warnings denied in all four combinations
  of default or no default features and default or all targets, the
  headless workspace and all 27 Metal-linked test executables passed.
  Each workspace run passed 102 tests with 26 ignored, counting the
  precision startup child once. Both exports matched the 22 tracked
  schemas. The Standard release build reported a clean source tree.
- The profile test checks all 21,025 aligned pairs. Exactly 19,069
  satisfy the cap. Public CLI tests exercise both orientations, area,
  alignment, out-of-range sides, refusal messages and missing models.
  Discovery tests check both advertised square fields around the
  1200² threshold. The planner admits the real conversion and both
  maxima at the exact cost. One byte less refuses 8,192 slots but
  admits 8,160, which cost 16 MiB less.
- Public switching used a private copy-on-write store and the default
  budget. The sequence was the 1,003-token FLUX 3 bakery, FLUX.2,
  Z-Image, then the same bakery, all at 256². The bakery PNGs were
  identical. Z-Image evicted both earlier handles. Returning to FLUX 3
  evicted Z-Image. All reported peaks fit their plans. The active
  1024² cancellation and pre-load 8,193-token refusal also passed.
- Fresh public CLI BF16 R2 generations at 256², seed 42, matched the
  N4 FLUX.2 and Z-Image PNGs byte for byte. SHA-256 prefixes are
  `f2950405a0135c82` and `5365cca2c668a108`.
- C6 and R3 at 1024² on the clean candidate matched the N4 FP32
  PNGs byte for byte (`0f59328de3e87355` and `0eb66e494ac891f5`).
  All 260 frozen trajectory comparisons passed. Those 260 metric lines
  and all 240 isolated measurements matched the accepted N4 replay at
  printed precision. The process lifetime footprint was 20.839 GiB.
  Charging that peak to every case leaves a minimum 12.81% P4 margin
  at 256². Teacher-forced limits remain proposals.

| Case | Comparisons | Worst stage | Metric | Ratio to frozen limit |
| --- | ---: | --- | --- | ---: |
| Pear | 65 | denoiser_15 | max_absolute | 0.00065595 |
| Boat | 65 | denoiser_08 | max_absolute | 0.00078172 |
| Pitcher | 65 | final_image | max_absolute | 0.00044355 |
| Repairs | 65 | final_image | max_absolute | 0.00113667 |

Use the [N4 build and test commands](N4-flux3-inference.md#verification-and-reproduction-at-the-original-candidate)
for the corresponding tiers. Prepare binaries with Cargo before taking
the device lock. Run hardware checks under `lockf -k "$RESUT_GPU_LOCK"`
with the guard and private roots. For each scene use the saved request
with `resut generate --request` and `resut artifact export`. The private
N5 evidence retains forecasts, lock and wait ledgers, request and result
JSON, footprint logs, identity comparisons and PNGs. The model store,
reference captures, frozen limits and earlier galleries are unchanged.

## Independent review

Claude reviewed `1e5c078` and `886cf32` on 2026-12-20 and accepts the sizes. No blocking defect was found. The decoder
bound is checked by a test at the largest sizes, and every aligned pair is checked against the advertised area.
Measurements and regression results are Codex's runs on the reference Mac and were not repeated.

**Visual verdict.** The five images above 1536×1024 show no stretching, repeated parts or damaged edges. The shop at 1920×1088
and the pitcher at 2048² meet their prompts. The cyclists at 2560×1440 ride head-on like at smaller sizes. The portrait at
1440×2560 is convincing at reduced view. The 8,192-token harbor keeps the balloon and loses other requested objects.
One seed per size does not prove general quality.
