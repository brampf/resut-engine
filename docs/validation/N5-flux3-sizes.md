# N5 · FLUX 3 Image Klein image sizes

20 December 2026 · Partial hardware qualification following N4 review
`5e83461`. The current ceiling is **1,572,864 pixels** with sides of
256 to 1536 in multiples of 16. The target of 4,194,304 pixels and
2560 per side is still open. See [ADR 0030](../adr/0030-flux3-sizes.md).

## Method

M5 Pro, 64 GiB, Standard release, default 48 GiB budget. Use the same
verified conversion, FP32 arithmetic and TF32 policy as
[N4](N4-flux3-inference.md#served-fp32-profile). Each row uses a fresh
private foreground daemon, one public CLI generation at seed 42, 16
steps, no guidance, and artifact export. R3 and C6 are unmodified N0
prompts. R3 pads to 160 slots, C6 to 240. The run duration includes
cold load and excludes CLI startup and export. Step is the mean of 16
denoising intervals. Physical is daemon lifetime peak footprint, not
resident set size.

The 1024² baseline used the accepted `20369d8` executable. The other
three rows used a local measurement build with the target range and
area, regular admission, and MLX high-water readings at existing
evaluation boundaries. No new evaluation or arithmetic operations
were added to the model. The checked-in changes omit the diagnostic
logging and narrow the bounds after the stop. The same per-job plan
applies at all four sizes.

Predictions were logged before requesting the lock. Start with N4
at 240 slots, then use measured image area, the step times at nearby
sizes and an allowance for increasing attention cost. The requested
order starts with the square baseline, then the smaller 720p case,
and increases from there. Memory is GiB and time is seconds.

| Size | Scene | Forecast MLX / physical / run | MLX | Physical | Plan | Load | Step | Decode | Run |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024×1024 | C6 | 19.40 / 19.90 / 146 | 19.424 | 19.833 | 33.504 | 5.41 | 8.64 | 2.58 | 148.7 |
| 1280×720 | R3 | 19.30 / 19.80 / 129 | 19.172 | 19.631 | 32.981 | 5.76 | 7.36 | 2.28 | 128.3 |
| 1344×768 | C6 | 19.45 / 19.95 / 147 | 19.308 | 19.756 | 33.442 | 5.74 | 8.48 | 2.51 | 146.5 |
| 1536×1024 | R3 | 20.05 / 20.60 / 231 | 19.846 | 20.234 | 35.465 | 5.74 | 13.84 | 3.89 | 233.5 |
| 1920×1088 | C6 | 20.65 / 21.20 / 340 | — | — | — | — | — | — | stopped before launch |

## Visual inspection

I inspected each exported PNG. One scene per size is a check for
visible failure modes, not a population estimate.

| Size | Observation |
| --- | --- |
| 1024×1024 | Two distinct adults, two stools, cat, bicycle and clean verticals. The gold lettering appears suspended in the open doorway. The baseline C6 bytes match N4. |
| 1280×720 | Two full cyclists, four round wheels, wet reflections and a continuous apartment facade. Riders approach one another almost wheel to wheel. The feet and pedals overlap, making contact hard to verify. |
| 1344×768 | Two distinct full figures and a sharp shop front out to the edges. Readable lettering, cat and two stools. The clock is cropped and the door appears closed behind the bicycle. |
| 1536×1024 | Two complete riders, recognizable hands on the bars, coherent wheels, puddles and straight building edges. The composition still suggests a collision rather than a passing maneuver. |

No obvious duplicated people, extra limbs, stretched edge regions,
repeated image strips, seams or progressive edge noise in these
samples. Prompt errors also occur at the baseline. The provisional
limit reflects where measurement stopped. Image quality at higher
resolutions is unknown.

## Admission

Retain the N4 charge. The conversion is 17,192,561,420 bytes, with a
384 MiB allocator cache and activation allowance of
`13 GiB + 4096 × width × height + 524288 × padded_tokens` bytes.
The [P4 margin method](P4-qhd.md#how-the-allowance-was-chosen) uses
the larger high-water mark less only 9,756,494,848 bytes of nonmapped
transformer payload, as in N4. The rest of the widened copy, mappings,
cache and process overhead count against the allowance. Margin is
allowance divided by this rise, minus one. The minimum is 10%.

| Size | Larger rise, GiB | Allowance, GiB | Margin |
| --- | ---: | ---: | ---: |
| 1024×1024 | 10.747 | 17.117 | 59.3% |
| 1280×720 | 10.545 | 16.594 | 57.4% |
| 1344×768 | 10.670 | 17.055 | 59.8% |
| 1536×1024 | 11.148 | 19.078 | 71.1% |

At equal prompt extent from 1280×720 to 1536×1024, the larger
high-water mark rose by about 994 bytes per extra pixel. Keeping
4 KiB per pixel covers the sampled variation and preserves the
earlier small-image margins. The denoising peak persisted through
the decoder in the three instrumented requests. Decode took under
four seconds. No evidence warranted changing attention or the decoder.

N4 measured the 8,192-slot prompt at 1024² and found 288 KiB physical
growth per additional padded slot between sweep endpoints. Retain
512 KiB per slot. The 1536×1024 plan at 8,192 slots is 39.387 GiB,
leaving 8.613 GiB at the default budget. That combination has not
been rendered. The running daemon additionally accounts for starting
residency, evictions and any smaller configured budget. The maximum
aligned square by area is 1248². The next multiple, 1264², exceeds
the cap even with a short prompt.

## Safety stop and remaining checks

The single idle baseline was 1,366,163,456 bytes of swap. Pressure
remained at level 1, thermals nominal and swap no higher than baseline
through the four generations. All observed MLX peaks were below plan.
After waiting 42 min 42 s for the next lock, the guard read
3,019,964,416 bytes of swap, up 1,577.19 MiB against a 128 MiB stop
threshold. It returned 99 before launching the 1920×1088 process.
The increase occurred between N5 runs. No new baseline was taken.
Lock time was 660.047 s of 7,200 s, excluding time waiting.

Pending explicit permission to resume after that stop, repeat
1920×1088, then try 1440×2560, 2560×1440 and 2048² in order using
a measurement build with the target limits and normal admission.
Predict each next peak and duration before launching. Use R1 for
the portrait, compare R3 or C6 at landscape and C3 at the square.
Check the maximum prompt together with a large image. Run the Metal
workspace, public switching and fresh FLUX.2 and Z-Image identity
checks on the candidate. Keep larger bounds out of discovery until
memory and visual checks support them. No N5 replay of the 260 frozen
comparisons was performed. The arithmetic and model memory path are
unchanged.

## Interim verification

The bounded candidate is `ea3b1cc`. Formatting and Clippy with warnings
denied passed for the workspace with default and no default features,
both with and without all targets. The headless workspace passed 102
tests, counting the precision startup child once, with 26 ignored.
Both schema exports matched all 22 tracked schemas. The Standard
release build was clean. The 27 Metal-linked test executables were
compiled only. No GPU work followed the stop.

The profile test checks the full grid of 6,561 aligned pairs, of
which 5,949 fit the area cap. CLI tests cover overlong sides, alignment,
the area error and a formerly unsupported valid pair before missing-store
refusal. The runtime tests check both advertised square fields with a
synthetic conversion at default budget and immediately around the
1200² threshold. A separate planner test charges the real conversion
byte count and maximum area, compares 8,192 with 8,160 padded slots
and checks refusal one byte below the maximum plan.

Use the [N4 build and test commands](N4-flux3-inference.md#verification-and-reproduction-at-the-original-candidate)
for the corresponding tiers. Wait for the shared device to be idle
before compilation and keep compilation outside the GPU lock.
Reproduce generations with the saved request files, `resut generate
--request` and `resut artifact export` under the lock and guard. The
private N5 evidence retains the pre-launch forecasts, wait and lock
ledgers, request and result JSON, footprint logs and PNGs.
