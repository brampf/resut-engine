# P4 · QHD under the default budget

19 December 2026 · M5 Pro, 64 GiB, macOS 27.3, Xcode 27.3, Rust 1.99.1,
MLX 0.32.2, mlx-rs 0.34.0. Standard release candidate `a89106a` includes
the shared decoder change `bdbcfc1`. Seed 42, BF16, four Klein steps
and nine Z-Image steps throughout the CLI comparisons. Both models used
the same pinned conversions as P2. Times are seconds, memory is GiB.

## Regression against P2 R0

All eight PNGs matched the retained files byte for byte. All lifetime
footprints were within the +0.2 GiB ceiling. **Only Klein met the
1920×1088 warm time criterion on the initial run.** Its blocking CLI time fell 1.06%.
Z-Image rose 4.91% against a +2% ceiling of 67.453 s. Of the 3.248 s
increase, denoising accounted for 3.064 s (61.958 → 65.022) and decode
for 0.171 s. The waits are in decode. A single warm sample cannot
establish why denoising took longer.

Each row compares a fresh daemon's cold job or its first cache hit with
P2's cold job or median of three hits. Pairs are P2 → P4. MLX includes
cold load. Physical footprint is the daemon's lifetime high-water mark
at CLI return.

| Model | Size | State | MLX peak | Footprint | Decode | CLI |
|---|---|---|---:|---:|---:|---:|
| Klein | 512² | Cold | 15.334 → 14.821 | 9.105 → 8.857 | 0.483 → 0.482 | 13.947 → 15.029 |
| Klein | 512² | Warm | 15.334 → 14.821 | 9.107 → 8.879 | 0.484 → 0.482 | 3.063 → 3.181 |
| Z-Image | 512² | Cold | 21.074 → 20.560 | 20.524 → 20.393 | 0.511 → 0.444 | 26.405 → 26.991 |
| Z-Image | 512² | Warm | 21.074 → 20.560 | 20.674 → 20.396 | 0.506 → 0.422 | 7.372 → 7.288 |
| Klein | 1920×1088 | Cold | 30.343 → 21.978 | 16.888 → 16.889 | 3.587 → 3.681 | 34.635 → 34.381 |
| Klein | 1920×1088 | Warm | 30.343 → 21.978 | 16.901 → 16.894 | 3.561 → 3.724 | 23.998 → 23.743 |
| Z-Image | 1920×1088 | Cold | 36.080 → 27.715 | 28.436 → 28.427 | 3.709 → 3.964 | 86.683 → 91.821 |
| Z-Image | 1920×1088 | Warm | 36.080 → 27.715 | 28.450 → 28.431 | 3.736 → 3.907 | 66.130 → 69.378 |

A diagnostic retry used one fresh daemon after all suites because
the four Z-Image comparisons at the smaller area took 66.010–66.536 s.
Cold and warm pear times were 85.109 and 65.747 s (-0.58% warm vs P2),
with decode 3.751 and 3.636 s. Warm denoising took 61.663 s.
Both PNGs matched R0, with MLX peak 27.715 GiB and lifetime
footprints 28.436 and 28.443 GiB. The first result remains the timing gate observation.

## How the allowance was chosen

The [P3 E replay](P3-decoder-peak.md#physical-footprint-experiment)
at 2,088,960 pixels measured up to 8.945 GiB active including decoder
weights and 9.449 GiB physical rise. The larger value is about 4,857
bytes per pixel. Before testing, we reserved 40% extra for shape and
allocation variation and rounded up to whole KiB, giving **7,168 bytes
per pixel**. Keep the 1 GiB plus 5 MiB Klein or 2 GiB Z-Image reserve.
Add the file lengths and 384 MiB allocator cache separately. U8 and U4
keep 10,000 bytes per pixel and their previous fixed reserves.

Two full BF16 score planes at VAE attention would use
`4 × (area / 64)²` bytes, 12.36 GiB at QHD and 16 GiB at 2048².
That term alone costs at most 4,096 bytes per pixel within the area
cap. Attention and full-resolution residuals run at different times.
P2 measured at most 0.12 GiB for text and 2.15 GiB for denoising above
resident allocations at 1920×1088. P4 uses the high-water mark over
all stages, including text, every step, decode and output, plus the
cold load and starting residency. This bounds each stage without
inserting instrumentation between operations.

For each measured CLI size the table uses the largest high-water mark
across cold and warm runs, prompts and orientations. Non-weight MLX is
peak less tensor payload (14,078,506,566 or 20,251,977,862 bytes), so
even the mapping prefixes count as overhead. Margin is allowance divided
by that increment, minus one. For physical rise we subtract only
non-file-backed payload, excluding Klein's 6,228,176,384 mapped text
bytes. This counts host overhead, allocator cache and command buffers
in the rise. The 1920 comparisons following QHD have an inherited
lifetime maximum. For these we use the sampled job peak and show the
fresh-daemon regression separately above. Sampling may miss brief spikes.

| Model | Size | Non-weight MLX | Physical rise | Allowance | Margin | Plan |
|---|---|---:|---:|---:|---:|---:|
| Klein | 512² | 1.709 | 1.568 | 2.755 | 61.2% | 16.242 |
| Klein | 1920×1088 | 8.866 | 9.583 | 14.950 | 68.6% | 28.437 |
| Klein | QHD | 15.625 | 15.877 | 25.614 | 63.9% | 39.101 |
| Z-Image | 512² | 1.699 | 1.535 | 3.750 | 120.7% | 22.986 |
| Z-Image | 1920×1088 | 8.854 | 9.604 | 15.945 | 80.1% | 35.182 |
| Z-Image | QHD | 15.611 | 15.870 | 26.609 | 70.5% | 45.846 |

At QHD the largest increment was about 4,551 bytes per pixel active
and 4,625 physical. At 512² it was roughly 7,000 active before the
fixed allowance. We retained the provisional coefficient. The fixed reserve
matters most at small sizes, and the smallest observed CLI margin
exceeds the required 10%. The new envelope applies to this schedule
only. The old unfenced decoder exceeded it.

### Residency checks in the public daemon fixture

- At 256² the solo Klein cold peak was 13.571 GiB. Retaining both models
  gave peaks of 32.425 GiB for Z-Image cold and warm and 32.432 for
  Klein warm. Non-weight MLX was at most 0.460 GiB. Lifetime footprint
  reached 8.199 solo and 27.090 combined, at most 0.919 GiB over the
  respective non-mapped payloads. The allowances are 1.442 and 2.438.
- At 1536², warm Klein began with both models resident. The 31.975 GiB
  peak equals the measured combined starting allocation, 2,376,128 bytes
  above the two tensor payloads. The 32.348 GiB plan is set by starting
  weights plus cache. Z-Image was evicted before inference. The sampled
  post-eviction footprint reached 16.407 GiB (9.096 above unmapped
  Klein weights). The prior lifetime high hides the separate physical
  maximum, just as the starting allocation hides the MLX generation
  peak. We cannot report a separate measured inference margin here.
  The same decoder took 9.990 GiB above weights on Z-Image at this
  size. Even the larger Klein QHD increment of 15.625 GiB scaled by
  area gives 10.000 GiB at 1536², against 16.755 GiB reserved.
- Cold Z-Image at 1536² reached 28.851 GiB MLX and 29.706 GiB lifetime
  footprint after the switch. The 17.750 GiB allowance covers both the
  9.990 GiB non-weight peak (+77.7%) and 10.845 GiB physical rise.
  The full plan was 36.986 GiB.

The public fixture uses an explicit 48 GiB to exercise dual residency.
It leaves the solo budget unchanged. The ordinary CLI jobs used the
48 GiB solo and 32 GiB combined defaults without overrides.

## QHD pear, 2560×1440

Each model produced three byte-identical PNGs. Warm means were 48.978 s
for Klein and 140.905 s for Z-Image. All three MLX peaks were 28.737 GiB
for Klein or 34.472 GiB for Z-Image. The plans were 39.101 and 45.846 GiB,
respectively, leaving 8.899 and 2.154 GiB of the 48 GiB default unreserved.
Lifetime footprint includes all earlier jobs in the same daemon.

| Model | Job | Queue | Load | Text | Denoise | Decode | Pixels | PNG | Run | CLI | Footprint |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Klein | Cold | 0.0005 | 11.520 | 0.468 | 39.282 | 6.993 | 0.018 | 0.346 | 58.675 | 58.703 | 23.168 |
| Klein | Warm 1 | 0.0004 | — | 0.223 | 41.911 | 6.988 | 0.018 | 0.348 | 49.507 | 49.533 | 23.173 |
| Klein | Warm 2 | 0.0004 | — | 0.196 | 40.804 | 7.018 | 0.017 | 0.348 | 48.401 | 48.424 | 23.179 |
| Z-Image | Cold | 0.0006 | 19.528 | 0.237 | 138.530 | 6.794 | 0.017 | 0.411 | 165.563 | 165.595 | 34.716 |
| Z-Image | Warm 1 | 0.0004 | — | 0.239 | 135.884 | 6.844 | 0.017 | 0.411 | 143.412 | 143.436 | 34.720 |
| Z-Image | Warm 2 | 0.0004 | — | 0.224 | 130.799 | 6.883 | 0.013 | 0.413 | 138.348 | 138.375 | 34.731 |

| Model | Job | Completed denoising steps including scheduler, in order (s) |
|---|---|---|
| Klein | Cold | 9.743, 9.698, 9.847, 9.994 |
| Klein | Warm 1 | 10.202, 10.603, 10.598, 10.507 |
| Klein | Warm 2 | 10.059, 10.267, 10.332, 10.147 |
| Z-Image | Cold | 15.228, 15.414, 15.649, 15.321, 14.783, 15.552, 15.505, 15.479, 15.599 |
| Z-Image | Warm 1 | 15.689, 15.745, 15.620, 14.778, 15.168, 15.033, 14.724, 14.584, 14.541 |
| Z-Image | Warm 2 | 14.328, 14.617, 14.514, 14.540, 14.543, 14.677, 14.527, 14.529, 14.522 |

Klein PNG SHA-256 `0678ef7bfc20ec3453c98a8123d65a05b399d79ce3afc0242f5679b29dd22c5d`.

Z-Image PNG SHA-256 `9647074c1f9ed16929c63045447148260a17bd40a8fe71f3b11cba178711ab53`.

## Image observations

Each comparison uses the same prompt and seed at the two sizes. The
aspect ratios differ slightly because 1080 is off the grid. Different
shapes also change the noise layout. These are visual observations
from individual samples.

The first valley per model was cold. Other jobs in that daemon were
warm. The portrait uses 1440×2560 and 1088×1920, all other pairs
2560×1440 and 1920×1088. Times below are blocking CLI seconds.

| Prompt | Klein QHD | Klein smaller | Z-Image QHD | Z-Image smaller |
|---|---:|---:|---:|---:|
| Valley | 57.453 | 23.600 | 167.389 | 66.536 |
| Bench | 49.359 | 24.288 | 143.825 | 66.010 |
| Coffee | 48.054 | 23.534 | 144.131 | 66.187 |
| Fisherman | 48.120 | 23.639 | 144.299 | 66.204 |

### Klein

- The QHD pear has one stem, a dimpled green skin and a continuous
  white plate. In both valleys the red roofs and narrow conifers recur
  in clusters. The QHD river disappears behind the near slope, while
  the smaller image shows a longer bend. I saw no repeated whole valley.
- Both benches have plausible window light and wood shavings, with
  repeated tape cases and malformed tools. At QHD, saw teeth extend
  from a wrench head and the tape markings are garbled. At 1920 the
  central hammer merges with a saw blade.
- The QHD sign reads “RESUT COFFEE” with an extra broken “COFF…” line.
  The smaller sign appears to say “RESSUT COFFEE”. People in dark
  jackets recur. Hands and bicycle details overlap on the QHD right
  side. A hood obscures nearly all of one smaller figure's head.
- Both portraits show a single adult from cap to shoes. The QHD rods
  enter from both sides with an unclear grip and a reel between the
  legs. Fingers are short and crowded. The comparison has cuffs at
  the wrists despite short sleeves and no obvious fishing tackle.

### Z-Image

- A single yellow-green pear sits left of center. The QHD valley
  shows one main river bend and clusters of similar buildings. The
  brush is mottled, with faint grid-like structures at the upper right.
  The smaller valley has a more distinct central bridge and more open
  sky. I did not see the same grid there.
- Both benches are orderly for the clutter prompt. Hammer, pliers,
  saw and tape are distinct at QHD, but one wrench tapers to a point
  and some tool markings are unreadable. The smaller bench repeats
  nearly identical pliers and has two hammers.
- The large QHD sign says only “COFFEE”. Four pedestrians walk away
  together with similar strides and bags. The smaller sign reads
  “RESUT COFFEE” above a busier street.
- Neither portrait includes the full head. QHD starts at the torso
  and the smaller crop at the chin. Shoes, two legs and two arms
  are visible, with some fingers hard to separate. Neither subject
  has clear fishing equipment in hand.

I saw no obvious tile seams or broad tonal bands in the paired views.
Repeated fine textures were most noticeable on the slopes, in small
lettering and around tool edges.

### Independent review

Claude reviewed all five prompts per model at both sizes on 19 December 2026.

- **Klein QHD is accepted.** The images stay coherent across the frame.
  Malformed tools, stray lettering and unclear fishing gear also occur
  at the smaller size.
- **Z-Image QHD has a known quality limitation.** In all five prompts
  the image deteriorates towards the far edge: the right side in
  landscape and the bottom in portrait. The valley has malformed
  buildings and a faint grid, the bench and street have garbled objects,
  the portrait has an unidentifiable object at the bottom and the pear
  has a smudge at the lower right. The 1920×1088 and 1088×1920 images do
  not show this pattern.

The [reference comparison](#reference-comparison-at-qhd) found the same
defects in the original implementation. The evidence is one seed per prompt.

The user decided on 19 December 2026 to offer QHD for both models with
this limitation documented.

### Reference comparison at QHD

Research run R4 on 19 December 2026 generated the same images with
Diffusers 0.43.0 and PyTorch 2.15.0 on MPS, from the original BF16-cast
weights with the same prompts, nine-step schedule and seeded noise. Each
PNG was compared with the retained Engine PNG at full size. MAE is in
0–255 channel levels.

| Image | PSNR (dB) | MAE |
|---|---:|---:|
| Valley, 1920×1088 (control) | 34.50 | 2.13 |
| Valley, 2560×1440 | 36.12 | 2.01 |
| Pear, 2560×1440 | 42.97 | 1.05 |
| Bench, 2560×1440 | 25.18 | 5.74 |
| Fisherman, 1440×2560 | 23.01 | 7.82 |
| Coffee, 2560×1440 | 20.55 | 11.93 |

**The edge deterioration is a model limitation at this operating point.**
The reference shows the same grid and malformed buildings in the valley,
the same object at the bottom of the portrait and the same smudge by the
pear. Its bench also has malformed tools on the right, with different
shapes. The coffee scenes differ in pedestrians and small signs but share
the odd window on the right. Across all pairs, the difference between the
implementations does not consistently grow towards the far edge. Only the
bench shows such a trend.

This covers one seed and one machine. It does not identify the mechanism
inside the model or exclude unrelated Engine defects. Claude recomputed
the table from the PNGs and reviewed the pairs.

## Interface and test changes

The optional positive `max_image_area` is measured in pixels. Both models
advertise 4,194,304. This limits rectangles independently of memory
and limits square discovery even with a large budget. The product is
checked after the individual dimensions and before the availability
check, pressure wait, queue or worker. An oversized pair gets
`invalid_input` on `/height` with the product limit in the message.

A Draft 2020-12 validator loaded with the pre-P4 revision 1 schema accepted
the minimal and installed-precisions cases and rejected the new case
as an additional property. The new schema and Serde accept both forms
and reject zero. This is the [prepublication exception](../adr/0004-compatibility.md#p4-pixel-limit-before-first-publication).
A tolerant reader can ignore the extra key. A strict pre-P4 client can
also fail while decoding the server hello, so update clients built on
closed schemas with the daemon.

Read-only Studio inspection found synthesized Swift Codable decoding
with snake-case key conversion. It ignores the new key. The live model's
dimension ranges allow typed QHD. Presets stop at 1920×1088 and its
transpose for these aspect ratios. Studio uses the selected precision's
admissible square area as a warning, so it cannot explain a separate
hard area refusal. Its opt-in real-Engine test assumes a square below
2048 and a 2048² memory refusal. Those assumptions no longer hold for
Klein at 48 GiB. No Studio files or tests changed.

Changed existing expectations in the daemon tests only:

- Lifecycle invalid sides 2064 → 2576 on each axis, the first aligned
  value past 2560.
- The separate Klein-only fixture sets and expects a 42 GiB limit for
  its 2048² refusal. The new solo plan is 42.492 GiB, below the prior
  48 GiB threshold. This opt-in test was compiled only.
- Two-model advertised width and matching height maximum 2048 → 2560.
  Admissible squares 1888 → 2048 for Klein (area) and 1680 → 2000 for
  Z-Image (memory). The latter's first aligned refusal moves from
  1696² to 2016². The fixture retains both 1536² jobs, explicit 48 GiB
  dual ceiling, state checks and PNG hashes.

The new CPU cases cover both axes, the step, inclusive area and excess
area before model availability, empty queue after refusals, both QHD
orientations, exact and one-byte-short budgets and unchanged packed
rates. No reference fixtures, tolerances, pressure policy, residency
rules, seed mapping, steps, schedules or precision changed.

## Verification and limits

- `cargo fmt --check`, Clippy with `--locked --workspace --all-targets -- -D warnings`
  with and without default features, and `cargo test --locked --workspace`
  passed (74 passed, 21 opt-in ignored). Regenerated both schema revisions,
  ran the contract tests and checked all four README release builds and
  their reported identities. Builds shared a target directory.
- Both `g3a_reference_acceptance` tests passed with the daemon allocator
  defaults. All 255 Klein and 315 Z-Image metric lines matched the retained
  G6b round 4 output at printed precision, including three borderline
  readings. All six PPM files matched byte for byte. These fixture tests
  run directly with the allocator limit and have no per-job admission plan.
  The largest fixture is 1024². The Z-Image suite reported a 23.334 GiB
  active peak including weights. The 8.005 GiB Klein and 9.000 GiB Z-Image
  per-area plus fixed reserves at 1024² also cover the respective 5.492
  and 5.026 GiB suite footprint rises. Klein's frozen test prints no
  allocator peak.
- `public_two_model_daemon_acceptance` passed, including retention, eviction,
  cancellation, export, the refusal without queue insertion and crash recovery.
- Built offline outside the lock. Ran the filtered test binaries and CLI
  cohorts serially under `lockf -k "$RESUT_GPU_LOCK"` with private roots
  after quiet checks. The outer commands took 2473.91 of 2,700 s including
  the retry. A single 120-second quiet window set the 918.50 MiB swap
  baseline. Swap stayed at 894.50–918.50 MiB, pressure at level 1 and
  thermals nominal. Maximum within-cohort sample gap was 0.134 s or less.
  The host guard sampled during execution. Standard exposes the MLX
  high-water mark on completion. Every reported peak fit the plan.
- No QHD claims for other hardware, models or precisions. Neither 2048²
  nor every allowed aspect ratio was rerun. No 4K, tiling, packed GPU
  tests or Studio changes. Claude reviewed the code, timing and images
  and found no blocking defect in the code.
