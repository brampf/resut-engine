# V1 · Six more pictures

The earlier checks use three to five pictures per model. These six try more shapes, lettering,
hands, a longer prompt and busy scenes. They form a separate set for all five models. No limit changes.

| Case | Width × height | Seed | Subject |
|---|---|---|---|
| sign | 768 × 512 | 11 | A shop sign with two sizes of lettering |
| portrait | 512 × 768 | 12 | A fisherman holding a rope in both hands |
| panorama | 1024 × 448 | 13 | A mountain lake at sunrise |
| long | 640 × 640 | 14 | A potter at work, with objects placed around the room |
| night | 512 × 512 | 15 | **Reserved** · A cyclist on a wet street |
| market | 768 × 512 | 16 | **Reserved** · A crowded market from above |

**night** and **market** are recorded. Their images and distances stay unseen until the release check.
The [driver](../../tools/oracle/variety.py) holds the exact prompts. On CPU, after each template and
before padding, **long** has 413 tokens for FLUX.2, 409 for Z-Image and FLUX 3, and 423 for both
Qwen models. All fit without truncation. Qwen retains 409 after removing its system prefix.

## Recording

Use the cached pins and the [Q1 environment](../../tools/oracle/requirements-q1.txt) offline on Apple
silicon with MPS, Python 3.12.16, PyTorch 2.10.0, Diffusers 0.43.0 and Transformers 5.27.1.
First compare both passes of pear with [G3a](G3-reference.md), made with Diffusers 0.37.1.
Z-Image now needs an explicit schedule from 1 to 0 in eighths to preserve the last zero-length update.

Keep the earlier precision and noise rules. FP32 uses the actual starting noise from BF16. Repeat
BF16 only for sign. Record the text, predictions and updates, decoder and RGB, with their inputs.
Steps start at zero. Use 0/2/3 for FLUX.2, 0/4/7/8 for Z-Image, 0/4/8/12/15 for
[FLUX 3](N1-flux3-reference.md), all eight for [Turbo](T2-qwen-turbo-reference.md) and
0/10/20/30/39 for [Qwen](Q1-qwen-image-reference.md). Each pass runs one case in one process.
Qwen releases the GPU work before decoding on CPU in that process.

## Repeat from the repository root

Set `RESUT_GPU_LOCK` to the shared lock file and `RESUT_G3A` to the original G3a directory.
Each `compat` command locks its two passes separately. Review both `comparison.json` reports in
`artifacts/variety/compat/<model>/` before starting the new cases.

```sh
P=build/oracle-q1/env/bin/python
V=tools/oracle/variety.py
"$P" -B "$V" compat flux2-klein-4b
"$P" -B "$V" compat z-image-turbo
```

```sh
v1_case() {
  for pass in bf16 fp32 repeat; do
    if [ "$pass" = repeat ] && [ "$2" != sign ]; then continue; fi
    lockf -k "${RESUT_GPU_LOCK:?}" /usr/bin/time -l "$P" -B -u "$V" run "$1" "$pass" "$2" || return 1
  done
  "$P" -B "$V" check "$1" "$2"
}
v1_round() {
  for model in flux2-klein-4b z-image-turbo flux3-image-klein qwen-image-2.1-turbo qwen-image-2.1; do
    v1_case "$model" "$1" || return 1
  done
}
v1_round sign
# Inspect sign and the memory reports before continuing.
v1_round night && v1_round portrait && v1_round market && v1_round long && v1_round panorama &&
  "$P" -B "$V" fixtures
```

Rerun the same commands after interruption. Only verified folders appear at
`artifacts/variety/<model>/<pass>/<case>/`, with `image.png` next to the tensors.
`fixtures` checks all 65 recordings and writes five JSON files under `tests/fixtures/reference/variety/`.
Each binds the files and contiguous tensor bytes by SHA-256. Stage RMSE compares BF16 with FP32.
Keep recordings private. Review the JSON before sharing.

## Results

Recorded on 1 January 2027 on an M5 Pro with 64 GB and macOS 27.3. All 65 recordings passed their checks.

- **Same as before:** pear came out bit-identical to the G3a recordings for FLUX.2 klein and Z-Image, in both precisions.
- **Repeatable:** the second BF16 run of sign was bit-identical for all five models.
- **By eye:** the open pictures show what the prompts ask for. FLUX.2 klein misspells the sign ("FRESH BREA") even in FP32.
  In the long prompt, BF16 visibly moves objects. In one pair, the dog's basket changes its place.
- **Peak memory:** up to 51 GB for Z-Image in FP32, 46 GB for FLUX.2 klein, 29 GB for FLUX 3 and 22 GB for both Qwen models.

### Engine 0.7.1

These values come from a build that matches 0.7.1 exactly on all earlier cases. The Engine leads BF16 by this many bits in RMSE:

| Model | sign | portrait | panorama | long | Lowest stage |
|---|---:|---:|---:|---:|---|
| FLUX.2 klein | 0.05 | 0.12 | 0.14 | 0.78 | **−0.18**, sign, `denoiser_02` |
| Z-Image Turbo | 3.11 | 1.27 | 1.26 | 0.07 | 0.07, long, `vae_decode` |
| FLUX 3 Image Klein | 5.34 | 5.82 | 1.71 | 5.13 | 1.71, panorama, `final_image` |
| Qwen-Image-2.1 Turbo | 1.26 | 3.01 | 2.57 | 0.98 | 0.98, long, `vae_decode` |
| Qwen-Image-2.1 | 1.10 | 2.07 | 0.93 | 2.30 | 0.66, sign, `denoiser_39` |

The columns show the finished image. **FLUX.2 klein fails sign** at `denoiser_02` (−0.18), `scheduler_02` (−0.15),
`denoiser_03` (−0.07) and `scheduler_03` (−0.09). All other open cases pass at every stage.

Each stage run alone on FP32 inputs, as RMSE over all open and earlier cases. The scales differ between
models and stages, so read these as orders of magnitude:

| Model | Text encoder | Largest single denoiser step | Decoder |
|---|---:|---:|---:|
| FLUX.2 klein | 0.028 – 0.171 | 0.040 | 0.0019 |
| Z-Image Turbo | 0.062 – 0.081 | 0.034 | 0.0028 |
| FLUX 3 Image Klein | 0.000007 – 0.000013 | 0.0021 | 0.0000004 |
| Qwen-Image-2.1 Turbo | 0.098 – 0.170 | 0.017 | 0.0000008 |
| Qwen-Image-2.1 | 0.000043 – 0.000058 | 0.011 | 0.0000007 |

### With the text encoder in FP32

First change: FLUX.2 klein and Qwen Turbo read the prompt in FP32. The other three models give the same values as above.

| Model | sign | portrait | panorama | long | Lowest stage |
|---|---:|---:|---:|---:|---|
| FLUX.2 klein | 1.97 | 2.12 | 2.04 | 2.14 | 0.81, panorama, `scheduler_00` |
| Qwen-Image-2.1 Turbo | 3.15 | 2.29 | 3.16 | 2.14 | 1.28, long, `denoiser_00` |

**All cases pass.** Turbo raises the alarm against 0.7.1 (`WORSE`) in two: portrait, −0.92 bits at `denoiser_03`, and the older
pear, −0.69 at `denoiser_05`. The cause is known: with the text error gone, the rounding errors of the denoiser no longer cancel
out the same way. Both still beat the 16-bit reference at every point. **The owner accepted these two losses on 2027-01-02.** The check keeps
reported them until the 0.7.2 release replaced the baseline.

### Attempts that cost no time

Second change, tried one part at a time on the open cases. Finished image, average lead in bits:

| Model | Part | Before → after |
|---|---|---|
| FLUX.2 klein, 6 cases | Exact step time | 2.15 → 2.43 |
| | Velocity and sample in FP32 | 2.15 → 2.08, lowest point 0.63 → 1.68 |
| | Q and K rounded only after rotation | 2.15 → 2.05 |
| | Small projections in FP32 | 2.15 → 2.11 |
| | One rounding in the gated product | No change in any value |
| FLUX.2 klein, 7 cases | **The first three together** | **2.19 → 2.60, lowest point 0.63 → 1.37** |
| Z-Image, 6 cases | Prediction and sample in FP32 | 1.67 → 1.17 |
| | One rounding in the gated product | No change in any value |

Averages of a few pictures move by chance. So the FLUX.2 klein parts were also compared on single stages with FP32 inputs, in three cases.
The chosen combination lowered the error of 19 of 21 single denoiser steps in the final build, by 0.55 bits on average. The small projections added nothing there.

**Where the rest comes from.** In another experiment, the large products and attention ran in FP32, with BF16 inputs and outputs. On sign and long, the
error of a single step mostly stayed about the same in FLUX.2 klein and Z-Image. The first step of Z-Image improved most. Rounding between the operations matters more than the
products themselves.

FLUX.2 klein after both changes:

| sign | portrait | panorama | long | pear | boat | pitcher | Lowest stage |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1.47 | 2.84 | 2.12 | 2.61 | 2.59 | 2.77 | 3.78 | 1.37, sign, `denoiser_03` |

Compared with the first change, 42 of 56 points improved. Sign lost 0.5 bits and pear 0.2.

### Release 0.7.2

Full run of all 50 pictures on 2 January 2027 with the build of `08f2fd1`, 47 minutes. **All meet the 16-bit rule.** The 40 open pictures
gave the same values as above. This was the first look at the reserved ones. Lead of the finished picture in bits, and the lowest at any stage:

| Model | night | market | Lowest stage |
|---|---:|---:|---|
| FLUX.2 klein | 1.86 | 2.14 | 1.30, night, `denoiser_03` |
| Z-Image Turbo | 0.81 | 0.61 | 0.60, market, `denoiser_07` |
| FLUX 3 Image Klein | 5.06 | 5.41 | 4.63, night, `denoiser_15` |
| Qwen-Image-2.1 Turbo | 2.40 | 3.06 | 1.75, market, `denoiser_00` |
| Qwen-Image-2.1 | 1.75 | 1.55 | 1.07, market, `denoiser_39` |

Night and market are no longer unseen. A later release that changes the math needs new reserved pictures.
