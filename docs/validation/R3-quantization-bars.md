# R3 quantization reference bars

**8-bit frozen; 4-bit fixed-input frozen.** These measurements support the [R3 affine weight
profiles](../specs/quantization.md). The decision to freeze bars belongs
to the user. On 2026-12-14 the user froze the 8-bit bars for both models
exactly as proposed below (later amended for the Engine in tolerance
schema 7). For 4-bit the user froze the pooled fixed-input ceilings and the
image review protocol as gates and designated the 4-bit free-running
per-fixture ceilings as diagnostics. Schema 5 remains in force for the BF16 milestones.

## Reference and scope

The independent model reference is Diffusers running the original G3
checkpoints on PyTorch MPS. In the 8-bit and 4-bit variants, the selected
denoiser linear weights are packed with MLX's affine quantizer and consumed
by its packed Metal matmul. The original weights for those matmuls are
released after conversion. The harness transfers unchanged BF16 activation
bits between PyTorch and MLX. Quantized storage and execution use MLX.
All other operations use the same Diffusers route as the paired BF16
control. This measures weight quantization together with the corresponding
matmul kernel change. The bridge synchronizes at each substituted
operation, so elapsed time and allocator samples cannot establish the
Engine or MFLUX performance bars.

Tier **model**, Apple M5 Pro, 64 GiB, macOS 27.2.1 (26B131), Diffusers
0.43.0, PyTorch 2.15.0, Transformers 5.26.0 and MLX 0.32.5.
Torch CPU fallback was disabled and the model commands held the
shared GPU lock. The reference used installed tools and the pinned
local checkpoints. All 11 weight files loaded for the two checkpoints
were verified against the SHA-256 values in the
[asset index](../specs/checkpoint-assets.json). There were no downloads or installs.

| Model | Packed matrices | Packed source weights | Selected BF16 / 8-bit / 4-bit payload (GiB) |
| --- | ---: | ---: | --- |
| FLUX.2 Klein 4B | 100 | 3,680,501,760 | 6.855 / 3.642 / 1.928 |
| Z-Image-Turbo | 270 | 6,142,033,920 | 11.440 / 6.078 / 3.218 |

Payload is computed from matrix shapes and packed weight, scale and
offset dtypes. It excludes other model weights and working memory.

| Model | Checkpoint revision | Evaluations and guidance |
| --- | --- | --- |
| FLUX.2 Klein 4B | `black-forest-labs/FLUX.2-klein-4B@e7b7dc27f91deacad38e78976d1f2b499d76a294` | 4, guidance 1.0 |
| Z-Image-Turbo | `Tongyi-MAI/Z-Image-Turbo@f332072aa78be7aecdf3ee76d5c247082da564a6` | 9, guidance 0.0 |

Pear (256 × 256, seed 42), boat (320 × 256, seed 8675309), and pitcher
(1024 × 1024, seed 20261206) use the [G3a fixture prompts and boundary
layouts](G3-reference.md#teacher-forced-stage-checks) and the original stored
initial samples. Z-Image in Diffusers 0.43.0 normally uses nine nonzero
sigmas at the evaluations. R3 replayed the recorded G3a time and sigma
arrays in all measured Z-Image modes to preserve the zero-delta terminal
update. FLUX used its native schedule. The newer Diffusers/PyTorch stack
supplies its own matched BF16 controls. The original G3a BF16 captures
serve as a separate stack-variation check. A direct low-bit comparison with the historical G3a
outputs would include the observed version drift.

With the same pinned weights and exact fixture inputs, the highest
effective-denoiser channel-relative L₂ differences between R3 BF16 and
archived G3a BF16 were as follows. The reference stage outputs are
sensitive to stack changes even when the exact inputs agree.

| Model | Pear | Boat | Pitcher |
| --- | ---: | ---: | ---: |
| FLUX.2 Klein 4B | 0.17542 | 0.14412 | 0.37945 |
| Z-Image-Turbo | 0.26771 | 0.22652 | 0.44605 |

## Measurement and proposed acceptance

- Replay the exact G3 inputs, including token IDs and masks, serialized
  initial sample, positions where applicable, timesteps and sigmas.
  Verify matching shapes, stage dtypes and finite values before computing
  errors. Z-Image scheduler step 8 must return its input bit-for-bit
  because its sigma delta is zero.
- Compare each low-bit free-running stage with the corresponding output
  from the paired BF16 trajectory. Separately, compare stages fed the
  same recorded BF16 boundary inputs, following the G3a teacher-forced
  contract. Fixed-input changes at the VAE and scheduler would indicate
  changed behavior outside weight quantization.
- In schema 5 order, each tuple gives maximum absolute error, RMSE,
  cosine distance, maximum channel-relative L₂ and p99 channel-relative
  L₂. The BF16 output is the denominator reference. Use the existing
  FP64 reductions, channel axes and `10⁻¹²` norm floor. Text conditioning,
  FLUX token tensors and final RGB use the last axis. Z-Image raw denoiser
  outputs use axis 0. Z-Image scheduler outputs and raw VAE outputs use
  axis 1. Per-channel relative L₂ divides the channel error norm by the
  BF16 channel norm clamped to the norm floor. The p99 uses linear
  interpolation between ranked channel errors. Cosine distance is one
  minus cosine similarity.
- Each FLUX mode ran in three fresh processes. Each Z-Image mode ran in
  two fresh processes to bound shared GPU use after lock contention. Each
  process reloads the checkpoint and regenerates packed weights when
  applicable. Repeat spread is the maximum over all unordered repeat
  pairs, comparing the later run against the earlier run with the same
  five measures.
- The proposed ceiling for each metric is 1.25 times the largest observed
  low-bit-to-BF16 difference, rounded upward to four significant figures.
  An observed exact zero stays zero. All five ceilings apply at each
  gating stage. Free-running limits are per case. Fixed-input limits pool
  the three fixtures as in schema 5. These repetitions assess
  reproducibility on this reference Mac and do not estimate a population
  tail across devices, software stacks, or prompts.
- For G8, pair a quantized run with the same build's BF16 run with identical
  request and serialized noise. Run both comparisons above and retain the
  existing independent BF16 G3a gates. Z-Image denoiser step 8 is
  diagnostic because the resulting velocity has zero effect. Final
  normalized RGB metrics are diagnostic only. The image validity and
  quality protocol supplies the final gate.

## Final image review protocol

1. Require a fully decodable RGB PNG with the requested width and height.
   Require its pre-encoding normalized RGB tensor to be finite, in
   `[0, 1]`, three-channel and nonconstant. Check that the decoded 8-bit
   samples match the specified clipping, scaling and rounding of the
   normalized output.
2. Present output images at fit-to-window and at 100% to a reviewer who
   sees the prompt and dimensions but does not see the mode or metric
   values. Include BF16 as a blind control and randomize order. Verify
   the main scene and prompt details. For pear, check green pear, pale
   plate, side view and soft light. For boat, check red folded-paper boat,
   still water, reflection and gray sky. For pitcher, check blue ceramic
   pitcher, three lemons, wooden table and a sunlit window behind.
3. Check geometry and clear visual defects including blank or near-flat
   fields, blown or clipped channels that lose subject detail, repeated
   tiles, checkerboards, banding, seams, obvious corruption and severe
   texture or color collapse. Allow different valid layouts, framing,
   colors within the prompt, and fine textures. Judge the scene on its
   own merits without a pixel-similarity floor.
4. Record pass, fail or uncertain for validity, prompt fidelity and
   artifacts, with case and image hash. Have a second reviewer adjudicate
   uncertain observations, then require passes on all three cases for
   each mode. A repeated defect in a BF16 control should be recorded and
   investigated before interpreting a low-bit failure. Preserve hashes
   and observations even if a mode stays unavailable.

## Reference image observations

The researcher reviewed the first BF16, 8-bit and 4-bit output for each
fixture with mode labels hidden. All 18 reviewed images depicted the
requested subject and scene without obvious corruption. The 4-bit FLUX
pitcher changed composition and vessel shape while retaining the blue
pitcher, three lemons, wooden table and backlit window. The 4-bit
Z-Image pear had a closer crop and visible droplets. Its boat showed
more ripples in the reflection. The three scenes remained recognizable
in each mode. The full-size pitcher renders were also inspected.
This was a research review of the reference images. Independent
release-candidate review remains part of G8.

## Reproducibility and interpretation

The matrix contains 45 free-running executions and 45 fixed-input
executions. Every repeated tensor file and PNG matched byte-for-byte
within its model, mode, fixture and comparison type. Across all repeat
pairs, all five metric spreads were zero. Observed shapes and dtypes
matched the archived G3a boundaries. The tokenizer outputs, initial
samples, positional IDs where captured, timesteps and sigmas matched
G3a exactly. Z-Image step 8 preserved the input sample on the
free-running path. Text conditioning, fixed-input scheduler outputs and
fixed-input VAE outputs exactly matched the paired BF16 outputs for both
low-bit modes. All 45 free-running outputs passed automated image validity.
A separate NumPy calculation verified four representative rows and their
upward rounding.

| Model | Mode | Largest effective denoiser channel-relative L₂ with fixed inputs | Largest free-running effective denoiser channel-relative L₂ | Proposed ceiling for that free-running observation |
| --- | --- | ---: | ---: | ---: |
| FLUX.2 Klein 4B | 8-bit | 0.07993 | 0.21345, pitcher step 3 | 0.2669 |
| FLUX.2 Klein 4B | 4-bit | 0.83418 | 1.02091, pitcher step 3 | 1.277 |
| Z-Image-Turbo | 8-bit | 0.05516 | 0.44463, pitcher step 7 | 0.5558 |
| Z-Image-Turbo | 4-bit | 0.43983 | 0.65348, pear step 7 | 0.8169 |

The wide FLUX 4-bit pitcher limits reflect observed trajectory drift on
that fixture. The fixed-input denoiser limits and visual quality gate
apply alongside the free-running limits. The freeze decision should
account for how much drift is acceptable for the 4-bit profile and how
much confidence three prompt fixtures provide. The reference bridge
also leaves production memory and runtime performance for the G8
comparison against MFLUX. One interrupted Z-Image BF16 run overlapped a
separate test after a lock pathname change. Its captures were excluded
and the repeat was rerun under a verified lock inode.

## Proposed limits and observed deviations

### flux2-klein-4b, 8-bit

Free-running, by fixture.

| Fixture | Stage | Observed maximum | Proposed ceiling |
| --- | --- | --- | --- |
| pear | text_encoder | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| pear | denoiser_00 | 0.1875 / 0.021431 / 9.7033e-05 / 0.018889 / 0.018001 | 0.2344 / 0.02679 / 0.0001213 / 0.02362 / 0.02251 |
| pear | denoiser_02 | 1.4688 / 0.065215 / 0.0014928 / 0.089732 / 0.077475 | 1.836 / 0.08152 / 0.001866 / 0.1122 / 0.09685 |
| pear | denoiser_03 | 0.78125 / 0.069782 / 0.0017116 / 0.098839 / 0.086863 | 0.9766 / 0.08723 / 0.002140 / 0.1236 / 0.1086 |
| pear | scheduler_00 | 0.015625 / 0.0017136 / 1.6174e-06 / 0.0024148 / 0.0023269 | 0.01954 / 0.002142 / 2.022E-6 / 0.003019 / 0.002909 |
| pear | scheduler_02 | 0.24414 / 0.013946 / 0.00015546 / 0.028235 / 0.025929 | 0.3052 / 0.01744 / 0.0001944 / 0.03530 / 0.03242 |
| pear | scheduler_03 | 0.64844 / 0.058997 / 0.0020606 / 0.11202 / 0.10679 | 0.8106 / 0.07375 / 0.002576 / 0.1401 / 0.1335 |
| pear | vae_decode | 1.0547 / 0.030626 / 0.0013312 / 0.060638 / 0.060377 | 1.319 / 0.03829 / 0.001665 / 0.07580 / 0.07548 |
| pear | final_image | 0.5293 / 0.015413 / 0.00020908 / 0.026445 / 0.026286 | Diagnostic |
| boat | text_encoder | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| boat | denoiser_00 | 0.12793 / 0.015404 / 6.3056e-05 / 0.019293 / 0.018305 | 0.1600 / 0.01926 / 7.882E-5 / 0.02412 / 0.02289 |
| boat | denoiser_02 | 0.30225 / 0.030381 / 0.00035518 / 0.038668 / 0.037377 | 0.3779 / 0.03798 / 0.0004440 / 0.04834 / 0.04673 |
| boat | denoiser_03 | 0.73047 / 0.045246 / 0.00075877 / 0.071365 / 0.067195 | 0.9131 / 0.05656 / 0.0009485 / 0.08921 / 0.08400 |
| boat | scheduler_00 | 0.015625 / 0.0014774 / 1.174e-06 / 0.0021849 / 0.0021064 | 0.01954 / 0.001847 / 1.468E-6 / 0.002732 / 0.002634 |
| boat | scheduler_02 | 0.058594 / 0.0066449 / 3.4261e-05 / 0.01099 / 0.010713 | 0.07325 / 0.008307 / 4.283E-5 / 0.01374 / 0.01340 |
| boat | scheduler_03 | 0.57812 / 0.035198 / 0.00076285 / 0.066681 / 0.062603 | 0.7227 / 0.04400 / 0.0009536 / 0.08336 / 0.07826 |
| boat | vae_decode | 0.24268 / 0.0084404 / 0.00017717 / 0.021833 / 0.021767 | 0.3034 / 0.01056 / 0.0002215 / 0.02730 / 0.02721 |
| boat | final_image | 0.12109 / 0.0044279 / 2.7425e-05 / 0.0076478 / 0.0076428 | Diagnostic |
| pitcher | text_encoder | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| pitcher | denoiser_00 | 1.0352 / 0.060973 / 0.0015332 / 0.079934 / 0.079473 | 1.294 / 0.07622 / 0.001917 / 0.09992 / 0.09935 |
| pitcher | denoiser_02 | 3.0547 / 0.16204 / 0.010434 / 0.19878 / 0.18931 | 3.819 / 0.2026 / 0.01305 / 0.2485 / 0.2367 |
| pitcher | denoiser_03 | 4.2256 / 0.18629 / 0.013126 / 0.21345 / 0.20648 | 5.282 / 0.2329 / 0.01641 / 0.2669 / 0.2581 |
| pitcher | scheduler_00 | 0.039062 / 0.0025263 / 3.3773e-06 / 0.0039236 / 0.0037518 | 0.04883 / 0.003158 / 4.222E-6 / 0.004905 / 0.004690 |
| pitcher | scheduler_02 | 0.55273 / 0.026136 / 0.00046686 / 0.04171 / 0.040888 | 0.6910 / 0.03267 / 0.0005836 / 0.05214 / 0.05111 |
| pitcher | scheduler_03 | 3.3457 / 0.15987 / 0.013306 / 0.20821 / 0.20611 | 4.183 / 0.1999 / 0.01664 / 0.2603 / 0.2577 |
| pitcher | vae_decode | 1.2812 / 0.045514 / 0.0024661 / 0.07117 / 0.071159 | 1.602 / 0.05690 / 0.003083 / 0.08897 / 0.08895 |
| pitcher | final_image | 0.63867 / 0.022797 / 0.0006152 / 0.038471 / 0.038382 | Diagnostic |

Fixed BF16 stage inputs, pooled across pear, boat and pitcher.

| Stage | Observed maximum | Proposed ceiling |
| --- | --- | --- |
| text_encoder | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| denoiser_00 | 1.0352 / 0.060973 / 0.0015332 / 0.079934 / 0.079473 | 1.294 / 0.07622 / 0.001917 / 0.09992 / 0.09935 |
| denoiser_02 | 1.293 / 0.029992 / 0.00035662 / 0.036098 / 0.034003 | 1.617 / 0.03749 / 0.0004458 / 0.04513 / 0.04251 |
| denoiser_03 | 0.42676 / 0.02075 / 0.00016268 / 0.029412 / 0.027501 | 0.5335 / 0.02594 / 0.0002034 / 0.03677 / 0.03438 |
| scheduler_00 | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| scheduler_02 | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| scheduler_03 | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| vae_decode | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |

### flux2-klein-4b, 4-bit

Free-running, by fixture.

| Fixture | Stage | Observed maximum | Proposed ceiling |
| --- | --- | --- | --- |
| pear | text_encoder | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| pear | denoiser_00 | 1.6562 / 0.18532 / 0.0072993 / 0.1651 / 0.15725 | 2.071 / 0.2317 / 0.009125 / 0.2064 / 0.1966 |
| pear | denoiser_02 | 3.8633 / 0.41418 / 0.059528 / 0.51018 / 0.50016 | 4.830 / 0.5178 / 0.07441 / 0.6378 / 0.6252 |
| pear | denoiser_03 | 3.8047 / 0.43538 / 0.066071 / 0.53722 / 0.5332 | 4.756 / 0.5443 / 0.08259 / 0.6716 / 0.6665 |
| pear | scheduler_00 | 0.074219 / 0.00855 / 4.0225e-05 / 0.014367 / 0.012646 | 0.09278 / 0.01069 / 5.029E-5 / 0.01796 / 0.01581 |
| pear | scheduler_02 | 0.93359 / 0.09469 / 0.0071844 / 0.19275 / 0.17747 | 1.167 / 0.1184 / 0.008981 / 0.2410 / 0.2219 |
| pear | scheduler_03 | 3.5781 / 0.38966 / 0.089529 / 0.6453 / 0.63217 | 4.473 / 0.4871 / 0.1120 / 0.8067 / 0.7903 |
| pear | vae_decode | 1.5117 / 0.19018 / 0.052632 / 0.34288 / 0.34223 | 1.890 / 0.2378 / 0.06579 / 0.4287 / 0.4278 |
| pear | final_image | 0.75781 / 0.095087 / 0.0081039 / 0.14908 / 0.14845 | Diagnostic |
| boat | text_encoder | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| boat | denoiser_00 | 1.8125 / 0.16475 / 0.0071952 / 0.26456 / 0.19086 | 2.266 / 0.2060 / 0.008994 / 0.3307 / 0.2386 |
| boat | denoiser_02 | 2.8906 / 0.22792 / 0.020097 / 0.30167 / 0.29215 | 3.614 / 0.2850 / 0.02513 / 0.3771 / 0.3652 |
| boat | denoiser_03 | 2.9258 / 0.28718 / 0.030819 / 0.41712 / 0.41018 | 3.658 / 0.3590 / 0.03853 / 0.5214 / 0.5128 |
| boat | scheduler_00 | 0.085938 / 0.0076574 / 3.1466e-05 / 0.01227 / 0.012034 | 0.1075 / 0.009572 / 3.934E-5 / 0.01534 / 0.01505 |
| boat | scheduler_02 | 0.68359 / 0.0509 / 0.0020122 / 0.10858 / 0.096867 | 0.8545 / 0.06363 / 0.002516 / 0.1358 / 0.1211 |
| boat | scheduler_03 | 2.752 / 0.23743 / 0.035058 / 0.41202 / 0.391 | 3.440 / 0.2968 / 0.04383 / 0.5151 / 0.4888 |
| boat | vae_decode | 1.4336 / 0.088719 / 0.01873 / 0.20797 / 0.2079 | 1.792 / 0.1109 / 0.02342 / 0.2600 / 0.2599 |
| boat | final_image | 0.7168 / 0.04436 / 0.0025567 / 0.080889 / 0.080789 | Diagnostic |
| pitcher | text_encoder | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| pitcher | denoiser_00 | 5.1953 / 0.55985 / 0.13104 / 0.83418 / 0.80226 | 6.495 / 0.6999 / 0.1638 / 1.043 / 1.003 |
| pitcher | denoiser_02 | 6.1875 / 0.78496 / 0.24621 / 0.98412 / 0.96163 | 7.735 / 0.9812 / 0.3078 / 1.231 / 1.203 |
| pitcher | denoiser_03 | 6.8281 / 0.84527 / 0.27382 / 1.0209 / 1.012 | 8.536 / 1.057 / 0.3423 / 1.277 / 1.266 |
| pitcher | scheduler_00 | 0.17188 / 0.018399 / 0.00017922 / 0.03679 / 0.036602 | 0.2149 / 0.02300 / 0.0002241 / 0.04599 / 0.04576 |
| pitcher | scheduler_02 | 1.2891 / 0.15387 / 0.016172 / 0.2825 / 0.27844 | 1.612 / 0.1924 / 0.02022 / 0.3532 / 0.3481 |
| pitcher | scheduler_03 | 6.1406 / 0.78538 / 0.32239 / 1.1485 / 1.135 | 7.676 / 0.9818 / 0.4030 / 1.436 / 1.419 |
| pitcher | vae_decode | 1.9141 / 0.48627 / 0.29199 / 0.86993 / 0.86805 | 2.393 / 0.6079 / 0.3650 / 1.088 / 1.086 |
| pitcher | final_image | 0.95508 / 0.24314 / 0.072904 / 0.41496 / 0.41412 | Diagnostic |

Fixed BF16 stage inputs, pooled across pear, boat and pitcher.

| Stage | Observed maximum | Proposed ceiling |
| --- | --- | --- |
| text_encoder | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| denoiser_00 | 5.1953 / 0.55985 / 0.13104 / 0.83418 / 0.80226 | 6.495 / 0.6999 / 0.1638 / 1.043 / 1.003 |
| denoiser_02 | 2.7671 / 0.19771 / 0.015462 / 0.23385 / 0.2325 | 3.459 / 0.2472 / 0.01933 / 0.2924 / 0.2907 |
| denoiser_03 | 1.9414 / 0.14763 / 0.0082328 / 0.25584 / 0.21994 | 2.427 / 0.1846 / 0.01030 / 0.3199 / 0.2750 |
| scheduler_00 | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| scheduler_02 | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| scheduler_03 | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| vae_decode | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |

### z-image-turbo, 8-bit

Free-running, by fixture.

| Fixture | Stage | Observed maximum | Proposed ceiling |
| --- | --- | --- | --- |
| pear | text_encoder | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| pear | denoiser_00 | 0.54785 / 0.067294 / 0.00070452 / 0.055163 / 0.054639 | 0.6849 / 0.08412 / 0.0008807 / 0.06896 / 0.06830 |
| pear | denoiser_04 | 2.4141 / 0.26493 / 0.016013 / 0.25038 / 0.24912 | 3.018 / 0.3312 / 0.02002 / 0.3130 / 0.3115 |
| pear | denoiser_07 | 3.3359 / 0.34264 / 0.027501 / 0.35876 / 0.35636 | 4.170 / 0.4283 / 0.03438 / 0.4485 / 0.4455 |
| pear | denoiser_08 | 4.9062 / 0.64645 / 0.10788 / 0.88974 / 0.8726 | Diagnostic |
| pear | scheduler_00 | 0.024902 / 0.0030588 / 5.1485e-06 / 0.005781 / 0.0057432 | 0.03113 / 0.003824 / 6.436E-6 / 0.007227 / 0.007179 |
| pear | scheduler_04 | 0.67231 / 0.071535 / 0.0039149 / 0.11508 / 0.11451 | 0.8404 / 0.08942 / 0.004894 / 0.1439 / 0.1432 |
| pear | scheduler_07 | 2.3486 / 0.23969 / 0.018068 / 0.38204 / 0.37484 | 2.936 / 0.2997 / 0.02259 / 0.4776 / 0.4686 |
| pear | scheduler_08 | 2.3486 / 0.23969 / 0.018068 / 0.38204 / 0.37484 | 2.936 / 0.2997 / 0.02259 / 0.4776 / 0.4686 |
| pear | vae_decode | 1.6602 / 0.10804 / 0.011966 / 0.1737 / 0.17314 | 2.076 / 0.1351 / 0.01496 / 0.2172 / 0.2165 |
| pear | final_image | 0.83008 / 0.054052 / 0.0023629 / 0.085277 / 0.084811 | Diagnostic |
| boat | text_encoder | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| boat | denoiser_00 | 0.59375 / 0.042625 / 0.00032714 / 0.034087 / 0.034043 | 0.7422 / 0.05329 / 0.0004090 / 0.04261 / 0.04256 |
| boat | denoiser_04 | 2.2734 / 0.12341 / 0.003819 / 0.13754 / 0.13653 | 2.842 / 0.1543 / 0.004774 / 0.1720 / 0.1707 |
| boat | denoiser_07 | 3.1641 / 0.21115 / 0.011805 / 0.26477 / 0.26165 | 3.956 / 0.2640 / 0.01476 / 0.3310 / 0.3271 |
| boat | denoiser_08 | 3.8594 / 0.44388 / 0.059898 / 0.68497 / 0.66564 | Diagnostic |
| boat | scheduler_00 | 0.026989 / 0.0019375 / 2.0821e-06 / 0.003215 / 0.0031992 | 0.03374 / 0.002422 / 2.603E-6 / 0.004019 / 0.003999 |
| boat | scheduler_04 | 0.51047 / 0.025037 / 0.00051346 / 0.044605 / 0.044154 | 0.6381 / 0.03130 / 0.0006419 / 0.05576 / 0.05520 |
| boat | scheduler_07 | 2.4501 / 0.11909 / 0.0053675 / 0.25059 / 0.25017 | 3.063 / 0.1489 / 0.006710 / 0.3133 / 0.3128 |
| boat | scheduler_08 | 2.4501 / 0.11909 / 0.0053675 / 0.25059 / 0.25017 | 3.063 / 0.1489 / 0.006710 / 0.3133 / 0.3128 |
| boat | vae_decode | 1.2422 / 0.048562 / 0.0030747 / 0.07873 / 0.078729 | 1.553 / 0.06071 / 0.003844 / 0.09842 / 0.09842 |
| boat | final_image | 0.62305 / 0.02432 / 0.00069255 / 0.041814 / 0.041798 | Diagnostic |
| pitcher | text_encoder | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| pitcher | denoiser_00 | 1.3281 / 0.072697 / 0.00085684 / 0.052512 / 0.052479 | 1.661 / 0.09088 / 0.001072 / 0.06564 / 0.06560 |
| pitcher | denoiser_04 | 6.6992 / 0.46301 / 0.055842 / 0.40556 / 0.40465 | 8.375 / 0.5788 / 0.06981 / 0.5070 / 0.5059 |
| pitcher | denoiser_07 | 6.4062 / 0.48959 / 0.06391 / 0.44463 / 0.44228 | 8.008 / 0.6120 / 0.07989 / 0.5558 / 0.5529 |
| pitcher | denoiser_08 | 6.6406 / 0.59464 / 0.106 / 0.75546 / 0.73409 | Diagnostic |
| pitcher | scheduler_00 | 0.060369 / 0.0033044 / 6.0655e-06 / 0.005477 / 0.0054464 | 0.07547 / 0.004131 / 7.582E-6 / 0.006847 / 0.006809 |
| pitcher | scheduler_04 | 2.1701 / 0.13961 / 0.014948 / 0.23381 / 0.23358 | 2.713 / 0.1746 / 0.01869 / 0.2923 / 0.2920 |
| pitcher | scheduler_07 | 5.8932 / 0.4243 / 0.062575 / 0.46572 / 0.46296 | 7.367 / 0.5304 / 0.07822 / 0.5822 / 0.5788 |
| pitcher | scheduler_08 | 5.8932 / 0.4243 / 0.062575 / 0.46572 / 0.46296 | 7.367 / 0.5304 / 0.07822 / 0.5822 / 0.5788 |
| pitcher | vae_decode | 1.8008 / 0.21139 / 0.069642 / 0.48592 / 0.48299 | 2.251 / 0.2643 / 0.08706 / 0.6074 / 0.6038 |
| pitcher | final_image | 0.90039 / 0.10571 / 0.012823 / 0.21565 / 0.2142 | Diagnostic |

Fixed BF16 stage inputs, pooled across pear, boat and pitcher.

| Stage | Observed maximum | Proposed ceiling |
| --- | --- | --- |
| text_encoder | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| denoiser_00 | 1.3281 / 0.072697 / 0.00085684 / 0.055163 / 0.054639 | 1.661 / 0.09088 / 0.001072 / 0.06896 / 0.06830 |
| denoiser_04 | 0.79688 / 0.026634 / 0.00017719 / 0.03121 / 0.030826 | 0.9961 / 0.03330 / 0.0002215 / 0.03902 / 0.03854 |
| denoiser_07 | 0.38293 / 0.015322 / 5.4115e-05 / 0.019535 / 0.018959 | 0.4787 / 0.01916 / 6.765E-5 / 0.02442 / 0.02370 |
| denoiser_08 | 0.59375 / 0.031875 / 0.00030756 / 0.045296 / 0.044603 | Diagnostic |
| scheduler_00 | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| scheduler_04 | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| scheduler_07 | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| scheduler_08 | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| vae_decode | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |

### z-image-turbo, 4-bit

Free-running, by fixture.

| Fixture | Stage | Observed maximum | Proposed ceiling |
| --- | --- | --- | --- |
| pear | text_encoder | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| pear | denoiser_00 | 2.8672 / 0.46038 / 0.033534 / 0.38149 / 0.37831 | 3.584 / 0.5755 / 0.04192 / 0.4769 / 0.4729 |
| pear | denoiser_04 | 4.9375 / 0.73029 / 0.1272 / 0.62694 / 0.62576 | 6.172 / 0.9129 / 0.1591 / 0.7837 / 0.7822 |
| pear | denoiser_07 | 5.0469 / 0.7894 / 0.15333 / 0.65348 / 0.65203 | 6.309 / 0.9868 / 0.1917 / 0.8169 / 0.8151 |
| pear | denoiser_08 | 5.707 / 0.9823 / 0.2647 / 1.0864 / 1.0758 | Diagnostic |
| pear | scheduler_00 | 0.13033 / 0.020926 / 0.00024091 / 0.039682 / 0.039512 | 0.1630 / 0.02616 / 0.0003012 / 0.04961 / 0.04940 |
| pear | scheduler_04 | 1.3661 / 0.23115 / 0.041494 / 0.41658 / 0.41309 | 1.708 / 0.2890 / 0.05187 / 0.5208 / 0.5164 |
| pear | scheduler_07 | 4.5796 / 0.69667 / 0.16187 / 0.85559 / 0.85234 | 5.725 / 0.8709 / 0.2024 / 1.070 / 1.066 |
| pear | scheduler_08 | 4.5796 / 0.69667 / 0.16187 / 0.85559 / 0.85234 | 5.725 / 0.8709 / 0.2024 / 1.070 / 1.066 |
| pear | vae_decode | 1.8945 / 0.38614 / 0.16164 / 0.61907 / 0.61714 | 2.369 / 0.4827 / 0.2021 / 0.7739 / 0.7715 |
| pear | final_image | 0.94531 / 0.19306 / 0.030553 / 0.30374 / 0.30211 | Diagnostic |
| boat | text_encoder | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| boat | denoiser_00 | 1.4706 / 0.16474 / 0.0048197 / 0.12386 / 0.12356 | 1.839 / 0.2060 / 0.006025 / 0.1549 / 0.1545 |
| boat | denoiser_04 | 4.3086 / 0.42422 / 0.04536 / 0.49309 / 0.48078 | 5.386 / 0.5303 / 0.05670 / 0.6164 / 0.6010 |
| boat | denoiser_07 | 3.7578 / 0.48686 / 0.063226 / 0.57252 / 0.56976 | 4.698 / 0.6086 / 0.07904 / 0.7157 / 0.7123 |
| boat | denoiser_08 | 5.4883 / 0.74911 / 0.17045 / 1.0751 / 1.0606 | Diagnostic |
| boat | scheduler_00 | 0.066846 / 0.0074883 / 3.1019e-05 / 0.012644 / 0.012583 | 0.08356 / 0.009361 / 3.878E-5 / 0.01581 / 0.01573 |
| boat | scheduler_04 | 0.84134 / 0.097192 / 0.0077548 / 0.1594 / 0.15595 | 1.052 / 0.1215 / 0.009694 / 0.1993 / 0.1950 |
| boat | scheduler_07 | 2.8918 / 0.3584 / 0.048906 / 0.75378 / 0.74123 | 3.615 / 0.4481 / 0.06114 / 0.9423 / 0.9266 |
| boat | scheduler_08 | 2.8918 / 0.3584 / 0.048906 / 0.75378 / 0.74123 | 3.615 / 0.4481 / 0.06114 / 0.9423 / 0.9266 |
| boat | vae_decode | 1.6562 / 0.16709 / 0.036654 / 0.32102 / 0.31978 | 2.071 / 0.2089 / 0.04582 / 0.4013 / 0.3998 |
| boat | final_image | 0.8125 / 0.083539 / 0.0082315 / 0.13757 / 0.13747 | Diagnostic |
| pitcher | text_encoder | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| pitcher | denoiser_00 | 7.125 / 0.59315 / 0.058232 / 0.43983 / 0.43706 | 8.907 / 0.7415 / 0.07279 / 0.5498 / 0.5464 |
| pitcher | denoiser_04 | 6.2891 / 0.61713 / 0.098892 / 0.53245 / 0.53069 | 7.862 / 0.7715 / 0.1237 / 0.6656 / 0.6634 |
| pitcher | denoiser_07 | 6.125 / 0.66846 / 0.11886 / 0.56681 / 0.56672 | 7.657 / 0.8356 / 0.1486 / 0.7086 / 0.7084 |
| pitcher | denoiser_08 | 6.2812 / 0.78728 / 0.18391 / 0.93266 / 0.91207 | Diagnostic |
| pitcher | scheduler_00 | 0.32386 / 0.026961 / 0.00040361 / 0.046062 / 0.045805 | 0.4049 / 0.03371 / 0.0005046 / 0.05758 / 0.05726 |
| pitcher | scheduler_04 | 1.9982 / 0.19881 / 0.0304 / 0.33496 / 0.33285 | 2.498 / 0.2486 / 0.03801 / 0.4188 / 0.4161 |
| pitcher | scheduler_07 | 5.5842 / 0.58772 / 0.12024 / 0.58885 / 0.58879 | 6.981 / 0.7347 / 0.1504 / 0.7361 / 0.7360 |
| pitcher | scheduler_08 | 5.5842 / 0.58772 / 0.12024 / 0.58885 / 0.58879 | 6.981 / 0.7347 / 0.1504 / 0.7361 / 0.7360 |
| pitcher | vae_decode | 1.875 / 0.28675 / 0.13144 / 0.58365 / 0.58174 | 2.344 / 0.3585 / 0.1644 / 0.7296 / 0.7272 |
| pitcher | final_image | 0.93555 / 0.14338 / 0.023729 / 0.25901 / 0.25795 | Diagnostic |

Fixed BF16 stage inputs, pooled across pear, boat and pitcher.

| Stage | Observed maximum | Proposed ceiling |
| --- | --- | --- |
| text_encoder | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| denoiser_00 | 7.125 / 0.59315 / 0.058232 / 0.43983 / 0.43706 | 8.907 / 0.7415 / 0.07279 / 0.5498 / 0.5464 |
| denoiser_04 | 3.5586 / 0.22064 / 0.012183 / 0.23265 / 0.23118 | 4.449 / 0.2759 / 0.01523 / 0.2909 / 0.2890 |
| denoiser_07 | 1.2656 / 0.10578 / 0.0025679 / 0.12859 / 0.12538 | 1.583 / 0.1323 / 0.003210 / 0.1608 / 0.1568 |
| denoiser_08 | 2.3125 / 0.24501 / 0.01825 / 0.38958 / 0.38222 | Diagnostic |
| scheduler_00 | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| scheduler_04 | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| scheduler_07 | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| scheduler_08 | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| vae_decode | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
