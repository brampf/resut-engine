# Verification results

## G6b — Z-Image-Turbo BF16

Candidate `0e8e312e5b82bf4ff442c4e6982b87ff18a768ab`. G6b is
**needs-user**. Six of 150 gating Z-Image trajectory metrics exceeded
their frozen limits, all in boat at `denoiser_00` and `scheduler_00`.
Pear and pitcher passed every trajectory gate. All three cases passed
the exact gates for token IDs, boolean masks, realized noise, timesteps
and sigmas. The comparison target was the BF16-cast G3a capture.
The FP32 witness was hash-verified and used to confirm shared noise.
The [schema 4 tolerance file](tolerances.toml) retained SHA-256
`a3845c574b124396498e89dc1b060bf6a72556f45299ac13645939a8f35024b2`.

### Build and tiers

The run used the reference Mac17,16, an Apple M5 Pro with 64 GiB
unified memory, arm64 macOS 27.2.1 (26B131), Rust 1.99.1, Xcode 27.2
(27B52), Metal 32023.922, `mlx-rs 0.34.0` and native MLX 0.32.2.
The session ran unsandboxed for Metal using `. ./tools/native/env.sh`
with the existing offline inputs. The G6a and G5a stores and the G3a
tensor handoff were read-only.

| Tier | Check | Result |
| --- | --- | --- |
| Pure | `cargo fmt --check` and `cargo clippy --locked --workspace --all-targets -- -D warnings` | Passed. |
| Pure | `cargo test --locked --workspace` | 34 passed, seven ignored. Includes domain purity and exact Z-Image schedule and noise tests. |
| Synthetic GPU | `RESUT_GPU_TESTS=1 cargo test --locked -p resut-flux --test gpu -- --ignored --nocapture` | Passed the Metal BF16 tensor and Euler test. |
| Model GPU | `RESUT_GPU_TESTS=1 cargo test --locked -p resut-flux -p resut-z-image --test model g3a_reference_acceptance -- --ignored --nocapture` | Both suites ran. FLUX passed 135 trajectory and 120 teacher-forced metrics. Z-Image reported the six frozen-bar misses. |

The two FLUX replays matched on all 255 logged measurements. FLUX
reproduced its G5b borderline passes, with 0.74% headroom for
pear final-image cosine distance (`7.2292849574e-4 / 7.2832944684e-4`)
and 3.40% for boat text cosine distance
(`7.6323717846e-5 / 7.9011725679e-5`). Z-Image pitcher text p99
channel-relative L₂ was the only Z-Image borderline pass
(`4.4700782761e-2 / 4.6333103880e-2`, 3.52% headroom).

### Effective precision (MOD-004)

| Component | Stage storage and arithmetic |
| --- | --- |
| Tokenizer and geometry | CPU integer IDs and coordinates, with a boolean per-token mask and a causal, key-validity Qwen mask. |
| Text encoder | BF16 weights and block-34 features. FP32 RMS reduction, BF16 normalized values before gains. FP32 rotary phases with BF16 sine and cosine at rotation. |
| Denoiser | FP32 checkpoint coefficients rounded to BF16 by G6a. BF16 input frame, caption features, time MLP and raw prediction. FP32 sinusoidal time features, SiLU and tanh with BF16 outputs. FP64 rotary angle tables with FP32 cosine, sine and pair products, then BF16 heads. Feature and head RMS use FP32 reductions and BF16 normalization outputs. |
| Euler scheduler | FP32 noise, sample, timestep, sigma, signed velocity and update. The raw BF16 output is widened and negated after the frame axis is removed. |
| VAE | BF16 weights, normalized latent and raw RGB. FP32 normalization and SiLU internals with BF16 outputs. At the latent boundary the candidate rounds the initial cast and each scalar operation to BF16, using FP32 scalar constants. |
| Image | FP32 NHWC RGB, scaled and clamped to [0,1]. |

Stock MLX kernels supply internal Metal accumulators. The test
checked stage shapes and dtypes and observed finite, nonconstant
normalized images at all three fixture sizes. Visual comparison with
the BF16 references showed the green pear and pale plate, red paper boat
with reflection, and blue pitcher with three lemons and window light.

### Frozen trajectory misses and localization

| Boat stage | Metric | Measured | Frozen bound | Above bound |
| --- | --- | ---: | ---: | ---: |
| `denoiser_00` | Maximum absolute error | 0.2890625 | 0.2695041895 | 7.26% |
| `denoiser_00` | Cosine distance | 1.1113342000e-4 | 9.8058691242e-5 | 13.33% |
| `scheduler_00` | Maximum absolute error | 0.0131392479 | 0.0122502446 | 7.26% |
| `scheduler_00` | Cosine distance | 7.2841555010e-7 | 6.4599945754e-7 | 12.76% |
| `scheduler_00` | Maximum channel-relative L₂ | 0.0018326971 | 0.0017577685 | 4.26% |
| `scheduler_00` | P99 channel-relative L₂ | 0.0018131765 | 0.0017449289 | 3.91% |

All five boat text metrics passed. Against recorded BF16 conditioning,
frame and time, the boat denoiser still differed from its recorded output
by 0.2734375 maximum absolute error, 0.0247872383 RMSE, and
1.0808142972e-4 cosine distance. Using Engine conditioning increased
those values to 0.2890625, 0.0252542545 and 1.1113342000e-4. With the
recorded scheduler sample and signed velocity, the first update was
exact. The recorded noise-to-frame BF16 cast, denoiser time, prediction
negation, and final zero-delta update were verified at their captured
boundaries. Feeding the teacher-forced prediction into the Euler
step with the recorded sample still produced max absolute error
`1.2428998947e-2`, cosine distance `7.0430180010e-7`, and max/p99
channel-relative L₂ of `1.8480579742e-3` / `1.8146423960e-3`.
Those four measurements exceed the corresponding trajectory bounds.

The implementation follows the R1 order for 2 × 2 patches (row, column,
channel), caption and image alignment, image-first joint attention, and
BF16 projections with FP32 pair rotation. The first denoiser mismatch
persists on the recorded inputs. The investigation did not isolate an
individual Metal kernel or operation as its cause.

A separate host-side BF16 rounding check on the captured final scheduler
samples found a decoder input precision difference. Adding the FP32 shift
used by the candidate differs in 601/16,384 pear, 670/20,480 boat and
9,997/262,144 pitcher values. Rounding the shift constant to BF16 before
addition reproduces every captured decoder input word with the same
division and intermediate rounding. This boundary comes after the
failing stages. All raw decode and final image bars passed. The
investigation left pipeline math and frozen thresholds unchanged.

### Trajectory headroom by stage

Each cell gives the smallest remaining margin across that stage's five
metrics. Negative margins exceeded the frozen bar.

| Stage | Pear | Boat | Pitcher |
| --- | ---: | ---: | ---: |
| `text_encoder` | +13.43% | +10.07% | +3.52% |
| `denoiser_00` | +25.82% | -13.33% | +43.84% |
| `scheduler_00` | +25.82% | -12.76% | +43.84% |
| `denoiser_04` | +24.21% | +37.50% | +55.04% |
| `scheduler_04` | +18.92% | +36.51% | +65.16% |
| `denoiser_07` | +19.82% | +21.86% | +56.22% |
| `scheduler_07` | +19.87% | +28.63% | +54.84% |
| `scheduler_08` | +19.87% | +28.63% | +54.84% |
| `vae_decode` | +12.33% | +35.95% | +21.59% |
| `final_image` | +11.18% | +35.95% | +21.59% |

### Non-gating final denoiser

All five metrics were measured per case. The stage has zero sigma
delta in the following Euler update. Each row gives the measured
quantity followed by its per-case recorded diagnostic bound.

| Case | Max absolute | RMSE | Cosine distance | Max channel-relative L₂ | P99 channel-relative L₂ |
| --- | ---: | ---: | ---: | ---: | ---: |
| pear | 5.4453125 / 5.979847312 | 0.5686499981 / 0.6926920066 | 0.08065105707 / 0.09778953753 | 0.7742972725 / 0.9638770133 | 0.7632206545 / 0.947451798 |
| boat | 4.14453125 / 5.406260192 | 0.3950200321 / 0.4991444554 | 0.04708728572 / 0.06030302243 | 0.5947347252 / 0.7166883607 | 0.5801867711 / 0.705104091 |
| pitcher | 3.640625 / 8.852755129 | 0.3512811609 / 0.7741645453 | 0.03703473369 / 0.142806325 | 0.5422454734 / 0.9914110733 | 0.5291091853 / 0.9631518383 |

### Teacher-forced proposals

All 150 metrics were measured using the inputs in the G3a fixture,
including the non-gating `denoiser_08`. Every scheduler metric measured
exactly zero across the three cases. Each cell below gives the largest
distance across pear, boat and pitcher, then the proposed bound
(1.25 × that distance). These proposals await the user's freeze.

| Stage | Max absolute | RMSE | Cosine distance | Max channel-relative L₂ | P99 channel-relative L₂ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `text_encoder` | 8 / 10 | 0.1604529439 / 0.2005661799 | 4.338677027e-06 / 5.423346284e-06 | 0.05831677487 / 0.07289596859 | 0.04470078276 / 0.05587597845 |
| `denoiser_00` | 2.1796875 / 2.724609375 | 0.1095872057 / 0.1369840072 | 0.001936952373 / 0.002421190467 | 0.08007665999 / 0.100095825 | 0.08005321053 / 0.1000665132 |
| `scheduler_00` | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| `denoiser_04` | 1.4296875 / 1.787109375 | 0.01863423044 / 0.02329278805 | 8.673975495e-05 / 0.0001084246937 | 0.02123947885 / 0.02654934857 | 0.02069855242 / 0.02587319053 |
| `scheduler_04` | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| `denoiser_07` | 0.4765625 / 0.595703125 | 0.0125974479 / 0.01574680987 | 4.195246886e-05 / 5.244058607e-05 | 0.01377190931 / 0.01721488664 | 0.01375702066 / 0.01719627582 |
| `scheduler_07` | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| `denoiser_08` | 0.609375 / 0.76171875 | 0.0266339819 / 0.03329247737 | 0.0002080908539 / 0.0002601135674 | 0.03554308954 / 0.04442886193 | 0.03529129656 / 0.0441141207 |
| `scheduler_08` | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| `vae_decode` | 0.166015625 / 0.2075195312 | 0.003540747757 / 0.004425934697 | 1.899139362e-05 / 2.373924203e-05 | 0.006708896686 / 0.008386120858 | 0.006694726506 / 0.008368408132 |

The combined run reproduced all 315 logged Z-Image measurements from
the standalone run and reached a 29,565,120,528-byte peak in the MLX
allocator. The combined log with all per-case trajectory, diagnostic and
teacher-forced metrics is `build/g6b-combined.log`. The host-side
ordering check is recorded in `build/g6b-ordering.log`. This verification
covers the three pinned guidance-zero cases using realized noise and nine
evaluations. Serving, admission and seeded noise generation are outside
the milestone.

## G5b — FLUX.2 Klein 4B BF16

Candidate `8b84d4b7b44a0210014c3c38d0024d5ce4846a73`.
All **135 trajectory checks** and **120 teacher-forced checks** passed for
pear, boat and pitcher. All trajectory measurements reproduced at logged
precision. The two borderline passes were pear final RGB cosine
distance (0.74% headroom) and boat text encoder cosine distance
(3.40% headroom). No teacher-forced checks were borderline.

On 2026-12-06, the user approved changing the pear raw VAE cosine
distance bound from 0.004704911586340815 to 0.0061, rounded from 1.25
times the measured 0.0049132967742. The bounded investigation found no
documented precision departure and saw drift accumulate from text
conditioning through denoising. The pear raw VAE measurement has 19.45%
headroom under the amended bound. The user also froze the proposed
FLUX teacher-forced limits and made them gating for every case.
The [frozen file](tolerances.toml) is schema 4 and its SHA-256 is
`a3845c574b124396498e89dc1b060bf6a72556f45299ac13645939a8f35024b2`.

### Build and tiers

The run used the reference Apple M5 Pro Mac with 64 GiB, arm64 macOS
27.2.1 (26B131), Rust 1.99.1, Xcode 27.2 (27B52) and Metal 32023.922.
The production dependency used mlx-rs 0.34.0, mlx-sys 0.7.0, MLX C
`a341b4925024b88b2c593468f16e12f5e17315da` and MLX 0.32.2
`1f8e74e3f12f31365464a6867c6579f0e9b29d85`.

The CMake build ran with `tools/metal` prepended to PATH (ADR 0005)
and used the retained G1 native sources already under `build/`. The
verbose build log shows SDK-qualified Metal compile calls and linking
of the 183,870,464-byte `build/g5b-metallib/mlx.metallib`.
Its SHA-256 was
`d523d6022efced2817e305fdca37c325868f670d96487aaf24a6864bcda3c722`.
The model weights came from the verified G5a store, opened read-only.
[Build decision](../adr/0010-flux-bf16-pipeline.md).

| Tier | Check | Result |
| --- | --- | --- |
| Pure | `cargo fmt --check` | Passed |
| Pure | `cargo clippy --workspace --all-targets -- -D warnings` | Passed |
| Pure | `cargo test --workspace` | 26 passed, four ignored. Includes domain purity and per-channel metric math. |
| GPU | `RESUT_GPU_TESTS=1 cargo test -p resut-flux --test gpu -- --ignored --nocapture` | Passed synthetic BF16 matmul and Euler update on Metal. |
| Model smoke | `RESUT_GPU_TESTS=1 cargo test -p resut-flux --test model verified_store_smoke -- --ignored --nocapture` | Passed all three tokenizer checks and real-weight pear and boat execution. |
| Model acceptance | `RESUT_GPU_TESTS=1 cargo test -p resut-flux --test model g3a_reference_acceptance -- --ignored --nocapture` | Passed in 28.06 seconds using the documented native setup and schema 4. |

### Exact checks and paired visual comparison

| Case | Token IDs and mask | Positions, timestep/sigma arrays and recorded model times | Serialized noise | Engine compared with BF16 and FP32 references |
| --- | --- | --- | --- | --- |
| Pear, 256 × 256 | Bit-exact | Bit-exact | Bit-exact | All three show the same green pear, white plate and soft side lighting. The plate rim and fine fruit texture vary slightly. |
| Boat, 320 × 256 | Bit-exact | Bit-exact | Bit-exact | The paper boat, red hue, horizon and reflection agree. Small differences appear in the cloud and water texture. |
| Pitcher, 1024 × 1024 | Bit-exact | Bit-exact | Bit-exact | The blue ceramic pitcher, three lemons and sunlit window align. Fine lemon and table details and the window highlights vary. |

All acceptance images had finite, nonconstant RGB in [0,1] at the
requested dimensions. The paired review used full-size pear and boat
images and 512-pixel previews of the 1024-pixel pitcher images. The separate
two-case smoke run reported a peak of
15,212,992,866 bytes from MLX. This is an allocator measurement from
the smoke process. Admission planning belongs to G5c.

The primary G3a manifest matched its approved SHA-256
`7996601d271a67878815cf21d20ccc17ab1d14c7ef2cba6c1d338c466c8b6aba`.
All six input Safetensors files matched the manifest lengths and
SHA-256 hashes, and the BF16 digests also matched the tracked index.
The six PNGs used for comparison matched the manifest hashes.
Each exact BF16 noise sample was shared with the FP32 witness after
promotion. Reference noise is replayed from serialized samples.
Seed-to-noise parity is outside the demonstrated coverage.
Schema 4 run logs are in `build/g5b-frozen-v4/`. Earlier evidence is in
`build/g5b-acceptance.log`,
`build/g5b-visual-hashes.log` and `build/g5b-paired/`.

### Effective precision (MOD-004)

| Component | Observed storage or output | Explicit arithmetic boundaries |
| --- | --- | --- |
| Tokenizer and geometry | Integer IDs, key mask and positions | CPU tokenization and indexing |
| Text encoder | BF16 weights and conditioning | FP32 RMS reduction, BF16 normalized values before gains. FP32 rotary phases cast to BF16 before rotation. |
| Denoiser | BF16 weights, time input and velocity | FP32 sinusoidal features and rotary products. BF16 time MLP input. Stock MLX attention uses FP32 softmax. |
| Euler scheduler | FP32 timestep and sigma arrays. BF16 sample, velocity and returned update. | FP32 delta and multiply, BF16 rounded product, FP32 addition, BF16 rounding at return. |
| VAE | BF16 weights, packed latent boundary and raw RGB | FP32 group normalization and activation internals with BF16 outputs. |
| Image | FP32 NHWC RGB | FP32 scaling and clamp to [0,1]. |

The table records the checked shapes and dtypes at the executable
boundaries and the explicit widening in the implementation. Internal
Metal accumulators are selected by the stock MLX kernels.

### Frozen trajectory metrics

Each cell gives the measured distance, the frozen bound and the remaining margin.
The margin is 100 × (1 − distance / bound). A negative value exceeds the bound.
Borderline passes are within 5% of the bound.

| Case | Stage | Max absolute | RMSE | Cosine distance | Max channel-relative L₂ | P99 channel-relative L₂ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| pear | `text_encoder` | 135.7460938 / 169.6826172 (+20.00%) | 0.2020779735 / 0.2642227838 (+23.52%) | 6.227274588e-05 / 8.878214917e-05 (+29.86%) | 0.2190890917 / 0.2975064388 (+26.36%) | 0.1845932556 / 0.2437039534 (+24.26%) |
| pear | `denoiser_00` | 0.4612186551 / 0.5111245811 (+9.76%) | 0.05270511761 / 0.07217144806 (+26.97%) | 0.0005900546043 / 0.00088186167 (+33.09%) | 0.05128751599 / 0.06801565925 (+24.59%) | 0.05112919767 / 0.06282582632 (+18.62%) |
| pear | `scheduler_00` | 0.02103990316 / 0.02385646105 (+11.81%) | 0.002836941585 / 0.003779591933 (+24.94%) | 4.431244915e-06 / 6.29625059e-06 (+29.62%) | 0.00488333921 / 0.005595002839 (+12.72%) | 0.004514585564 / 0.005370513681 (+15.94%) |
| pear | `denoiser_02` | 3.376723766 / 4.396685958 (+23.20%) | 0.1520687551 / 0.1898966431 (+19.92%) | 0.008128605635 / 0.01013332664 (+19.78%) | 0.2172028927 / 0.2797139678 (+22.35%) | 0.1962044724 / 0.2472233196 (+20.64%) |
| pear | `scheduler_02` | 0.5963227004 / 0.7966729067 (+25.15%) | 0.03168239266 / 0.03957941116 (+19.95%) | 0.0008014645866 / 0.001000802929 (+19.92%) | 0.06148087655 / 0.0819414354 (+24.97%) | 0.06006872609 / 0.07634562545 (+21.32%) |
| pear | `denoiser_03` | 3.136538327 / 3.862079158 (+18.79%) | 0.1631474766 / 0.2007416124 (+18.73%) | 0.009342377208 / 0.01132628298 (+17.52%) | 0.2132954046 / 0.2674762537 (+20.26%) | 0.2059210253 / 0.2343755138 (+12.14%) |
| pear | `scheduler_03` | 2.810388446 / 3.522751182 (+20.22%) | 0.139441097 / 0.172140335 (+19.00%) | 0.01147127994 / 0.01401241099 (+18.13%) | 0.2313978668 / 0.2808023719 (+17.59%) | 0.2299276123 / 0.280471767 (+18.02%) |
| pear | `vae_decode` | 0.8181315660 / 1.151761077 (+28.97%) | 0.06086466028 / 0.06608472856 (+7.90%) | 0.004913296774 / 0.0061 (+19.45%) | 0.1087250355 / 0.1233068996 (+11.83%) | 0.1085275066 / 0.1229417643 (+11.72%) |
| pear | `final_image` | 0.409065783 / 0.5758805573 (+28.97%) | 0.03042035796 / 0.0330682619 (+8.01%) | **0.0007229284957 / 0.0007283294468 (+0.74%)** | 0.04742696925 / 0.05384060585 (+11.91%) | 0.04723632085 / 0.05357024169 (+11.82%) |
| boat | `text_encoder` | 135.7460938 / 169.6826172 (+20.00%) | 0.2173837972 / 0.2543834274 (+14.54%) | **7.632371785e-05 / 7.901172568e-05 (+3.40%)** | 0.2313270328 / 0.2730561666 (+15.28%) | 0.198507436 / 0.2313958327 (+14.21%) |
| boat | `denoiser_00` | 0.4494177997 / 0.7705923915 (+41.68%) | 0.04172314918 / 0.05428026379 (+23.13%) | 0.000461418204 / 0.0006122532512 (+24.64%) | 0.04790736364 / 0.07134254296 (+32.85%) | 0.04519526938 / 0.06805869199 (+33.59%) |
| boat | `scheduler_00` | 0.02068507671 / 0.03569951281 (+42.06%) | 0.002442019039 / 0.003138191027 (+22.18%) | 3.207438371e-06 / 4.23401623e-06 (+24.25%) | 0.003610933416 / 0.004406987618 (+18.06%) | 0.003518041086 / 0.004342530252 (+18.99%) |
| boat | `denoiser_02` | 0.8322819471 / 1.681025177 (+50.49%) | 0.05956372908 / 0.09289413485 (+35.88%) | 0.001375395751 / 0.002674250224 (+48.57%) | 0.08108820692 / 0.1327447265 (+38.91%) | 0.07790720634 / 0.1214124789 (+35.83%) |
| boat | `scheduler_02` | 0.1467339992 / 0.4126134887 (+64.44%) | 0.01276230726 / 0.02014925642 (+36.66%) | 0.000126221671 / 0.000251794068 (+49.87%) | 0.02084378124 / 0.03921510505 (+46.85%) | 0.01997136253 / 0.0352788865 (+43.39%) |
| boat | `denoiser_03` | 1.005568385 / 1.692999005 (+40.60%) | 0.07674636645 / 0.1281627106 (+40.12%) | 0.002192979976 / 0.004897890449 (+55.23%) | 0.1109827026 / 0.1990518125 (+44.24%) | 0.108243656 / 0.1851432934 (+41.54%) |
| boat | `scheduler_03` | 0.8329366446 / 1.268876195 (+34.36%) | 0.06012302611 / 0.1012108441 (+40.60%) | 0.002232177342 / 0.005069722909 (+55.97%) | 0.103752358 / 0.1906198846 (+45.57%) | 0.1019145209 / 0.1716873194 (+40.64%) |
| boat | `vae_decode` | 0.4159823209 / 0.8829585463 (+52.89%) | 0.01455237232 / 0.03203646635 (+54.58%) | 0.0005152977206 / 0.001939455476 (+73.43%) | 0.04242168357 / 0.07937348769 (+46.55%) | 0.04217195665 / 0.07924156458 (+46.78%) |
| boat | `final_image` | 0.2079911828 / 0.4420896247 (+52.95%) | 0.007265900574 / 0.01606025237 (+54.76%) | 7.446485842e-05 / 0.0002736350041 (+72.79%) | 0.01350451202 / 0.02881509189 (+53.13%) | 0.0134703971 / 0.02877042389 (+53.18%) |
| pitcher | `text_encoder` | 135.7460938 / 169.6826172 (+20.00%) | 0.2324519168 / 0.2816771762 (+17.48%) | 9.070995976e-05 / 0.0001047093628 (+13.37%) | 0.2551484579 / 0.3712723136 (+31.28%) | 0.2058573122 / 0.2594602107 (+20.66%) |
| pitcher | `denoiser_00` | 1.197065959 / 1.984014064 (+39.66%) | 0.08951612495 / 0.1508115646 (+40.64%) | 0.003329574013 / 0.007570117201 (+56.02%) | 0.1043475774 / 0.2021916789 (+48.39%) | 0.1028198198 / 0.1950422816 (+47.28%) |
| pitcher | `scheduler_00` | 0.03962931037 / 0.06507340819 (+39.10%) | 0.003336254858 / 0.005317938664 (+37.26%) | 5.891293263e-06 / 1.196936268e-05 (+50.78%) | 0.004892035281 / 0.008700922712 (+43.78%) | 0.004817487584 / 0.008340865822 (+42.24%) |
| pitcher | `denoiser_02` | 5.148471117 / 6.407790855 (+19.65%) | 0.2314716197 / 0.409249376 (+43.44%) | 0.02130264671 / 0.05324403715 (+59.99%) | 0.2682013424 / 0.4605657958 (+41.77%) | 0.2560163509 / 0.449880557 (+43.09%) |
| pitcher | `scheduler_02` | 0.8978304863 / 1.162019968 (+22.74%) | 0.03787388669 / 0.06917134899 (+45.25%) | 0.0009804337966 / 0.002615180185 (+62.51%) | 0.06141777264 / 0.1110521038 (+44.69%) | 0.06047026378 / 0.1073595037 (+43.67%) |
| pitcher | `denoiser_03` | 5.1851511 / 6.338485777 (+18.20%) | 0.2793412757 / 0.469036026 (+40.44%) | 0.02949924077 / 0.06654346795 (+55.67%) | 0.3149436475 / 0.4932353966 (+36.15%) | 0.3004150157 / 0.4891248986 (+38.58%) |
| pitcher | `scheduler_03` | 4.551879883 / 5.508841276 (+17.37%) | 0.2397541773 / 0.4144696795 (+42.15%) | 0.03000569216 / 0.07139931462 (+57.97%) | 0.3071347504 / 0.568053251 (+45.93%) | 0.3001643755 / 0.5587388457 (+46.28%) |
| pitcher | `vae_decode` | 1.746804357 / 2.115056217 (+17.41%) | 0.07693615029 / 0.1382029425 (+44.33%) | 0.007008931287 / 0.01817159928 (+61.43%) | 0.1214007567 / 0.241692054 (+49.77%) | 0.1213295465 / 0.2410477219 (+49.67%) |
| pitcher | `final_image` | 0.8734021783 / 1.057528108 (+17.41%) | 0.03846732996 / 0.06910694809 (+44.34%) | 0.001771827096 / 0.004594385888 (+61.43%) | 0.0668313333 / 0.1330622032 (+49.77%) | 0.06664277794 / 0.1324419146 (+49.68%) |

### Frozen teacher-forced metrics

The inputs and comparison outputs are the original BF16 reference tensors.
Each cell gives the measured distance and headroom against the bound below.

| Case | Stage | Max absolute | RMSE | Cosine distance | Max channel-relative L₂ | P99 channel-relative L₂ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| pear | `text_encoder` | 54 (+25.52%) | 0.1392016763 (+29.84%) | 4.416285064e-05 (+38.45%) | 0.1949960598 (+34.18%) | 0.1623624422 (+28.41%) |
| pear | `denoiser_00` | 0.134765625 (+73.46%) | 0.01205515395 (+67.20%) | 3.076939676e-05 (+93.14%) | 0.01294380901 (+74.07%) | 0.01212310468 (+74.91%) |
| pear | `scheduler_00` | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) |
| pear | `denoiser_02` | 0.09765625 (+92.97%) | 0.01043449682 (+55.65%) | 3.811943222e-05 (+78.30%) | 0.01239188099 (+57.30%) | 0.01184300278 (+58.13%) |
| pear | `scheduler_02` | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) |
| pear | `denoiser_03` | 0.09375 (+69.03%) | 0.01171159811 (+29.17%) | 4.807690755e-05 (+42.00%) | 0.01557749118 (+28.59%) | 0.01476762206 (+31.58%) |
| pear | `scheduler_03` | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) |
| pear | `vae_decode` | 0.08203125 (+53.97%) | 0.003424724472 (+25.63%) | 1.687483441e-05 (+20.00%) | 0.006475992359 (+20.00%) | 0.006458119521 (+20.00%) |
| boat | `text_encoder` | 53 (+26.90%) | 0.1360552676 (+31.42%) | 4.215360709e-05 (+41.25%) | 0.1759764989 (+40.60%) | 0.1499442446 (+33.88%) |
| boat | `denoiser_00` | 0.1171875 (+76.92%) | 0.01028531121 (+72.01%) | 2.792774472e-05 (+93.78%) | 0.01088042992 (+78.20%) | 0.01002063724 (+79.26%) |
| boat | `scheduler_00` | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) |
| boat | `denoiser_02` | 0.09375 (+93.25%) | 0.01140492228 (+51.52%) | 5.034278562e-05 (+71.34%) | 0.01544109567 (+46.79%) | 0.01495979428 (+47.11%) |
| boat | `scheduler_02` | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) |
| boat | `denoiser_03` | 0.1262207031 (+58.31%) | 0.01168983518 (+29.30%) | 5.085525628e-05 (+38.65%) | 0.01745237834 (+20.00%) | 0.01726583118 (+20.00%) |
| boat | `scheduler_03` | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) |
| boat | `vae_decode` | 0.05908203125 (+66.85%) | 0.002101625778 (+54.36%) | 1.119383576e-05 (+46.93%) | 0.005996452734 (+25.92%) | 0.005969231494 (+26.06%) |
| pitcher | `text_encoder` | 58 (+20.00%) | 0.158721239 (+20.00%) | 5.739986914e-05 (+20.00%) | 0.2369905575 (+20.00%) | 0.1814314509 (+20.00%) |
| pitcher | `denoiser_00` | 0.40625 (+20.00%) | 0.02939963599 (+20.00%) | 0.000359024652 (+20.00%) | 0.03993502032 (+20.00%) | 0.03865883861 (+20.00%) |
| pitcher | `scheduler_00` | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) |
| pitcher | `denoiser_02` | 1.111328125 (+20.00%) | 0.01882155885 (+20.00%) | 0.0001405470585 (+20.00%) | 0.02321639969 (+20.00%) | 0.02262659559 (+20.00%) |
| pitcher | `scheduler_02` | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) |
| pitcher | `denoiser_03` | 0.2421875 (+20.00%) | 0.01322835112 (+20.00%) | 6.631422355e-05 (+20.00%) | 0.01702051677 (+21.98%) | 0.01673763981 (+22.45%) |
| pitcher | `scheduler_03` | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) |
| pitcher | `vae_decode` | 0.142578125 (+20.00%) | 0.003683985292 (+20.00%) | 1.648189763e-05 (+21.86%) | 0.006088514676 (+24.79%) | 0.006080902233 (+24.67%) |

The user froze these bounds at 1.25 × the largest measured value across
the three cases for each metric and stage, using the proposed numbers
as recorded. Each positive bound below applies independently to each
case. The three sampled Euler updates require exact zero deviation.

| Stage | Max absolute | RMSE | Cosine distance | Max channel-relative L₂ | P99 channel-relative L₂ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `text_encoder` | 72.5 | 0.1984015487 | 7.174983643e-05 | 0.2962381969 | 0.2267893136 |
| `denoiser_00` | 0.5078125 | 0.03674954499 | 0.0004487808150 | 0.0499187754 | 0.04832354826 |
| `scheduler_00` | 0 | 0 | 0 | 0 | 0 |
| `denoiser_02` | 1.389160156 | 0.02352694856 | 0.0001756838231 | 0.02902049961 | 0.02828324449 |
| `scheduler_02` | 0 | 0 | 0 | 0 | 0 |
| `denoiser_03` | 0.302734375 | 0.0165354389 | 8.289277943e-05 | 0.02181547292 | 0.02158228897 |
| `scheduler_03` | 0 | 0 | 0 | 0 | 0 |
| `vae_decode` | 0.1782226562 | 0.004604981615 | 2.109354302e-05 | 0.008094990449 | 0.008072649402 |

### Independent review build follow-up

Native build candidate `314e311214ec9ab15146446e6cb63f33fb39548a`
addresses the independent clean-checkout build finding. It adds explicit
checksum-verified setup for CMake and the native sources, using the
Cargo-locked MLX C package. Both Cargo and CMake FetchContent ran offline
after the documented setup. The fresh `build/clean-target` CMake
configuration pointed to all five extracted source directories under the
native input lock's SHA-256-addressed path. The committed Metal wrapper
produced a Metal library with the same SHA-256 recorded above. The proof
ran on the same reference Mac and used only the
[README setup and test commands](../../README.md#development-checks).

| Tier | Fresh-target check | Result |
| --- | --- | --- |
| Pure | `cargo fmt --check` | Passed |
| Pure | `cargo clippy --locked --workspace --all-targets -- -D warnings` | Passed |
| Pure | `cargo test --locked --workspace` | 26 passed and four ignored, including the opt-in model acceptance test. |
| GPU | `RESUT_GPU_TESTS=1 cargo test --locked -p resut-flux --test gpu -- --ignored --nocapture` | Passed |

The model acceptance executable was built. The independent review
reproduced the pear miss on the original comparison candidate. The
implementation follow-up reused that recorded result and left the
pipeline, comparison and frozen file intact.

### Bounded pear precision investigation

Inspected the unchanged pipeline on candidate
`314e311214ec9ab15146446e6cb63f33fb39548a`. The investigation found
no arithmetic or precision departure specified by the handoff.

| Boundary | Spec audit |
| --- | --- |
| Qwen conditioning | Causal and key-validity masking, grouped query heads, RMS ε = 10⁻⁶, normalization rounded before gain, half-head RoPE pairing, FP32 phase construction and BF16 sine and cosine match the shared Qwen specification at lines 34–64. The captured teacher-forced conditioning still has a nonzero deviation. [Shared Qwen spec](../specs/qwen3-and-vae.md#qwen3-conditioning). |
| FLUX denoiser | Adjacent pairs on four 32-feature rotary axes, FP32 phase and rotation arithmetic, BF16 multiplication of model time by 1000, and FP32 sinusoidal features rounded at the time MLP input match lines 62–80. The signed gates, modulation and residual order match lines 84–119. RMS and affine-free LayerNorm use ε = 10⁻⁶. Exact schedules and recorded model times passed in the acceptance run. [FLUX denoiser spec](../specs/flux2-klein-4b.md#flux-denoiser-blocks). |
| Euler scheduler | The FP32 sigma difference multiplies the widened BF16 velocity. The product rounds to BF16, the addition to the widened sample is FP32, and the update rounds to BF16. This follows FLUX lines 35–39. Every recorded teacher-forced scheduler update had zero measured deviation. [FLUX stage spec](../specs/flux2-klein-4b.md#flux2-klein-4b-distilled-text-to-image-reference). |
| Packed VAE latent | The implementation adds 0.0001 to the running variance, takes the square root, multiplies by the packed latent, adds the running mean and unpacks the spatial groups (FLUX lines 14–17). Passing each recorded BF16 final scheduler output through this implementation reproduced the recorded VAE input bit-for-bit for pear (32,768 values), boat (40,960) and pitcher (524,288). [FLUX stage spec](../specs/flux2-klein-4b.md#flux2-klein-4b-distilled-text-to-image-reference). |
| VAE and RGB | The decoder uses population group normalization over space and 32 channel groups with ε = 10⁻⁶, applying gain and bias before the BF16 output. Convolutions, residuals, attention and upsampling follow the shared spec at lines 75–106. The handoff specifies raw BF16 and final FP32 RGB boundaries and leaves internal bias, activation and kernel rounding unspecified. On recorded pear raw RGB, the specified scale and clamp produced a maximum difference of 0.001953125 from the recorded final RGB. That difference occurs downstream of the raw VAE gate. [Shared VAE spec](../specs/qwen3-and-vae.md#vae-decoder), [G3 boundary precision](G3-reference.md#verification-contract), [G3 accumulator limits](G3-reference.md#limits). |

The targeted diagnostic ran on the reference M5 Pro using the same Metal
build and read-only G5a store. It verified the approved manifest and each
tensor file it used. It traced the unchanged pear trajectory through the
last scheduler update and compared the unpacked latent with the recordings.
The values below use the original BF16 reference as target. Teacher-forced
RMSE uses the exact recorded input for that stage, per G3 lines 178–191.
[Teacher-forced input definitions](G3-reference.md#teacher-forced-stage-checks).

| Boundary | Engine trajectory RMSE | Engine trajectory cosine distance | Teacher-forced RMSE |
| --- | ---: | ---: | ---: |
| Text conditioning | 0.1392016763 | 0.000044162851 | 0.1392016763 |
| Denoiser 00 | 0.0540238618 | 0.0006177302 | 0.0120551540 |
| Scheduler 00 | 0.0030509446 | 0.0000051258 | 0 |
| Denoiser 02 | 0.0701689519 | 0.0017260834 | 0.0104344968 |
| Scheduler 02 | 0.0160174901 | 0.0002048343 | 0 |
| Denoiser 03 | 0.0766002061 | 0.0020548330 | 0.0117115981 |
| Scheduler 03 | 0.0634092216 | 0.0023657796 | 0 |
| VAE input | 0.1123984467 | 0.0023539661 | 0 |

The first denoiser difference grows with Engine conditioning on the same
initial noise, and the sample diverges across later updates despite the
zero fixed-input scheduler error. The packed-to-spatial transform carries
that difference into the decoder. On the recorded BF16 VAE input, the
isolated Engine decoder measured cosine distance 0.000016874834 from
recorded BF16 raw RGB and 0.003783964914 from the FP32 raw RGB witness.
The original reference BF16-to-FP32 raw RGB distance was 0.003763929269.
These are fixed-input diagnostics. The previously recorded Engine
trajectory distance of 0.0049132967742 was the gating result under schema 3.
The recorded data localizes drift before decode and does not establish a
specific kernel or rounding operation as its cause.

The one investigation ended with product code, the comparison, margins,
teacher-forced proposals and frozen tolerances untouched at the time.
The investigation ran only the targeted diagnostics. Local receipts are
`build/g5b-investigation/probe.log` and
`build/g5b-investigation/isolated-vae.log`.

## G5c — Public FLUX generation

Candidate `0f4d7709706c5b113cc1d873a15a6133948d0c8b`. The reference host
was an Apple M5 Pro with 64 GiB, arm64 macOS 27.2.1 (26B131), Rust 1.99.1
and Xcode 27.2 (27B52). The session used the pinned
`tools/native/setup` and `. ./tools/native/env.sh`, with offline Cargo
builds and the retained verified model store opened read-only.

| Tier | Check | Result |
| --- | --- | --- |
| Pure | `cargo fmt --check` and standalone G1 draft formatting | Passed. |
| Pure | `cargo clippy --locked --workspace --all-targets -- -D warnings` | Passed. |
| Pure | `cargo test --locked --workspace` | 28 passed, five opt-in tests ignored. Included independent schema validation on live IPC/CLI, endpoint ownership, simultaneous start, stale-socket recovery, connection bounds, strict JSON and model-domain isolation. |
| GPU | `RESUT_GPU_TESTS=1 cargo test --locked -p resut-flux --test gpu -- --ignored --nocapture` | Synthetic BF16 matmul and Euler update passed. |
| GPU | Strict standalone `reference_gpu_oversize` using the [G1 command](G1-mlx-feasibility.md) | Child requested 41,747,103,744 bytes against a 41,747,087,360-byte buffer limit. It returned the synchronous size error, completed a matmul on the same stream and exited 0. |
| Model, public | `RESUT_GPU_TESTS=1 cargo test --locked --release -p resut --test daemon public_flux_daemon_acceptance -- --ignored --nocapture` | Passed AT-01 (FLUX), AT-03, AT-04 and AT-05 through `resut` and `resutd`. |
| Model, numerical | `RESUT_GPU_TESTS=1 cargo test --locked -p resut-flux --test model g3a_reference_acceptance -- --ignored --nocapture` | All 135 trajectory checks and 120 teacher-forced checks passed with frozen schema 4. |

The public model test verified the PNG signature and 256 × 256 dimensions.
The macOS image utility identified the file as PNG. Separate requests reused one resident model load. One active job
and two waiting jobs filled the test queue, and the next submission
returned `queue_full`. Cancellation was durable for both queued and running
jobs. A client disconnected after the queued event, and its job
succeeded. A later CLI job succeeded after running cancellation. Stop
drained a queued job and removed the socket. After a controlled kill
of the isolated daemon, the active and queued jobs became `interrupted`
on restart. The previously committed PNG, typed request, effective
settings and original build identity survived restart.

For AT-05, the estimate included all 14,078,577,094 converted weight
bytes. At the test budget of 19,327,352,832 bytes, the 1024 × 1024
request's estimated peak was 24,153,295,302 bytes and admission refused it.
The 256 × 256 request's estimated peak was 16,194,603,462 bytes. Invalid
dimensions, precision and step count created no jobs. The valid requests
that followed succeeded. Retention and OS pressure responses were
implemented, with physical memory pressure, disk-full and retention
exhaustion left outside this acceptance run.

The sanitized spec describes a seeded CPU normal draw and provides
serialized noise, with no reference seed-to-bytes algorithm. The public
CLI uses the [explicit Engine mapping](../adr/0012-flux-memory-and-seed.md).
Independent submissions with seed `000000000000002a` generated a bit-identical
PNG, with SHA-256
`03355bb3d520294e141e9254b53c107001e435b8eb4d77feeedbd2e18fc49097`.
A different seed produced a different PNG. G3a numerical comparison
continues to use the serialized samples.

The borderline G3a passes reproduced at logged precision. Pear final RGB
cosine distance was `7.2292849574e-4` against `7.2832944684e-4`
(0.74% headroom). Boat text-encoder cosine distance was
`7.6323717846e-5` against `7.9011725679e-5` (3.40% headroom).
Pear raw VAE cosine distance was `0.0049132967742` against `0.0061`
(19.45% headroom). The schema 4 tolerance file retained SHA-256
`a3845c574b124396498e89dc1b060bf6a72556f45299ac13645939a8f35024b2`.

This milestone exposes one pinned BF16 model and a managed PNG store.
Live model list and inspect use cached metadata and residency state.
Full verification runs at model load, and offline model inspection retains
its integrity checks. External cold/warm timing and memory measurement
belongs to the reviewer using the [public pear workload](../../README.md#generate-the-pear-workload-through-the-cli).
Local command logs are under `build/g5c-*.log`.

### G5c review fixes

Candidate `39057e7a205ec36f7b5ebfde5394de72cffc57bb` addresses B1 (RUN-005)
and N1 from Claude's review of `0f4d770` and `c1a301c`. On the same
M5 Pro with 64 GiB, the release CLI ran the four-step pear request at
three sizes using the default 48 GiB admission budget.

| Request | Model residency | Measured MLX job peak (bytes) | Estimated admission peak (bytes) | Measured MLX model-load peak (bytes) |
| --- | --- | ---: | ---: | ---: |
| 256 × 256 | Cold | 14,988,231,778 | 16,194,603,462 | 14,078,506,566 |
| 1024 × 1024 | Resident | 23,371,775,840 | 24,153,295,302 | — |
| 1536 × 1536 | Resident | 34,953,641,824 | 47,976,942,022 | — |
| 256 × 256 after 1536 × 1536 | Resident | 14,988,231,778 | 16,194,603,462 | — |

The public model test asserts a measured `high_water` observation from
`mlx_allocator` and checks that the peak falls within the estimate at
each admitted size. The cold job includes the load phase in its job
peak and reports the load peak separately. The resident 256 × 256 job
after the larger request reproduced the smaller peak. The MLX counters
cover allocator-tracked active bytes. macOS process footprint uses a
different scope. The 2048 × 2048 request returned `resource_refused`
before a job was created. Its conservative estimate was 106,697,198,022
bytes (about 107 GB), beyond physical memory on this host.

The new pure CLI test reproduces the former runtime-root failure and
checks the private-path diagnostic for both runtime and data root
overrides with a symlinked component. Neither override creates a
directory through the symlink.

| Tier | Check | Result |
| --- | --- | --- |
| Pure | `cargo fmt --check` and `cargo clippy --locked --workspace --all-targets -- -D warnings` | Passed. |
| Pure | `cargo test --locked --workspace` | 29 passed, five opt-in tests ignored. |
| Model, public | `RESUT_GPU_TESTS=1 cargo test --locked --release -p resut --test daemon public_flux_daemon_acceptance -- --ignored --nocapture` | Passed, including the measured peaks, admission refusal and existing daemon lifecycle checks. |

The G3a comparison stands on the verified `0f4d770` result. The pipeline
math, fixtures and frozen tolerances are unchanged. The external
cold/warm timing and process-memory measurement remains with the
reviewer. Local command logs are under `build/g5c-review-*.log`.
