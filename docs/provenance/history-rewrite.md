# History rewrite of 2026-12-08

Before public release, the whole history was rewritten to remove absolute local
paths from tracked files. The only content change in every rewritten commit is that
the workspace prefix was replaced by `../`. Commit hashes recorded in this
repository before that date refer to the old history; this table maps them.

| Old | New | Subject |
| --- | --- | --- |
| `008cb07` | `2b97a58` | Verify G1 Rust and MLX on the reference Mac |
| `01590a1` | `a424226` | Record R2 round 2 sanitization review approval |
| `03e7353` | `37447eb` | Bound shared allocator cache to 384 MiB |
| `094c7c7` | `81f13fb` | Record G6c review approval and external measurement |
| `0a9285d` | `50bf019` | Record G8a daemon baselines for both BF16 models |
| `0b40695` | `fa6463d` | Record G6b review investigation and revised acceptance evidence |
| `0c2e95c` | `838ca94` | Close G7a acceptance: Benchmark M10 validated revision 2 bundles |
| `0e8e312` | `db53342` | Implement the pinned Z-Image-Turbo BF16 pipeline |
| `0f4d770` | `2e3d831` | Verify persisted requests by their typed values |
| `107b498` | `3046ffe` | Require synchronous oversized Metal allocation rejection |
| `12611c8` | `ab4087f` | Implement G7a store, evidence and lifecycle interfaces |
| `12c3269` | `c4eaf25` | Implement the pinned FLUX BF16 pipeline and reference runners |
| `12f6002` | `f472c5a` | Plan development milestones G4, G5a, G5b, G5c |
| `1d1ae29` | `8466e68` | Expire queued jobs while inference is active |
| `1ed1e86` | `187e8e9` | Declare G8a acceptance thresholds before measurement |
| `1fc18a1` | `11e315e` | Run pinned FLUX generation through the local daemon and CLI |
| `2165041` | `9bee3d8` | Merge plan: milestones G7-G8 approved by the user |
| `219e41f` | `254aeeb` | Record G7a review follow-up and pure checks |
| `23e967a` | `c00dad4` | Record the GPU lock overlap and its assessment (open item 10) |
| `25d0e26` | `5eeb5f2` | Record G8a acceptance and hand off candidate for review |
| `26ba1ad` | `3f8151f` | Record G3 sanitization review and freeze findings |
| `26f3e86` | `8e1a12d` | Record user approval of milestones G7-G8 and decisions D1-D3 |
| `28a9cbd` | `dc3afd1` | Record G5b verification and the missing reference handoff |
| `30485c9` | `f2ac4fa` | G3a: record replay verification and pending tolerance freeze |
| `314e311` | `006a658` | Pin and document the offline native MLX build setup |
| `37f7d7f` | `0177c44` | Record G6b frozen-bar misses and teacher-forced proposals |
| `39057e7` | `cced9aa` | Report per-job and cold-load MLX memory peaks |
| `3a25dd6` | `b871896` | Remove absolute local paths and forbid them in tracked files |
| `3a896f0` | `c212ee1` | Record G7a candidate and verification for review |
| `3ad7997` | `5d53e94` | Add the pinned Z-Image-Turbo bundle to the offline store |
| `3b75b0c` | `fb75efb` | Select Z-Image rounding from isolated G3a comparisons |
| `3bffe56` | `4be4f73` | Verify the staged G3a manifest and reference tensors |
| `3d2301e` | `ded5c1e` | Record G8a baseline blocker and implementation provenance |
| `3ef93c6` | `039a5ed` | R1: record handoff hashes and request independent review |
| `425405d` | `6d8d37c` | Plan G6: Z-Image-Turbo store, pipeline and serving milestones |
| `43e8db8` | `1459f0b` | Mark R3 research candidate ready for sanitization review |
| `44864da` | `9319f90` | Record G5a review: approved |
| `4b0e02a` | `ec6d43f` | PLAN: G8a in progress |
| `4c48403` | `fd9801f` | Serve both pinned models with residency-aware daemon admission |
| `4e5b936` | `a931262` | Keep job connections available during measurement leases |
| `56c889d` | `298c7e8` | G3: capture MPS reference evidence and propose stage tolerances |
| `58f393e` | `cdf614b` | Scope revision 2 job identity to Engine producers |
| `5ac8f74` | `6ce43a4` | G3: record candidate for user tolerance freeze |
| `5ba5368` | `b57c39e` | Record G3a and R1 reviews: approved |
| `5c3610e` | `c10e393` | G0: clean-room process and license inventory (approved) |
| `5c94c6b` | `764b972` | Apply the approved G6b schema 5 tolerances |
| `614ad22` | `caceb2c` | G3a: capture 1024px references and amend tolerance proposal |
| `61e898a` | `360c2c2` | Merge m/g5c-daemon-cli: first FLUX image through the public daemon and CLI (approved) |
| `628efde` | `93b3aa1` | Record G4 candidate for independent review |
| `65c621f` | `616d008` | Extend the public-release rule to personal and environment details |
| `6762f7a` | `9094e62` | Explain symlinked daemon root failures |
| `69b4383` | `e8d4555` | Plan G6c start, R2 FP32 research and G6 closure condition |
| `6c6e245` | `11e2d57` | Merge spike/g3a and spike/r1: per-case tolerance proposal and block-level specs (approved) |
| `722222d` | `47fc99e` | Merge m/g5a-model-store: offline FLUX.2 Klein 4B model store and conversion (approved) |
| `7560b2e` | `d567a33` | Record G6a review: approved |
| `7574f5a` | `c71dd0e` | Import and convert the pinned FLUX.2 Klein model offline |
| `7765ec8` | `05c78c9` | Record G6b review approval |
| `776f0bd` | `c5e3197` | Merge R2 round 2: bound the TF32-disabled Z-Image FP32 residual |
| `779d4d8` | `829d0ff` | Map sealed Klein BF16 text weights with full admission accounting |
| `7a737d8` | `777727e` | Record the clean native build verification for G5b |
| `7c7e9c5` | `4bc95a1` | Merge G7a: store, evidence and lease interfaces |
| `7cdb184` | `ffe1748` | Provide a repository-local Metal compiler wrapper |
| `801c161` | `d5df9c4` | Merge revised G3a and align the R1 Z-Image handoff |
| `84480ed` | `c16464d` | Record R2 sanitization review approval |
| `8970c73` | `e1ac6d0` | Keep the mapped weight loader in the Klein adapter |
| `8b84d4b` | `da50b98` | Apply the approved G5b tolerance freeze and gate teacher-forced results |
| `8d2add3` | `3ddf921` | Mark R2 ready for sanitization review |
| `91f0716` | `65c854f` | Propose milestones G7a-G8c and R3 for user approval |
| `932b6e2` | `cec1e96` | G3: prepare pinned reference oracle and document model contracts |
| `98dd4fa` | `99bfa2c` | R1: specify model blocks and audit checkpoint tensor roles |
| `990ea0a` | `a81d040` | Preserve the shared GPU lock inode in Engine commands |
| `9a776de` | `8c8fbeb` | Record G5c review: approved |
| `a08c410` | `03c3518` | Record G6c verification and request independent review |
| `a0d9637` | `a4bb023` | Record G4 review: approved |
| `a5e96d7` | `3f9697a` | Merge spike/g1: Rust + MLX feasibility (approved) |
| `a621938` | `61f3562` | Mark G1 candidate ready for independent review |
| `a680127` | `a680127` | Set up repository: requirements baseline, agent workflow and plan |
| `a7e495e` | `fce4ade` | Record G5b review: approved |
| `ae134e2` | `cb41a65` | Record G6b bisect and remaining frozen boat misses |
| `aee6190` | `e3b5fe6` | Remove absolute local paths and forbid them in tracked files |
| `b66b62d` | `0d66e76` | Record G1 review: approved with follow-ups |
| `be8addc` | `7adbb51` | Merge G6c: serve Z-Image and FLUX through one daemon with residency-aware admission |
| `bf0a135` | `8af9953` | Record the bounded G5b pear precision investigation |
| `c0658dc` | `ca21802` | Bound the TF32-disabled Z-Image FP32 witness residual |
| `c0d469d` | `c3491e0` | Merge R2: Z-Image FP32 witness gap and decoder-shift spec |
| `c121495` | `f61eea8` | Document Z-Image FP32 witness precision and BF16 boundaries |
| `c1a301c` | `e2e0d7d` | Record passing G5c acceptance and mark candidate for review |
| `c31e7df` | `1ef407a` | Reject positional structs throughout strict JSON decoding |
| `c5b8643` | `9330b49` | Close G6 after the user accepted the R2 FP32 residual |
| `c64c559` | `d4d78bc` | Add isolated daemon memory and timing measurement procedure |
| `c696228` | `36ae82c` | Merge G6b: Z-Image-Turbo BF16 pipeline matches the reference |
| `ce50c9a` | `41b2171` | Record revised R1 handoff for independent review |
| `ce9c36e` | `f96db4f` | Record revised G3a handoff for tolerance freeze |
| `cebf122` | `fd5446d` | Match captured Z-Image denoiser and decoder rounding |
| `cecfda4` | `3271c7a` | Record passing G5b schema 4 acceptance for review |
| `d093eaa` | `de6a3d6` | Record passing G6b schema 5 acceptance |
| `d0ed3bc` | `7fd929f` | Record G6a model store acceptance and Metal verification blocker |
| `d606bde` | `1d126ac` | Choose Z-Image BF16 reference and scope tolerance bars per case |
| `d6a8f77` | `c4cba58` | Freeze G3 tolerances (user decision 2026-12-06) |
| `d6b327d` | `16e875e` | Record R3 sanitization review and merge; bars await the user's freeze decision |
| `d7e7505` | `e0f8bde` | Record G5a candidate and offline acceptance for review |
| `deb3d23` | `0392ed3` | Add open item: clone store imports instead of copying |
| `e11cd4e` | `4e5b2f1` | Merge spike/g3: reference fixtures and proposed tolerances (sanitization approved; freeze pending) |
| `e1621df` | `5bf5433` | Merge m/g4-contracts: public contracts and workspace foundation (approved) |
| `e24d148` | `b9f3958` | Define revision 1 public contracts and conformance fixtures |
| `e3afa96` | `c84c365` | Record the revised G5a candidate for independent re-review |
| `e47a747` | `897f8da` | Record the G5b frozen VAE miss and measured stage proposals |
| `e4d40d4` | `df3cdd8` | Plan G3a tolerance amendments and R1 block-level specs |
| `e76c593` | `321e6fd` | Record R3 quantization reference profiles and proposed bars |
| `e9052d5` | `d1a299b` | Merge R3: quantization reference bars (proposed, sanitization review passed) |
| `eb78cd2` | `b1fc31a` | Merge m/g5b-flux-pipeline: FLUX.2 Klein 4B BF16 pipeline matches the reference (approved) |
| `f178e13` | `3dfcba0` | Decode contract JSON as objects with unique members |
| `f4e2529` | `fe64a92` | Mark R2 round 2 ready for sanitization review |
| `f51e97e` | `988e382` | Record user approval of the G6 plan and start G6a |
| `f8823ee` | `ffbfd2f` | Consolidate completed milestone records out of PLAN.md |
| `fa12945` | `991f070` | Merge m/g6a-zimage-store: pinned Z-Image-Turbo bundle in the offline store (approved) |
| `fc662be` | `9e9bf92` | Record G5c review fixes and measured memory peaks |
