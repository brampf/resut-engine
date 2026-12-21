# Qwen-Image-2.1 · single-image text conditioning and generation

**Q1 research candidate for 0.4.0.** [Base release][card] `Qwen/Qwen-Image-2.1@d26bb61231c349cf6b7896fa83353113880e1ba3`. One prompt, one image. [Reference evidence and corrected language attention](../validation/Q1-qwen-image-reference.md) · [tensor roles](qwen-image-2.1-tensor-roles.tsv) · [cache pins](qwen-image-2.1-assets.json) · [exact inputs](../../tests/fixtures/reference/qwen-image-2.1-inputs.json) · [research-only rights](../provenance/license-inventory.md#q1--qwen-image-21).

## Read first · reuse and differences

| Compared with | Same | Changed | New for this profile |
| --- | --- | --- | --- |
| [FLUX 3 Image Klein](flux3-image-klein.md) | Qwen3-VL language path, 36 configured blocks, text RoPE base 5 million, one token per 16 × 16 pixels, positive-only Euler, FP32 decode | 4096-wide final pre-norm state instead of eight 2560-wide taps. No padding to 80. 64 features per latent. 40 source times, no destination embedding or fixed 6.93 shift | System turn, dropped prefix, time-independent causal text inside every denoiser block, reusable prefix keys and values |
| [FLUX.2 Klein 4B](flux2-klein-4b.md) | Source time cast before division, velocity sign, gated feed-forward | No 512-slot contract, three taps, 2 × 2 channel packing, dual stage or four-axis rotation. Resolution shift uses different anchors and a terminal stretch | 32 shared-stream blocks, two serial residuals with bounded gates and scale-only modulation |
| [Z-Image-Turbo](z-image-turbo.md) | Valid text selection, three denoiser axes, explicit frame dimension at decode | Text comes first, no learned padding or refiners, no velocity negation or time reversal, no zero-length update | Centered spatial coordinates, one joint causal/bidirectional attention pattern, no patch assembly |
| [Shared Qwen3 and VAE](qwen3-and-vae.md) | Matrix, rotation, GQA, RMS and SiLU conventions, middle spatial attention between two residuals | Language widths 4096/12288, all 36 blocks active. Replace the shared decoder, normalization and latent statistics | Single-frame 16× decoder, per-pixel channel normalization, stage shortcuts, FP32 RGBA |
| [ADR 0031](../adr/0031-hugging-face-cache.md) | Pinned complete cache verification, independent active ranges, stored precision | Largest active tensor now 1,244,659,712 bytes. Revisit temporary and residency budgets | Separate research/evaluation license. Acquisition policy needs owner review |

Exclude editing, image conditioning, LoRA, Turbo and rewriting. Arithmetic below describes Diffusers 0.43.0 and Transformers 5.27.1 with the selected precision profile. See the validation record for measured hardware scope and limitations. Numbers in brackets denote logical shapes. Batch is one. Projection matrices are [out,in]. Use the shared definitions of population variance, rotary pairs, activation and attention.

## Profile and geometry

Use **40 steps, true CFG scale 1, no negative prompt**, with the publisher's base weights. The [card][card] demonstrates this count at **2048 × 2048** and leaves guidance at the pipeline default. This is the recommended quality baseline, without evidence of a universal optimum. The library's omitted-size fallback is 1024 square. Request dimensions explicitly. Recommend exposing only the published count and inactive guidance initially. Exclude custom schedules, other scales and negative inputs from that profile. No learned guidance embedding.

The pipeline warns and floors each positive side to a multiple of **32**. For Engine, require exact multiples of 32 within 256–2560 and W·H ≤ 4,194,304. Reject unsupported requests with the constraint. For example, 272 × 288 becomes 256 × 288 upstream. The 16-aligned Engine range alone cannot guarantee shape preservation. This is a proposed model-specific capability. No aspect-ratio filter beyond these bounds was found in the text path. Geometry does not establish quality, speed or memory admission.

| Published W × H (also transposed) | Pixels | Within Engine cap |
| --- | ---: | --- |
| 2048 × 2048 | 4,194,304 | Yes, exactly |
| 2400 × 1792 | 4,300,800 | No, area |
| 2528 × 1696 | 4,287,488 | No, area |
| 2752 × 1536 | 4,227,072 | No, area and side |

Let h = H/16, w = W/16 and S = hw. Both latent sides are even, S ranges from 256 through 16384 subject to the grid. One unpatched latent cell per token, patch size 1. The library groups four image slots for **metadata only**. Row-major packed [1,S,64] entry (0,rw+c,k) comes from spatial channel k at (r,c). Neither subpixel permutation nor a learned patch merge occurs.

Initial noise is independent standard normal with no offset or multiplier. The pipeline requests model dtype directly in contiguous [1,1,64,h,w] order (batch, frame, channel, row, column). The oracle uses a fresh seeded PyTorch CPU generator, **drawing BF16 directly** before packing. A float draw rounded afterwards can differ. The FP32 witness promotes the realized packed BF16 values. Replay the samples, since seed equality across generators does not imply sample equality.

## Text contract

The [processor bundle][processor] uses Qwen3VLProcessor with Qwen2 byte BPE. Apply the bundled `processor/tokenizer.json` to this entire string once. Here `\n` means LF, including the final one. Substitute the literal request for `{caption}`. An empty string becomes a single ASCII space. Keep all other whitespace.

```text
<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n<|im_start|>user\n{caption}<|im_end|>\n<|im_start|>assistant\n
```

Use NFC, bundled regex splitting, byte-level mapping without automatic prefix space, and bundled added-token recognition. No automatic chat rendering, reasoning turn, extra BOS/EOS, assistant body, pictures or media grids. Tokenization can merge across whitespace boundaries. The system prefix has **14** IDs, in order 151644, 8948, 198, 1092, 30782, 408, 323, 23643, 279, 3897, 9934, 13, 151645, 198. The usual user opening is 151644, 872, 198 and the suffix is 151645, 198, 151644, 77091, 198.

- Start/end of message are 151644/151645, end also serves as EOS. End-of-text 151643 is padding and the configured BOS. A literal occurrence remains valid. Vision start/end/pad are 151652/151653/151654. Reject image/video placeholder IDs 151655/151656 in a text-only request, as the processor requires matching media. Preserve the remaining bundled mappings.
- For n rendered tokens use int64 IDs and mask [1,n]. The processor requests left padding to longest. With one request every mask entry is one, multimodal type IDs are zero, and absolute positions are 0…n−1. No previous cache. Causal attention permits key j for query i if j ≤ i and key j is valid. Remove invalid rows after encoding, then discard the first 14 **valid** states. They influence the retained states. Retain the user wrapper and assistant prefix. T = n−14. No padding, pooling or further norm. The resulting all-valid mask can be absent, and the text image-slot mask is all false.
- Processor and language config advertise 262144 positions. The pipeline supplies no truncation or lower tokenizer cap. The limiting table belongs to the denoiser. Positive positions 0…8191 are followed physically by −1024…−1. The image frame uses T itself. T = 8192 aliases −1024, T = 9215 aliases −1 and T = 9216 indexes past the table. These are failure modes. **Recommend T ≤ 8191** (n ≤ 8205) plus ordinary resource admission. Reject over-limit input before inference and report the count. No silent clipping. No quality claim up to that limit.

### Language network

[Config][text] specifies 151936 embedding rows of width 4096, 36 causal blocks, no sliding window, no dropout. All linear projections are bias-free. Each block adds attention of a pre-normalized input to the input, then adds a feed-forward result from the independently normalized intermediate sum. Both RMS gains have width 4096 and ε = 10⁻⁶.

Q maps to 4096, K and V to 1024 each. Reshape to 32 query and eight KV heads of width 128, query head a using KV head floor(a/4). Apply separate learned length-128 RMS gains to Q and K with ε = 10⁻⁶. Values are unchanged. Qwen3-VL interleaves sections (24,20,20) but all three position axes agree on text. Rotate split-half pairs j,j+64 by p·5000000^(−j/64), j = 0…63 at absolute position p. Softmax scale 1/√128. Concatenate heads in order and project to 4096. The MLP maps to two 12288-wide vectors, multiplies SiLU(gate) by up, and projects down to 4096.

**Causality check (Q1 follow-up).** Apply visibility per individual query row, including the 14 system positions that will later be discarded. For a single unpadded prompt, the allowed matrix is lower triangular including its diagonal. With zero Q and K and values equal to their slot numbers, output row i must equal i/2. For length 37 the first four rows must be 0, 0.5, 1, 1.5. A four-row group sharing one visibility boundary leaks future tokens. The corrected MPS oracle uses an explicit boolean matrix with true meaning visible, while keeping BF16 Q, K, V and attention output. An equivalent causal kernel is valid. This requirement concerns language attention. The denoiser retains its separate visibility rule below.

Take the output of block **35** (zero-based) **before** the model's terminal RMS. The pinned Transformers wrapper can expose a normalized last state. The reference pipeline neutralizes that norm. No logits or visual injection. Text conditioning is [1,T,4096] BF16 in the primary run. Omit the terminal RMS, untied logits head, patch and position tables, all 27 visual blocks and all visual mergers. Keep the token embedding and every language block.

## Schedule and integration

The pinned [scheduler configuration][schedule] uses deterministic flow-matching Euler. No custom sigma list is set in the [model index][index]. For N = 40 and i = 0…N−1,

```math
\mu=0.5+(S-256)\frac{0.9-0.5}{8192-256},\quad
u_i=1-i/N,\quad z_i=\frac{e^\mu}{e^\mu+(1/u_i-1)},\quad
a=\frac{1-z_{N-1}}{1-0.02},\quad
\sigma_i=1-\frac{1-z_i}{a},\quad t_i=1000\sigma_i.
```

**Extrapolate** beyond 8192. Only S matters. For S = 256, 320, 4096, 16384 the shifts are respectively 0.5, 0.50322580645, 0.69354838710, 1.31290322581 (rounded here). The source grid is host double linear spacing from 1 through 1/N inclusive, cast to FP32. Form the slope and intercept in double, evaluate exp in double and round to FP32 for array arithmetic. Round each reciprocal, subtraction, sum, quotient and product separately in FP32, including the terminal stretch with FP32 0.98. Append σ₄₀ = 0 with no corresponding evaluation. The five fixtures end at σ₃₉ = 0.019999980926513672 before zero. The [inputs](../../tests/fixtures/reference/qwen-image-2.1-inputs.json) include exact arrays.

Let B denote model rounding, BF16 for the primary and identity on FP32 for the witness. The denoiser receives **B(B(tᵢ)/1000)**. Predict positive velocity v at xᵢ. For the MPS reference, Δσ = σᵢ₊₁ − σᵢ in FP32 and xᵢ₊₁ = B(FP32(xᵢ) + B(Δσ·FP32(v))). **Keep Δσ in FP32 through the product.** Round the product to BF16 before the widened addition in the primary run. The miniature CPU scheduler instead matches a BF16-rounded scalar. That CPU-specific rounding must not set the Engine target. The [measured comparison](../validation/Q1-qwen-image-reference.md#solver-precision-check) distinguishes these cases. Never derive Δσ from rounded model inputs. No sign change, extra noise, clipping, correction, rescale or normalization. Step 39 contributes and gates.

The library accepts alternative positive integer counts. The stretch needs N ≥ 2 for a usable grid. N = 1 produced a nonfinite schedule. Very large counts and alternate quality are unverified. Optional true CFG requires both g > 1 and a supplied negative request (including the empty string). Otherwise there is only one prediction. For active CFG, encode the negative separately by the same rules, maintain separate prefix caches and use v₋ + g(v₊ − v₋) in model dtype. No norm matching, threshold or additional guidance. This optional behavior is outside the proposed Engine profile.

## Denoiser

[Configuration][dit] gives 32 consecutive single-stream blocks, width D = 4096. Every linear map is bias-free. Layer norms are centered, affine-free, ε = 10⁻⁶. No inference dropout. All maps are per token except attention and shared time conditioning.

### Inputs, positions and time

The image entry maps 64 → D. The text entry normalizes each retained vector by RMS with ε = 10⁻⁶ and effective gain **1 + stored weight**. Two D → D maps surround tanh-approximate GELU, 0.5x(1+tanh(√(2/π)(x+0.044715x³))). Use text rows first, then image rows. The compact boolean slot mask [1,T+S/4] has T false followed by S/4 true. Each true represents four consecutive packed image tokens. The full sequence has T+S rows. The only image shape is (1,h,w).

Three ordered rotary axes have widths (16,56,56), base 10000. For text row l after dropping the prefix, coordinates are (l,l,l). For image token rw+c they are (T,r−h/2,c−w/2). Within each axis of width d rotate **adjacent** pairs 2j,2j+1 by p·10000^(−2j/d). No subpixel offsets. The first image location at native size is (T,−64,−64), the last (T,63,63).

Let a be the model-facing source time for the image and **zero** for text. Form 128 angles 1000·FP32(a)·exp(−log(10000)j/128), j = 0…127. The 256 features are all cosines then all sines. Round to model dtype before the first map. E(a) is 256 → D → D with SiLU between. E(0) is a learned response. The same D → 4D matrix on SiLU(E(a)) supplies every block with four contiguous D-vectors in order attention scale, attention gate, MLP scale, MLP gate. Broadcast the appropriate row over its modality. There are no shifts or independent block coefficients.

### Attention, residuals and head

`causal_condition=true` fixes text modulation at time zero and allows reuse. The mask is block-causal. Text query l sees only text keys 0…l. Each image query sees all text and all image keys, including later raster positions. No triangular constraint inside the target image. With the flag disabled the reference uses current time for both modalities and rejects prefix caching. The segmented visibility rule still applies. Keep the pinned flag.

Write L for the corresponding layer norm, s and g for the two scales and gates indexed by branch, and x for a block input. All products below are elementwise apart from learned projections.

```math
y=x+\tanh(g_A)\odot A((1+s_A)\odot L_1(x)),\qquad
x'=y+\tanh(g_F)\odot F((1+s_F)\odot L_2(y)).
```

- A uses three distinct D-square maps to Q,K,V. Split each into 32 consecutive 128-wide heads. Q and K each have a separate learned per-feature RMS gain shared across heads, ε = 10⁻⁶, ordinary gain without the text entry's +1. Rotate normalized Q and K as above. V has neither operation. Apply softmax over eligible keys to QKᵀ/√128 per head. Concatenate attended values and apply a D-square output map.
- F uses separate D → 12288 gate and value maps. Its output is the 12288 → D projection of SiLU(gate) times value, with multiplication **before** projection.
- On the first prediction retain each block's rotated text K and unmodified text V, logical shape [1,T,32,128] each. Subsequent predictions can compute only the image rows with that block's prefix prepended to its image K,V. Keep the original text length and coordinates. No previous target keys survive. A full uncached forward is mathematically equivalent. Use a fresh cache per request and branch.
- The head multiplies affine-free LN of each final image state by 1 plus a separate D-square projection of SiLU(E(a)). A D → 64 map produces velocity [1,S,64]. No shift, tanh, gate or activation at the output. Discard any prefix outputs on the first call.

### Precision boundaries

Keep BF16 parameters, projections, activation outputs, gates, residuals and K/V cache for both networks. The witness widens the original weights to FP32. In Qwen language RMS and denoiser Q/K RMS, compute mean square, inverse root and normalization in FP32, then round before multiplying the BF16 gain. For the zero-centered text entry include the gain addition and multiplication in FP32 before rounding. Qwen language phases and trigonometry are FP32 with cosine and sine rounded **before** rotation. Denoiser RoPE uses FP32 phases, complex64 multiplication of widened adjacent pairs and rounding **after** rotation. Time frequencies, angles and trigonometry use FP32. The scheduler uses the FP32 boundaries above. LayerNorm, SDPA and linear kernels expose model-dtype results. Internal device accumulators are unverified. Decode and pixel normalization use FP32 throughout.

## Single-frame decoder

Use [vae/config.json][vae] exactly. The 64-element `latents_mean` and `latents_std` arrays are in channel order. Parse as FP32. For final packed x, decoder input Z[0,k,0,r,c] = FP32(x[0,rw+c,k])·std[k] + mean[k], with separate FP32 multiply and add. No additional scale, shift, learned statistics or rearrangement. Shape [1,64,1,h,w] in batch, channel, frame, row, column order. All convolutions below have bias and use 2-D [out,in,kh,kw] kernels on the single frame, stride one, symmetric zero padding one for 3 × 3, none for 1 × 1. No temporal history is present.

- **Entry.** A 1 × 1 post-quantization projection 64 → 64, then a 3 × 3 map 64 → 1152.
- **Normalization.** At each pixel with C channels use N(x) = (x / max(‖x‖₂,10⁻¹²)) · √C · γ with a learned per-channel gain, no bias. The floor is on the norm. No mean subtraction, group reduction or additive ε under the root.
- **Residual R(I,O).** Add an identity shortcut if I = O, otherwise a learned 1 × 1 projection I → O, to a branch consisting of N, SiLU, 3 × 3 I → O, N, SiLU, 3 × 3 O → O. Unit residual scale. Dropout zero.
- **Middle.** R(1152,1152), one spatial attention residual, R(1152,1152). The attention branch applies N and a 1 × 1 projection to 3456, consecutive Q, K, V thirds. One 1152-wide head over all hw row-major positions, scale 1/√1152, no mask, rotary or Q/K norm. Project the result back through a 1 × 1 1152 → 1152 convolution and add to the unnormalized input. No other attention.
- **Up path.** Decoder base 144 with reversed multipliers 8,8,4,2,1. Every stage starts with R(I,O), R(O,O), R(O,O). Stages 0–3 then double both axes by nearest-neighbor replication and apply a 3 × 3 O → O convolution. Add a separate shortcut from the **stage input** after that convolution. Stage 4 ends at its third residual.

| Stage | I → O | Output grid | Temporal factor f in the shortcut |
| --- | --- | --- | --- |
| 0 | 1152 → 1152 | 2h × 2w | 2 |
| 1 | 1152 → 1152 | 4h × 4w | 2 |
| 2 | 1152 → 576 | 8h × 8w | 2 |
| 3 | 576 → 288 | 16h × 16w | 1 |
| 4 | 288 → 144 | H × W | No outer shortcut |

For shortcut output channel k at (2r+i,2c+j), i,j ∈ {0,1}, read stage input at (r,c) from channel

```math
\left\lfloor\frac{4fk+4(f-1)+2i+j}{4fO/I}\right\rfloor.
```

This retains the last temporal subslot of the first frame. Stages 0 and 1 simply replicate channel k. Stage 2 replicates **2k+1**. Stage 3 uses **2k+i**. No averaging or learned weights. The three stored temporal convolutions never contribute to a single frame.

Finish with N, SiLU, a 3 × 3 projection 144 → 4 and clamp to [−1,1]. Drop the singleton frame. The VAE boundary is [1,4,H,W] RGBA. Normalize channels with clamp(value/2 + 0.5, 0, 1). The library can return four channels. For the existing RGB interface and Q1 metrics take the first three in order, [1,H,W,3], with **no compositing**. This proposed output policy preserves RGB independent of predicted alpha. Keep all four decode channels for verification. PNG oracle bytes round 255·RGB to nearest even. No transparency feature, encoder, posterior moments, crops or tiled decode in scope.

## Storage

| Component | All / active tensors | Active payload bytes |
| --- | ---: | ---: |
| Language BF16 | 750 / 397 | 15,136,802,816 |
| Denoiser BF16 | 297 / 297 | 14,230,249,472 |
| Decoder FP32 | 238 / 128 | 1,012,281,936 |
| **Total** | **1285 / 822** | **30,379,334,224** |

The 463 unused entries include 351 vision tensors, final language RMS and logits, and 110 VAE entries including six temporal parameters. All seven shards contain active tensors. The total (28.293 GiB) excludes headers, runtime assets, input copies and workspace. The embedding alone exceeds ADR 0031's previous largest temporary. Charge active bytes even when mapped. Check all **27** pinned files, **33,131,616,761 bytes**, including inactive payloads. The asset manifest gives Git blob ID or LFS SHA-256 as `blob`, separately from the verified file SHA-256. A shared Xet backing name can differ. The upstream promotional QR image is outside this snapshot contract. Runtime tokenization needs the bundled tokenizer and exact rendering rules. Keep the component configs, scheduler and processor metadata available. No cache acquisition or distribution decision is implied.

## Short requests · recommendation

Keep literal prompts by default. Suggest details such as framing, lighting, object count and placement, and exact lettering. This adds no model cost. Accept a user-prepared caption once. Never silently translate, rewrite or change dimensions.

The [optional PE-T2I card][pe] describes a Qwen3.5-VL 9B fine-tune that generates a detailed English caption and a suggested aspect ratio from a multilingual request. [Pinned public metadata][pemeta] reports 9,409,813,744 BF16 parameters, 18,819,721,168 bytes of weight files and 18,839,810,614 bytes for the repository. It carries the same Qwen Research terms. The example uses thinking and sampling, temperature 1, top-p 0.95, top-k 20, up to 16256 new tokens. It would add a separate autoregressive stack, loading time, KV memory and variable latency. No Mac measurement or guaranteed quality improvement here.

Recommend optional editable preview only in a later scope. Preserve the original and approved effective text, settings and revision. Require approval for aspect changes and check literals and counts. Staging the dedicated model avoids simultaneous weight residency. An existing user-selected local model may save storage with different behavior. A remote rewriter adds disclosure, consent, network and possible fee costs. No enhancer is required for Q1.

[card]: https://huggingface.co/Qwen/Qwen-Image-2.1/blob/d26bb61231c349cf6b7896fa83353113880e1ba3/README.md
[index]: https://huggingface.co/Qwen/Qwen-Image-2.1/blob/d26bb61231c349cf6b7896fa83353113880e1ba3/model_index.json
[processor]: https://huggingface.co/Qwen/Qwen-Image-2.1/tree/d26bb61231c349cf6b7896fa83353113880e1ba3/processor
[text]: https://huggingface.co/Qwen/Qwen-Image-2.1/blob/d26bb61231c349cf6b7896fa83353113880e1ba3/text_encoder/config.json
[dit]: https://huggingface.co/Qwen/Qwen-Image-2.1/blob/d26bb61231c349cf6b7896fa83353113880e1ba3/transformer/config.json
[schedule]: https://huggingface.co/Qwen/Qwen-Image-2.1/blob/d26bb61231c349cf6b7896fa83353113880e1ba3/scheduler/scheduler_config.json
[vae]: https://huggingface.co/Qwen/Qwen-Image-2.1/blob/d26bb61231c349cf6b7896fa83353113880e1ba3/vae/config.json
[pe]: https://huggingface.co/Qwen/Qwen-Image-2.1-PE-T2I/blob/f3ed7985c788ad75b3ab7223e0c4c51e2a43545b/README.md
[pemeta]: https://huggingface.co/api/models/Qwen/Qwen-Image-2.1-PE-T2I/revision/f3ed7985c788ad75b3ab7223e0c4c51e2a43545b?blobs=true
