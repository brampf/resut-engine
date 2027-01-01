# FLUX 3 Image Klein · distilled text to image

One unmodified caption, one image. [Pinned release][card] `black-forest-labs/flux-3-image-klein@3b767ff9b5261d71645e2ec49d87d298d955238d`,
Diffusers components only. N1 covers MOD-004, RUN-007, NFR-002 and §14.1.
[Verification and limits](../validation/N1-flux3-reference.md) ·
[Asset hashes](flux3-image-klein-assets.json) · [Tensor roles](flux3-image-klein-tensor-roles.tsv) ·
[Exact fixture inputs](../../tests/fixtures/reference/flux3-image-klein-inputs.json).

## Start with the differences

Read alongside [FLUX.2 Klein 4B](flux2-klein-4b.md) and the [shared Qwen3 and VAE contracts](qwen3-and-vae.md).
All block numbers below start at zero. The new checkpoint has no Engine acceptance results yet.

| Boundary | Relation | FLUX 3 contract |
| --- | --- | --- |
| Prompt | Changed | Qwen3-VL user turn and assistant prefix, no thinking scaffold. Right-pad to a multiple of 80 capped at 8192 instead of fixed 512. |
| Language path | Same dimensions, changed positions and taps | Qwen3-VL-4B-Instruct. Base 5,000,000, padding position 1. Eight taps through block 31 replace three through block 26. Width 20480 replaces 7680. |
| Image packing | Same | 32 latent channels, 2 × 2 patches, 128 features per 16 × 16 image region. |
| Noise | Changed | Draw FP32 on the host, then round to BF16. A direct BF16 draw changes the stream. |
| Denoiser geometry | Same head geometry, changed phases | Width 3072, 24 × 128. Four adjacent-pair axes, base 10000 instead of 2000, half-scale spatial coordinates. |
| Early attention | Changed | Five independent blocks each for image and text. FLUX.2 mixes the streams within dual attention. The additional reference-image branch is inactive. |
| Residual and joint attention | Changed | Parallel attention and SwiGLU with separate output projections and one gate throughout. 28 joint blocks replace 20. Separate image and text modulation persists in joint blocks. |
| Time | New | Two learned MLPs. Text uses zero source time. Destination time conditions both streams and the image output head. |
| Integration | Changed | 16 evaluations, fixed rational shift 6.93, no token-count shift. Same velocity sign and Euler relation. No CFG or guidance argument. |
| Decode | Same geometry, changed precision | FP32 checkpoint, BN statistics and decoder. Packed inverse normalization still uses latent precision after casting the mean and standard deviation. |
| Rights | Changed | Gated FLUX Kommunity v1.0, with separate Apache-2.0 text assets. [Inventory](../provenance/license-inventory.md#n1--flux-3-image-klein). |

Image editing, reference images, LoRA, base and lower-precision variants are outside N1. Do not select a root export, substitute another checkpoint or invoke prompt expansion.

## Prompt and language path

The public text input is one string. In the following exact concatenation, `\n` is one LF, and `{caption}` represents the entire supplied string without the braces. There is a final LF.

```text
<|im_start|>user\n{caption}<|im_end|>\n<|im_start|>assistant\n
```

There is no system text, leading BOS, extra EOS, empty reasoning turn, image marker, or assistant body. Preserve whitespace. Encode the **whole** rendering with the bundled `text_encoder/tokenizer.json` (Qwen2 byte-level BPE, NFC, bundled split rules, no automatic prefix space). Retain its added-token recognition. Do not tokenize segments separately, since merges can cross a text boundary. The normal prefix is 151644, 872, 198 and the suffix is 151645, 198, 151644, 77091, 198. Delimiters are `<|im_start|>` 151644 and `<|im_end|>` 151645 (also EOS). Padding uses `<|endoftext|>` 151643. The configured BOS shares this ID but is never prepended. Vision start/end 151652/151653 and image/video placeholders 151655/151656 are never inserted on this path. A literal special token in the request can encode as its reserved ID. Mask by padding extent, never by ID equality.

Let n be the rendered token count. Diffusers retains the **first** L = min(n,8192) IDs, even if this removes part or all of the suffix. T = min(8192,80 ceil(L/80)). Thus 80 stays 80, 81 becomes 160 and 8161 becomes 8192. The reference silently truncates. For Resut, the recommendation is to report and reject an over-limit prompt before generation unless the user has explicitly selected a truncation policy. Do not silently rewrite, clip or trim. Count the rendered tokens, without assuming the caption always has an eight-token overhead.

The three integer tensors are [1,T], int64 in the oracle. The mask is one for slots l < L, zero for added right padding. Qwen position is l for real slots and **1** for every added slot. Query l can see key k exactly when k ≤ l and k < L, including for padded queries. Use slot order for causality. Padding queries produce meaningful features and stay in the denoiser. No KV history, vision pixels, grid, visual embedding injection or multimodal offsets.

The [language config][text] has 151936 embedding rows of width 2560, 36 pre-norm causal blocks, context capacity 262144 (the pipeline cap above takes precedence), no sliding window, no dropout. The shared Qwen3 equations apply with the following details.

- A block adds attention to its input, then adds a gated MLP to that sum. Each branch normalizes its own input with learned RMS gain and ε = 10⁻⁶. All projections are bias-free. Q projects to 4096, K and V to 1024 each. The 32 query heads share eight KV heads in consecutive groups of four. Each head has 128 features, scale 1/√128. Separate learned 128-element Q and K RMS gains, ε = 10⁻⁶, precede rotation. Output maps 4096 to 2560. The MLP maps 2560 to two independent 9728-wide projections, multiplies SiLU of the gate by the other projection, and maps back to 2560.
- Interleaved three-axis rotary sections are (24,20,20). All three axes receive the same position p on this path, so their selection reduces to ordinary split-half rotation. Pair j and j+64 at angle p · 5000000^(−j/64), j = 0…63. Compute frequencies, phases and trigonometry in FP32, round cosines and sines to hidden dtype before rotating. RMS mean square and inverse-root normalization are FP32, with normalized values rounded before multiplication by the BF16 gain.
- Hidden-state tuple entry zero is the embedding. Concatenate entries 4, 8, 12, 16, 20, 24, 28, 32 in that order at each slot. These are outputs of **blocks 3, 7, 11, 15, 19, 23, 27, 31** before any terminal RMS. Slot l, feature 2560j+k is feature k at tap j. Result [1,T,20480] in BF16. No pooling, logits, feature rescaling or further normalization. The full oracle wrapper can compute later layers and logits, but no selected value depends on blocks 32–35, final RMS, the tied LM projection or the vision tower.

## Grid and initial condition

Use positive pixel dimensions W,H divisible by 16, default 1024 × 1024. The distilled preparation block rejects misalignment. It specifies no further text-to-image pixel or aspect-ratio bound. No claim of useful output at arbitrary aligned sizes follows. N1 covers only 256 × 256, 320 × 256 and 1024 × 1024 for the planned model run. Other limits, quality, memory admission and availability are unverified. Do not round requests or import hosted-service or editing constraints.

Let h = H/16, w = W/16 and S = hw. The oracle draws independent standard normals in FP32 with a fresh seeded PyTorch CPU generator, contiguous [1,128,h,w], column varying fastest, then row, feature, batch. Round to BF16 before the first prediction. Packed [1,S,128] entry (0,rw+c,f) is grid entry (0,f,r,c). No noise scale or offset. For replay use the serialized realized sample. The FP32 witness promotes that same BF16 sample, discarding the extra precision of the original draw. Identical numerical seeds need not produce the same samples in another RNG.

## Flow map and solver

The [release config][config] and distilled profile specify **16 predictions and 16 updates**. Each prediction uses a source and destination on the same grid. For i = 0…15 and u = (16−i)/16,

```math
\sigma_i = \frac{6.93 u}{1+5.93 u}, \qquad t_i = 1000 \sigma_i, \qquad \sigma_{16}=t_{16}=0.
```

Round the raw u and both decimal coefficients to FP32, round each product, the denominator sum and the quotient separately to FP32, then the multiplication by 1000. There are 16 stored scheduler times and 17 sigmas. The model receives the pair (t_i/1000, t_{i+1}/1000), each divided in FP32 **before** conversion to model dtype. The last target is an explicit zero. [Exact FP32 values and rounded BF16 model times](../../tests/fixtures/reference/flux3-image-klein-inputs.json) are authoritative for replay. Consecutive pairs come from this BF16 sequence including the final destination.

```text
1, 0.9921875, 0.98046875, 0.96875, 0.953125, 0.9375, 0.921875,
0.8984375, 0.875, 0.84375, 0.8046875, 0.7578125, 0.69921875,
0.6171875, 0.498046875, 0.31640625, 0
```

No shift depends on resolution, text length or total tokens. The library accepts a different positive count N with the same shift and grid u = (N−i)/N. Only 16 is the publisher's distilled recipe and supported by this specification. No trained quality claim for other counts. Each call predicts a velocity v with positive conditioning alone. There is no guidance embedding, negative branch or unconditional evaluation to scale. Reject a guidance request for this profile.

The update is x′ = x + (σ_{i+1} − σ_i) v. Use the actual FP32 sigmas, never subtract the rounded model times. The reference takes the FP32 scalar difference, multiplies it by a BF16 tensor with BF16 result, then adds to the widened FP32 sample and rounds to BF16. The witness stays FP32. Step 15 moves from approximately 0.31600547 to zero. Its prediction contributes to the final sample and is gating. There is no extra denoiser call at zero.

## Denoiser

Use the shared normalization, rotary and matrix conventions. All learned matrices below are bias-free, stored [out,in]. The 2-D model name refers to the image grid. Its inputs and outputs are packed sequences, with batch axis first. All layer norms are feature-wise, centered, affine-free with ε = 10⁻⁶. All Q/K RMS norms have separate learned head-feature gains, ε = 10⁻⁶. No dropout. [Configuration][dit] and [names and dimensions](flux3-image-klein-tensor-roles.tsv).

### Time and modulation

For each model-facing scalar a, let z = 1000a rounded in model dtype. The 256 features are 128 cosines then 128 sines of z · exp(−log(10000) j/128), j = 0…127. Evaluate the exponential, angles and trigonometry in FP32, round at the MLP input. Each of two independent MLPs maps 256 → 3072 → 3072 with SiLU between matrices. Denote the source embedding by E and destination embedding by D, both including their sinusoidal input.

For source a and destination b, the image vector is eᵢ = E(a)+D(b), the caption vector eₜ = E(0)+D(b). E(0) and D(0) are learned responses to the zero-time features, never literal zero vectors. These vectors broadcast over the corresponding sequence. Text therefore changes with the target even when the prompt is fixed.

Four active [9216,3072] matrices select one combination of stream (caption or image) and phase (early or joint). Each acts on SiLU of that stream's vector to produce three consecutive 3072-wide vectors in **shift, scale, gate** order. Share each triple across all blocks of its phase and stream for that evaluation. Gates are signed linear outputs. Write M(x) = (1+scale) ⊙ LN(x) + shift. The input projections are [3072,128] for image and [3072,20480] for caption. Start each evaluation from the current sample and the original stacked Qwen features.

### Attention and block outputs

The FP32 coordinate matrices have no batch axis. Each image row rw+c contains (0,r/2,c/2,0), each text row l contains (0,0,0,l), including every padded slot. There is no offset between the grids. Four consecutive groups of 32 features per head each use their corresponding coordinate p and 16 **adjacent** pairs (2j,2j+1) within that group. Angle p · 10000^(−j/16). This differs from Qwen's split-half pairs.

Each early or joint block has eight tensors. Three independent 3072-square Q, K, V matrices feed 24 contiguous heads of width 128. Widen Q and K to FP32 for per-head RMS, gain and rotation, then round to V dtype. The two length-128 gain vectors are shared across heads within that block. For each head, normalize over its 128 features with the learned gain and no bias. V is unnormalized and unrotated. Attention uses softmax of QKᵀ/√128 over **all** keys in the participating sequence. No causal or padding mask. Concatenate heads in order, then apply the block's 3072-square attention output matrix. Call the result A.

In parallel, the [18432,3072] MLP matrix produces consecutive halves a,b of width 9216. Its [3072,9216] output matrix maps SiLU(a) ⊙ b to F. Both branches take the **same** modulated input. The residual is x′ = x + gate ⊙ (A + F). Sum the projected branches before gating. There is no second normalization or intermediate residual.

- **Early** has five text-only and five image-only blocks, with disjoint parameters. Each consumes M(x) of its own stream. No cross-stream attention yet. The checkpoint's third set of five blocks, projection and two modulation matrices serve reference images only.
- **Joint** has 28 successive blocks. Normalize and modulate each stream with its joint triple. Attention and MLP operate on caption followed by image with one shared set of block weights and matching concatenated positions. Split the branch sum at T, then apply each stream's own gate and residual. Both updated streams feed the next joint block.
- **Head** retains only the image rows. Project SiLU(eᵢ) with [6144,3072] to **scale then shift**, with no gate. Apply the same LN modulation formula using this pair and project [128,3072] to [1,S,128] velocity, without an activation.

The BF16 profile keeps linear inputs, outputs, branch activations, modulation and residuals in BF16. Diffusers loads denoiser Q/K gains into FP32 from stored BF16. MPS rotary frequencies and phases use FP32, while the CPU denoiser can form them in FP64 before returning FP32 sine/cosine. Library LayerNorm, linear and scaled dot-product attention expose model-dtype outputs. Their internal hardware accumulators are unverified. Do not infer the reduction precision from the output dtype. The [oracle](../validation/N1-flux3-reference.md) records observable precision separately from kernel assumptions.

## Decoder and output

The [VAE config][vae] selects the FLUX.2 geometry from the shared spec. For feature f = 4k+2i+j with i,j in {0,1}, k = 0…31, use the checkpoint's own 128-element `bn.running_mean` μ and `bn.running_var` V. Let B round to BF16 in the primary run and be identity in the FP32 witness. For final packed sample x the decoder input is

```math
Z_{0,k,2r+i,2c+j} = \mathrm{FP32}\big[B\big(B(x_{0,rw+c,f} \cdot B(\sqrt{V_f+0.0001})) + B(\mu_f)\big)\big].
```

Compute the square root and variance addition in FP32. Cast the mean and **standard deviation** to latent dtype. Multiply and add separately in that dtype, then unpack and widen. There is no scalar shift or scale in addition to this inverse normalization. The momentum 0.1 and batch counter are training-only. The FP32 [1,32,H/8,W/8] input precedes the post-quantization convolution.

Use the shared FLUX decoder unchanged in FP32. This includes the biased 1 × 1 post-quantization map, 3 × 3 entry to 512, residual–single-head spatial attention–residual middle, then three residuals per stage at 512,512,256,128 and nearest-neighbor doubling with convolution after the first three stages. The configured two layers per block yield three on the up path. Group norms use 32 groups and ε = 10⁻⁶, SiLU and a final 3 × 3 RGB projection. No slicing, tiling or cropping. Raw output is FP32 [1,3,H,W]. Return FP32 [1,H,W,3] after clamping RGB/2 + 0.5 to [0,1]. For the oracle PNG multiply by 255, round ties to even and cast to unsigned bytes.

The files are **different**. SHA-256 of `vae/diffusion_pytorch_model.safetensors` is
`d64f3a68e1cc4f9f4e29b6e0da38a0204fe9a49f2d4053f0ec1fa1ca02f9c4b5` here and
`ca70d2202afe6415bdbcb8793ba8cd99fd159cfe6192381504d6c4d3036e0f04` for the pinned FLUX.2 Klein 4B.
All 250 FP32 tensors rounded to BF16 equal the FLUX.2 tensors elementwise, and the I64 counter matches. Widening FLUX.2 loses the additional precision. The new config explicitly leaves decoder widths at their default. Its version metadata differs, without a new decoder topology. The FP32 mean and variance payload SHA-256 values are respectively
`4c1979e1636ba68bd878a327b7e84e3c8d9ea2ca6422b7e1455e3eba02b977da` and
`a1cfa04c03e4b0c58b858d3e72b0d869a763fad85d37f8eeb130d0feb4d64f78`.

## Minimum active weights

Each table row in the TSV is keyed by original asset and tensor. Use active rows only, preserving original dtypes. The final column is a conditional five-shard size following the [ADR 0009](https://github.com/brampf/resut-engine/blob/swift-migration-evidence/docs/adr/0009-offline-flux-model-store.md) packing convention extended to F32. Count compact JSON with sorted keys, no metadata, new contiguous offsets in source payload order, eight-byte length and space padding to a 64-byte payload boundary per shard. No Engine conversion ran.

| Component | All / active tensors | Active payload bytes | With aligned headers |
| --- | ---: | ---: | ---: |
| Language BF16 | 713 / 353 | 7,237,484,544 | 7,237,530,496 |
| Transformer BF16 | 359 / 316 | 9,756,494,848 | 9,756,533,120 |
| Decoder and statistics FP32 | 251 / 142 | 198,482,060 | 198,497,804 |
| Total | 1323 / 811 | **17,192,461,452** | **17,192,561,420** |

Omit all 315 vision tensors and 45 post-tap language tensors, all 43 reference-image transformer tensors, and the VAE encoder, posterior projection and training counter. Runtime still needs tokenizer data and model configuration. Totals exclude originals, tokenizer, configs, notices, manifests, filesystem overhead and transient memory. Keeping all 26 audited input files separately adds 20,321,000,992 logical bytes before any sharing.

## Short requests · recommendation for the decision owner

The [publisher][card] expects a full scene description. Short literal prompts can produce generic results. Keep literal input as the default and offer guidance on framing, objects, spatial relations, lighting and exact text. This costs no extra model memory. Accept an already expanded caption once. If expansion is later offered, make it an explicit separate action with editable preview, original and effective text, model revision and settings. Never expand twice.

The [publisher's prompt upsampler][pup] is a Qwen3.5-9B vision-language fine-tune, BF16 weights 18,819,722,392 bytes. Its card declares Apache-2.0, lists four system prompts in a separate 12,602-byte JSON and expressly permits another LLM with those prompts. For plain generation the system entry is `t2i`, with the request as user content. It asks for a full English scene description including placement and quoted text. The other modes cover edits and box layouts. The card identifies no separate prompt grant, and the public JSON contains no separate license notice. Keep the text external and preserve applicable Apache terms if redistributed. The image model has separate terms.

The card specifies greedy generation, thinking off, up to 3584 new tokens, top-p 0.95, top-k 20 and presence penalty 1.5 for text to image (0 for edits). Sampling filters do not select tokens in ordinary greedy decoding. The minimal documented example does not explicitly apply the penalty. Exact upsampler parity is unverified. The image card estimates about 28 GB extra on an 80 GB GPU, with no measured Mac cost here. Staging adds model loads and autoregressive latency. A user-selected local LLM can reuse installed weights at variable quality and latency. A remote service adds disclosure, consent, network and possible fee costs. Neither alternative is part of N1.

[card]: https://huggingface.co/black-forest-labs/flux-3-image-klein/blob/3b767ff9b5261d71645e2ec49d87d298d955238d/README.md
[config]: https://huggingface.co/black-forest-labs/flux-3-image-klein/blob/3b767ff9b5261d71645e2ec49d87d298d955238d/config.json
[text]: https://huggingface.co/black-forest-labs/flux-3-image-klein/blob/3b767ff9b5261d71645e2ec49d87d298d955238d/text_encoder/config.json
[dit]: https://huggingface.co/black-forest-labs/flux-3-image-klein/blob/3b767ff9b5261d71645e2ec49d87d298d955238d/transformer/config.json
[vae]: https://huggingface.co/black-forest-labs/flux-3-image-klein/blob/3b767ff9b5261d71645e2ec49d87d298d955238d/vae/config.json
[pup]: https://huggingface.co/black-forest-labs/flux-3-image-klein-pup/blob/a57899549f8f6f64c6c4d88db30827d496ff76d0/README.md
