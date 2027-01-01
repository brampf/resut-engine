# Qwen-Image-2.1-Turbo spec delta

Use the [base text-to-image contract](qwen-image-2.1.md) for geometry, text
rendering, language encoding, transformer, Euler update, and decoding.
Turbo has its own [checkpoint receipt](../../swift/Sources/ResutEngine/Assets/qwen-image-turbo-assets.json)
and [tensor roles](qwen-image-2.1-turbo-tensor-roles.tsv) for
`Qwen/Qwen-Image-2.1-Turbo@fc13ba1986fcb905854dc8de2f52eee395f49b5b`.
The two pins have the same tensor names and shapes. Verify file identity
against the requested pin before loading.

The processor consists of `chat_template.jinja`, `processor_config.json`,
`tokenizer.json` and `tokenizer_config.json`. The tokenizer parses at its
own pin. It yields the same rendered IDs for the five Q1 fixture prompts,
the added tokens, and the 14 system tokens. Use the same retained limit of
8,191 tokens, with both the user and assistant delimiters counted.

The language encoder is one BF16 shard, `text_encoder/model.safetensors`
(17,534,340,584 bytes). The transformer is BF16 in two indexed shards. The
VAE is BF16 on disk (675,508,656 bytes). Widen active decoder coefficients
exactly to FP32 before using the existing FP32 decoder.

Use the eight [published sample sigmas][index] as FP32 at all resolutions
and append one FP32 zero.

```text
1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0
```

The [scheduler config][scheduler] specifies fixed shift 1.0, dynamic
shifting disabled, and a null terminal shift. In the published reference, times are FP32
`1000 × sigma`, rounded as in the base denoiser time contract. The reference Euler step
uses an FP32 delta, rounds the product to BF16, adds in FP32 and rounds the result to BF16.
The [Engine](../adr/0038-compute-and-accuracy.md#precision) uses FP32 for time, velocity,
the current sample and the Euler update.

Use true CFG 1, with one prediction per step and reused prefix keys
and values. Accept only the fixed count of eight steps. Omit guidance.

[index]: https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/fc13ba1986fcb905854dc8de2f52eee395f49b5b/model_index.json
[scheduler]: https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/fc13ba1986fcb905854dc8de2f52eee395f49b5b/scheduler/scheduler_config.json
