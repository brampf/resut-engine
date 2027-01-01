# Models

A model is a large set of learned numbers, its *weights*. The Engine brings the
program, and the publishers provide the weights. Each model has its own character and
its own license. **Please read the license before you use a model.**

| Model | Steps | Files | Longest prompt | License |
|---|---:|---:|---|---|
| FLUX.2 klein 4B | 4 | 16.0 GB | 512 tokens | Apache 2.0 |
| Z-Image Turbo | 9 | 33 GB | 512 tokens | Apache 2.0 |
| Qwen-Image-2.1 Turbo | 8 | 32.5 GB | 8,191 tokens | Research and evaluation only |
| FLUX 3 Image Klein | 16 | 20.3 GB | 8,192 tokens | Mostly non-commercial |
| Qwen-Image-2.1 | 40 | 33.1 GB | 8,191 tokens | Research and evaluation only |

A token is a word or a piece of one. 512 tokens are roughly 350 to 400 English words, 8,000 are about 6,000.
**FLUX.2 klein and Z-Image ignore everything after their 512 tokens** and give a warning, so put the important things first.
The other models refuse a prompt that is too long.

All models accept sides from 256 to 2560 pixels and up to 4,194,304 pixels in
total. [Speed and memory of each model](performance.md)

**Which one?** Start with FLUX.2 klein. It is the fastest, needs the least space and may be
used freely. Try Z-Image Turbo for fine surfaces, and FLUX 3 or Qwen Turbo if you need readable lettering.

## How the Engine finds models

It uses your shared Hugging Face cache directly, without a second copy. For
each model it accepts one exact version, the *revision*, and checks every file against
known checksums. That is how a result can be repeated and compared.

Downloads by the Engine continue where they stopped. Cache cleaners may remove
models that were fetched by revision, so look at `hf cache prune --dry-run` before cleaning.

To get the other models you need the
[Hugging Face command line tool](https://huggingface.co/docs/huggingface_hub/guides/cli) `hf`.

If you made a private full-precision copy with an earlier version, the Engine prefers that copy over the cache.

**Precision.** All models run in full, never shrunk to 8 or 4 bits. That means 16-bit numbers (BF16) for
most of the model. Z-Image is published partly in 32 bits, and the Engine rounds that part to 16, as is usual. Where
accuracy needs it, the Engine calculates in 32 bits: everywhere in FLUX 3, and for the decoder of both Qwen models. [How the Engine calculates](adr/0038-compute-and-accuracy.md#precision)

## FLUX.2 klein 4B

From Black Forest Labs. Four steps, and scenes that hold together even at 2560 × 1440.

- Model: `black-forest-labs/FLUX.2-klein-4B`
- Revision: `e7b7dc27f91deacad38e78976d1f2b499d76a294`

```sh
"$cli" model download black-forest-labs/FLUX.2-klein-4B
```

## Z-Image Turbo

From Tongyi-MAI. Slower than klein, with fine surfaces and light. Near the edges of very
large pictures, detail can break down. [Examples we looked at](https://github.com/brampf/resut-engine/blob/swift-migration-evidence/docs/validation/P4-qhd.md#independent-review)

- Model: `Tongyi-MAI/Z-Image-Turbo`
- Revision: `f332072aa78be7aecdf3ee76d5c247082da564a6`

```sh
"$cli" model download Tongyi-MAI/Z-Image-Turbo
```

Its schedule has nine steps. The last one changes nothing, so the Engine calculates eight.

## Qwen-Image-2.1

> [!IMPORTANT]
> The [Qwen Research License Agreement](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/fc13ba1986fcb905854dc8de2f52eee395f49b5b/LICENSE)
> allows research and evaluation only.

From the Qwen team. Strong at lettering, portraits and hands. It can mix up directions and
the arrangement of objects. Another seed often helps.

**Turbo is the one to use.** It needs 8 steps where the original model needs 40.

- Model: `Qwen/Qwen-Image-2.1-Turbo`
- Revision: `fc13ba1986fcb905854dc8de2f52eee395f49b5b`

```sh
hf download Qwen/Qwen-Image-2.1-Turbo --revision fc13ba1986fcb905854dc8de2f52eee395f49b5b --exclude 'assets/*'
```

These are 18 files, 32,451,624,677 bytes. The excluded files are sample pictures.

The original model is available as well:

- Model: `Qwen/Qwen-Image-2.1`
- Revision: `d26bb61231c349cf6b7896fa83353113880e1ba3`

```sh
hf download Qwen/Qwen-Image-2.1 --revision d26bb61231c349cf6b7896fa83353113880e1ba3
```

Sides must be multiples of 32. Leave out `guidance`, and leave out `steps` or send
exactly 8 (Turbo) or 40. An example request:

```json
{
  "request_revision": 1, "task": "text_to_image",
  "model": "Qwen/Qwen-Image-2.1-Turbo",
  "revision": "fc13ba1986fcb905854dc8de2f52eee395f49b5b",
  "prompt": "One cobalt blue pitcher and three lemons on a white linen tablecloth.",
  "width": 1024, "height": 1024, "seed": "000000000000002a",
  "profile": "reference", "parameters": { "precision": "bf16" }
}
```

## FLUX 3 Image Klein

> [!IMPORTANT]
> The [FLUX Kommunity License v1.0](https://huggingface.co/black-forest-labs/flux-3-image-klein/blob/3b767ff9b5261d71645e2ec49d87d298d955238d/LICENSE.md)
> covers mostly non-commercial use and has conditions for commercial pictures.
> [Terms of its parts](provenance/license-inventory.md#n1--flux-3-image-klein)

From Black Forest Labs. Good at lettering and detailed scenes. Describe the whole scene,
and put text that should appear in quotes.

- Model: `black-forest-labs/flux-3-image-klein`
- Revision: `3b767ff9b5261d71645e2ec49d87d298d955238d`

Accept the terms on the [model page](https://huggingface.co/black-forest-labs/flux-3-image-klein),
sign in with `hf auth login`, then:

```sh
hf download black-forest-labs/flux-3-image-klein --revision 3b767ff9b5261d71645e2ec49d87d298d955238d
"$cli" generate --request "$PWD/tests/fixtures/n4-pear.json" --json
```

It uses 16 steps and no `guidance`.

## Why these five, and why not smaller versions?

Each model needs its own implementation, and its own checks against a reference. We
add one only if it gets both. Compressed 4-bit and 8-bit versions save memory but
change the picture. Earlier releases offered them, and we removed them in favour of full
quality. [Decision](adr/0035-full-models-only.md) If you still have such files,
`resut model remove MODEL --revision SHA --precision u8` (or `u4`) deletes them.

[All model licenses and notices](provenance/license-inventory.md)
