# 0032 Qwen-Image-2.1 inputs and local acquisition

The 2026-12-20 decision targets 0.4.0. It follows the [Q1 contract](../specs/qwen-image-2.1.md)
and [rights review](../provenance/license-inventory.md#q1--qwen-image-21).
Q2 prepares the store and CPU inputs. Keep the bundle outside the registry
until Q3 supplies a working adapter.

## Preserve the request

Require each side to be 256–2560 pixels in multiples of **32**, with at most
4,194,304 pixels. The reference floors misaligned dimensions. Reject them
before tokenization instead, stating the constraint. Existing dimension
fields express the rule. [ADR 0030](0030-flux3-sizes.md) still applies to
the three existing models, including their 16-pixel alignment.

Use the literal caption, substituting one space only for an empty string.
Encode the whole conversation once. All 14 system tokens condition the
language states. Remove their rows after the last block and before the
denoiser. Reject image and video placeholders and report the retained
count when it exceeds 8,191. The next frame position would alias a
negative coordinate. Use 40 steps with inactive guidance and no negative
prompt. Offer no step or guidance controls. Preserve the FP32 decoder's
first three channels as RGB without compositing.

## Verify the user's files

Use the [27-file pin](../specs/qwen-image-2.1-assets.json) under
[ADR 0031](0031-hugging-face-cache.md). The Engine never downloads this
bundle, handles credentials or accepts terms. Missing inputs must identify
the missing snapshot or member, the expected 33,131,616,761 bytes, the
[Qwen Research License Agreement](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/d26bb61231c349cf6b7896fa83353113880e1ba3/LICENSE)
and its **research and evaluation use only** restriction. Give the
authorized user the full-revision Hugging Face client command.

```sh
hf download Qwen/Qwen-Image-2.1 --revision d26bb61231c349cf6b7896fa83353113880e1ba3
```

The client fetches 28 files. Verify the 27 catalog members including
`.gitattributes` and ignore the unlisted `assets/qr.png`. Carry the publisher,
restriction and agreement link in the existing license field. Publication
rights remain a separate decision under GOV-006.

Accept explicit import from the pinned cache directory or a complete
user-selected directory. Read the upstream name `.gitattributes` literally
and verify its digest. Private manifests require portable paths, so the
private copy is `original/gitattributes`. The two names refer to identical
bytes. No cache rename or schema change is needed. Use the existing mixed
precision conversion revision 3 without quantization. Retain all processor
files, configs, model index, license and model card after originals removal.

## Account for load scratch separately

Charge the full 30,379,334,224 active bytes even when mapped. Isolate all
seven shards where supported. Map only private BF16 text and transformer
weights. Buffer the FP32 decoder. On shared descriptors check identity
after every buffered tensor before handing it to MLX.

The [Q2 calculation](../validation/Q2-qwen-image-store.md#loading-budget)
supersedes ADR 0031's largest temporary for this pin. Reserve at least
1,245,708,288 additional bytes for one embedding copy and the bounded
reader. Keep separate allowances for mapping prefixes, tokenizer, runtime
state, allocator and inference. Qualify the combined plan before serving
requests. The 48 GiB default stays unchanged.
