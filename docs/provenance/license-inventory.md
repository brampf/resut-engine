# License inventory

The Engine itself uses no outside packages, only what comes with macOS. Its original code is
[MIT](../../LICENSE). This page lists the licenses of the **models** and of the separate **reference tools**.
None of them is part of this repository. These are research notes, not legal advice.

Packages of the Rust versions up to 0.5.1 are listed in the
[old inventory](https://github.com/brampf/resut-engine/blob/swift-migration-evidence/docs/provenance/license-inventory.md).
Entries were checked between 2026-12-05 and 2027-01-01.

## Model releases and license text

| Key | Immutable source revision | License text and scope |
| --- | --- | --- |
| FLUX | `black-forest-labs/FLUX.2-klein-4B@` `e7b7dc27f91deacad38e78976d1f2b499d76a294` | Publisher's Apache-2.0 [license file][flux-license] and [card][flux-card]. The card explicitly permits commercial use, lists out-of-scope uses and states that its wording does not modify the license. The pinned release is the distilled 4B model. |
| Z | `Tongyi-MAI/Z-Image-Turbo@` `f332072aa78be7aecdf3ee76d5c247082da564a6` | Apache-2.0 in the pinned [publisher card][z-card] and Hub metadata. The file listing has no standalone license or notice. [Canonical Apache-2.0 text][apache]. The [Z-Image source repository's license][z-code-license] separately applies to that code. |
| Qwen | `Qwen/Qwen3-4B@` `1cfa9a7208912126459214e8b04321603b3df60c` | Publisher's Apache-2.0 [license file][qwen-license] with a 2024 Alibaba Cloud copyright attribution. |
| FLUX.1 VAE comparison | `black-forest-labs/FLUX.1-schnell@` `169573f54945f633efbe126a40a5676b4228363c` | The [pinned Hub metadata][flux1-api] declares Apache-2.0 and auto-gating. [Canonical Apache-2.0 text][apache]. The raw card endpoint required authorization. No gate was accepted. This source is corroboration for the Z VAE and adds no acquisition dependency. |

### Component inventory

Each path is relative to that row's pinned bundle. The publisher-declared
bundle license applies to the recorded component evidence. The upstream
comparisons below support attribution, with limits recorded separately.

| Bundle | Component and paths | Recorded license and evidence |
| --- | --- | --- |
| FLUX | Transformer, `transformer/`. A separately listed `flux-2-klein-4b.safetensors` is another upstream packaging. | Apache-2.0. Black Forest Labs [release license][flux-license] and [component index][flux-index]. |
| FLUX | Qwen3 text encoder, `text_encoder/`, two shards. | Apache-2.0. [Bundle grant][flux-license], [configuration][flux-te] and [Qwen license][qwen-license]. Configuration matches Qwen3-4B's key dimensions. The two-shard export has different published shard identities from the Qwen three-shard release. |
| FLUX | Tokenizer, `tokenizer/`, including vocabulary, merges, config, special and added tokens and chat template. | Apache-2.0. [Bundle grant][flux-license]. Core tokenizer JSON, vocabulary and merges have matching published blob IDs with Qwen. Bundle-specific files and config are covered by the bundle declaration. Preserve [Qwen attribution][qwen-license]. |
| FLUX | FLUX.2 VAE, `vae/`. | Apache-2.0. [Bundle grant][flux-license], [VAE config][flux-vae] and [BFL's separate autoencoder statement][bfl-docs]. The statement corroborates licensing of the FLUX.2 autoencoder family. Asset scope here is the VAE shipped under the pinned 4B grant. |
| FLUX | Pipeline and scheduler configuration, `model_index.json` and `scheduler/`. | Apache-2.0 per [bundle grant][flux-license]. The [index][flux-index] identifies the external pipeline classes. |
| Z | Transformer, `transformer/`, three shards. | Apache-2.0 per [publisher card][z-card] and [component index][z-index]. |
| Z | Qwen3 text encoder, `text_encoder/`, three shards. | Apache-2.0 per [publisher card][z-card] and [Qwen license][qwen-license]. Key dimensions match Qwen3-4B and two published shard digests match. The third differs. See [configuration][z-te]. |
| Z | Tokenizer, `tokenizer/`, including tokenizer configuration. | Apache-2.0 per [publisher card][z-card]. All four listed files share published Git blob IDs with the pinned Qwen release. The Git identity for `tokenizer.json` identifies its LFS pointer. The store verifies that file's payload against the LFS SHA-256. Preserve [Qwen attribution][qwen-license]. |
| Z | VAE, `vae/`. | Apache-2.0 per [publisher card][z-card], with corroboration from [FLUX.1-schnell metadata][flux1-api]. The Z VAE weight file and the BFL VAE weight file share the published LFS SHA-256 `f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3`. The shipped config is [Z-specific][z-vae] and differs from the BFL config blob. |
| Z | Pipeline and scheduler configuration, `model_index.json` and `scheduler/`. | Apache-2.0 per [publisher card][z-card]. The [index][z-index] identifies the external pipeline classes. |

The two P0 bundles were marked ungated. No separate commercial-use condition
was identified for Z or Qwen in the reviewed materials. Apache-2.0 permits
use and commercial redistribution subject to its terms, including the limited
contributor patent grant and patent-litigation termination in §3, the
distribution conditions in §4 and the trademark boundary in §6.
These findings apply to these revisions. FLUX.2 9B and dev variants have
separate terms. The FLUX.2 publisher's autoencoder statement does not extend
Apache-2.0 to those transformers. [Apache-2.0 text][apache], [BFL documentation][bfl-docs].

G6a registers the 19-file Z-Image-Turbo bundle under its recorded Apache-2.0
license. The store uses the pinned [asset receipt](../../swift/Sources/ResutEngine/Assets/z-image-assets.json)
and copies the assets only from an explicitly supplied local directory.
The store and conversion use the existing Rust dependencies.

## G3 reference stack

These packages run the isolated G3 oracle. Their licenses apply to the
upstream packages and any bundled third-party components. The oracle is
original MIT tooling. The reference environment is outside the Engine runtime
and its release dependency graph.

| Dependency and role | Pinned release | License evidence |
| --- | --- | --- |
| Diffusers, pipeline and scheduler | `0.37.1`, source `ad3a3afc3a4d3068bbb12f58129c855087ffc6d6` | Apache-2.0, [LICENSE](https://github.com/huggingface/diffusers/blob/ad3a3afc3a4d3068bbb12f58129c855087ffc6d6/LICENSE). |
| Transformers, Qwen3 and tokenizer integration | `4.57.6` | Apache-2.0, [LICENSE](https://github.com/huggingface/transformers/blob/v4.57.6/LICENSE). |
| PyTorch, tensor operations and MPS | `2.10.0` | BSD-3-Clause with additional component terms and notices, [LICENSE](https://github.com/pytorch/pytorch/blob/v2.10.0/LICENSE). |
| Accelerate, checkpoint loading support | `1.12.0` | Apache-2.0, [LICENSE](https://github.com/huggingface/accelerate/blob/v1.12.0/LICENSE). |
| Hugging Face Hub, pinned snapshot lookup | `0.36.2` for the oracle and `2.6.0` for acquisition | Apache-2.0, [0.36.2 LICENSE](https://github.com/huggingface/huggingface_hub/blob/v0.36.2/LICENSE), [2.6.0 LICENSE](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/LICENSE). |
| Hugging Face Xet, snapshot transfer | `1.8.0` | Apache-2.0, [LICENSE](https://github.com/huggingface/xet-core/blob/v1.8.0/LICENSE). |
| Safetensors, checkpoint and evidence I/O | `0.7.0` | Apache-2.0, [LICENSE](https://github.com/huggingface/safetensors/blob/v0.7.0/LICENSE). Distinct from the candidate Rust crate above. |
| Tokenizers, Qwen vocabulary operations | `0.22.2` | Apache-2.0, [LICENSE](https://github.com/huggingface/tokenizers/blob/v0.22.2/LICENSE). |
| NumPy, schedule arrays and image arrays | `2.5.5` | BSD-3-Clause, [LICENSE](https://github.com/numpy/numpy/blob/v2.5.5/LICENSE.txt). |
| Pillow, PNG evidence | `13.0.0` | MIT-CMU, [LICENSE](https://github.com/python-pillow/Pillow/blob/13.0.0/LICENSE). |
| CPython, isolated interpreter | `3.12.12` | PSF terms and included historical notices, [LICENSE](https://github.com/python/cpython/blob/v3.12.12/LICENSE). |
| uv, isolated environment setup | `0.13.13` | MIT OR Apache-2.0, [MIT](https://github.com/astral-sh/uv/blob/0.13.13/LICENSE-MIT), [Apache](https://github.com/astral-sh/uv/blob/0.13.13/LICENSE-APACHE). |

The [oracle package list](../../tools/oracle/requirements.txt) records the
resolved Python dependencies. If the oracle environment is redistributed,
review the wheel contents and included notices, especially native libraries
bundled with PyTorch, NumPy, Pillow and tokenizers. The G3 evidence handoff
contains no Python wheels or model weights.

## N1 · FLUX 3 Image Klein

Research inventory checked 2026-12-19. These are license facts and release questions, not legal advice or publication clearance. [Component hashes](../specs/flux3-image-klein-assets.json) bind the cached assets to `black-forest-labs/flux-3-image-klein@3b767ff9b5261d71645e2ec49d87d298d955238d`.

| Evidence | Scope and implications |
| --- | --- |
| [Publisher card][n1-card], [FLUX Kommunity License v1.0][n1-license], [notice][n1-notice] | Gated image transformer, accompanying model materials and FP32 VAE. No separate VAE grant identified in this release. Shared geometry and equality after rounding do not confer the FLUX.2 bundle's Apache grant on this file. The gate also names the [Acceptable Use Policy](https://bfl.ai/legal/usage-policy). User reports prior acceptance. No acceptance or acquisition by the oracle. |
| [Qwen3-VL-4B-Instruct][n1-text], bundled [license][n1-text-license] | The release explicitly separates this text encoder under Apache-2.0. Preserve the accompanying terms and attribution for the bundled text/tokenizer assets. No independent proof of byte identity with an upstream Qwen export. |
| [Diffusers 0.43.0](https://pypi.org/project/diffusers/0.43.0/), [Transformers 5.27.1](https://pypi.org/project/transformers/5.27.1/) | Apache-2.0 confirmed from installed distribution licenses before source reading. Research scope includes the distilled modular pipeline, transformer, rotary and precision helpers, scheduling, VAE and Qwen3-VL language behavior. No publisher inference repository read. Tokenizers 0.23.3 (Apache-2.0) and PyTorch 2.10.0 (BSD-3-Clause with third-party notices) used through interfaces. [Isolated dependency lock](../../tools/oracle/requirements-n1.txt). No upstream packages redistributed. |
| [Optional prompt upsampler][n1-pup] | Public documentation and metadata only, revision `a57899549f8f6f64c6c4d88db30827d496ff76d0`. Apache-2.0 stated for the Qwen3.5-9B fine-tune. The card expressly offers the supplied system prompts for other LLMs. No separate license notice found in the public prompt JSON. Keep those prompts external, verify rights before any bundling. No upsampler weights acquired. |

### What the source-only Engine should say

Identify the upstream model, revision, publisher, gated acquisition, applicable license, notice and policy links, and clearly separate MIT rights in original Engine code from rights in downloaded models, conversions and third-party assets. Users obtain their own authorization. Never imply automatic acceptance, unrestricted commercial use, endorsement or inclusion of weights. Retain the MIT notice. Apache-2.0 redistribution entails the license, applicable notices and attribution, and marking modified files. Its patent and trademark provisions remain applicable. No third-party implementation, copied system prompt or weight is part of this handoff.

- Sections 1–2 grant limited, revocable rights for defined non-commercial purposes. Non-production evaluation can qualify. Commercial output generation is a narrow exception for qualifying users below USD 5 million gross annualized revenue **including affiliates**. Review §2(e) for content filtering or pre-distribution/display review and required AI disclosures. No general commercial distribution, training or service permission follows. BFL claims no ownership of outputs. Users remain responsible.
- Section 4 includes military, surveillance and related research, biometric, unlawful, unsafe, abusive, rights-infringing and export restrictions. It also restricts improving similar AI models with the model, derivatives or results, defeating protections and removing notices. Sections 7–10 address indemnity, termination, third-party terms and marks. Review the current terms and use case before release.
- Section 3 applies when distributing a model or derivative. Supply the license, explain the direct BFL grant and prominently preserve the exact attribution in the pinned notice. Derivatives also require modification disclosure, compatible downstream conditions and protective disclaimers, with no suggestion of endorsement. The independent MIT source-only distribution is intended to include neither. The definition of derivative is broad, including works based on the model. Confirm treatment of independent support, converted stores and any proposed fixture or output publication under GOV-006 before release. Keep raw traces, images and conversions private. N1 makes no release determination.

[n1-card]: https://huggingface.co/black-forest-labs/flux-3-image-klein/blob/3b767ff9b5261d71645e2ec49d87d298d955238d/README.md
[n1-license]: https://huggingface.co/black-forest-labs/flux-3-image-klein/blob/3b767ff9b5261d71645e2ec49d87d298d955238d/LICENSE.md
[n1-notice]: https://huggingface.co/black-forest-labs/flux-3-image-klein/blob/3b767ff9b5261d71645e2ec49d87d298d955238d/NOTICE.md
[n1-text]: https://huggingface.co/black-forest-labs/flux-3-image-klein/blob/3b767ff9b5261d71645e2ec49d87d298d955238d/text_encoder/README.md
[n1-text-license]: https://huggingface.co/black-forest-labs/flux-3-image-klein/blob/3b767ff9b5261d71645e2ec49d87d298d955238d/text_encoder/LICENSE
[n1-pup]: https://huggingface.co/black-forest-labs/flux-3-image-klein-pup/blob/a57899549f8f6f64c6c4d88db30827d496ff76d0/README.md

## Q1 · Qwen-Image-2.1

Research check on 2026-12-20 for GOV-003/006. These findings are for rights review. They do not provide legal advice or publication clearance.

| Material | Evidence and scope |
| --- | --- |
| [Qwen/Qwen-Image-2.1][q1-card] · [license][q1-license] | The agreement dated 2026-09-20 names Hangzhou Tongyi Laboratory Technology Co., Ltd. The pinned release covers the transformer, bundled Qwen3-VL text and vision weights, tokenizer and processor, VAE, configs and documentation. No separate text, tokenizer or VAE grant appears in the [release listing][q1-meta]. Do not import a different Qwen checkpoint's terms by architecture or name. [File inventory](../specs/qwen-image-2.1-assets.json). |
| [Optional PE-T2I][q1-pe] · [license][q1-pe-license] | Public documentation and metadata only at `f3ed7985c788ad75b3ab7223e0c4c51e2a43545b`. Both releases carry identical agreement bytes, SHA-256 `8dc973f024ff95966bea25866efa443fd16776dcb1001e681e3d467ea572b28d`. No enhancer weights or system prompt acquired. |
| [Diffusers 0.43.0](https://pypi.org/project/diffusers/0.43.0/) and [Transformers 5.27.1](https://pypi.org/project/transformers/5.27.1/) | Apache-2.0 verified from the distribution licenses before reading source. Scope includes base pipeline, transformer, rotary, timestep, normalization, attention, scheduler, single-frame VAE, image processor and Qwen3-VL language behavior. The publisher's inference repository was unnecessary and was never opened. Research packages remain external. [Wheel lock](../../tools/oracle/requirements-q1.txt). PyTorch 2.10.0 (BSD-3-Clause plus third-party notices), Tokenizers 0.23.3, Accelerate 1.16.0 and Safetensors 0.8.0 (Apache-2.0) were used through interfaces. |

### User disclosure and distribution review

- Identify the model, publisher, exact revision and [agreement][q1-license] before use. The original source-only Engine is MIT. Its license conveys no rights in separately obtained weights, model materials or conversions. No bundling, automatic acceptance, endorsement or assumption of commercial permission. Recommend explicit local acquisition by an authorized user and a visible research/evaluation restriction in model discovery and documentation.
- Sections 1–2 and 9 limit the grant to **research or evaluation**. Free access or personal use alone does not establish that purpose. Using the materials constitutes acceptance. Commercial use needs a separate commercial license from the publisher. Other uses outside the express grant also need separate authorization. Section 4 requires legal and export compliance. Review the intended use and output rights separately. No blanket output ownership or commercial-use assurance follows.
- Section 3 conditions distribution of materials or derivatives on the limited grant, supplying the agreement, prominent change notices on modified files and the prescribed attribution in a `Notice` text file. Use the exact wording in §3(c) if applicable. Retain the MIT notice for original Engine source. Review any distributed conversion, bundled tokenizer, template, fixtures, model-derived evidence or example output for rights before release. Keep raw captures private. A weights-free integration alone does not resolve every derivative-work question.
- Under §4, using materials, outputs or results to create or improve an AI model that is distributed or made available triggers a prominent “Built with Qwen” or “Improved using Qwen” documentation credit. Avoid Qwen as a primary product or derivative identifier. Reasonable descriptive references are allowed. Sections 5–8 address marks, infringement litigation, warranty exclusions, indemnity, termination, deletion and cessation of use, Chinese law and Hangzhou jurisdiction. Escalate unresolved rights before publication.
- No upstream implementation is redistributed. If later distributing Apache-2.0 material, retain applicable notices and attribution, provide the license and identify modified files. Check patent and trademark provisions separately. The research session made no new model download, acceptance click or access request.

[q1-card]: https://huggingface.co/Qwen/Qwen-Image-2.1/blob/d26bb61231c349cf6b7896fa83353113880e1ba3/README.md
[q1-license]: https://huggingface.co/Qwen/Qwen-Image-2.1/blob/d26bb61231c349cf6b7896fa83353113880e1ba3/LICENSE
[q1-meta]: https://huggingface.co/api/models/Qwen/Qwen-Image-2.1/revision/d26bb61231c349cf6b7896fa83353113880e1ba3?blobs=true
[q1-pe]: https://huggingface.co/Qwen/Qwen-Image-2.1-PE-T2I/blob/f3ed7985c788ad75b3ab7223e0c4c51e2a43545b/README.md
[q1-pe-license]: https://huggingface.co/Qwen/Qwen-Image-2.1-PE-T2I/blob/f3ed7985c788ad75b3ab7223e0c4c51e2a43545b/LICENSE

## T1 · Qwen-Image-2.1-Turbo

[Qwen-Image-2.1-Turbo][t1-card] is public and ungated at
`fc13ba1986fcb905854dc8de2f52eee395f49b5b`. Its pinned [license][t1-license]
is byte-identical to Qwen-Image-2.1's license (SHA-256
`8dc973f024ff95966bea25866efa443fd16776dcb1001e681e3d467ea572b28d`).
The Qwen Research License Agreement covers research and evaluation use
only. Apply the Q1 license assessment above. The receipt covers the
bundled processor, text encoder, transformer, VAE, configs and license
files. The intake used publisher metadata, small files and safetensors
headers. Distribution contains original Engine code and metadata records.

[t1-card]: https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/fc13ba1986fcb905854dc8de2f52eee395f49b5b/README.md
[t1-license]: https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/fc13ba1986fcb905854dc8de2f52eee395f49b5b/LICENSE

## T2 · Qwen-Image-2.1-Turbo reference replay

T2 reused the [Q1 wheel lock](../../tools/oracle/requirements-q1.txt)
for its independent Turbo captures. The source candidate includes the
oracle tooling, deterministic input fixture and validation records.
The upstream Python packages, model weights and raw reference captures
remain external. [T2 reference setup](../validation/T2-qwen-turbo-reference.md#pins-inputs-and-cpu-checks).

## Publication decision for FLUX 3 and Qwen test data

On 2027-01-01 the decision owner chose to keep the small input fixtures,
tolerance values and measured results for FLUX 3 Image Klein and both
Qwen-Image-2.1 models in the public source. They let others check the
accuracy claims. The repository contains no weights, conversions, raw
reference tensors or sample images from these models. This records the
owner's decision and its known remaining risk. It is not legal advice.

[flux-license]: https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/blob/e7b7dc27f91deacad38e78976d1f2b499d76a294/LICENSE.md
[flux-card]: https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/blob/e7b7dc27f91deacad38e78976d1f2b499d76a294/README.md
[flux-index]: https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/blob/e7b7dc27f91deacad38e78976d1f2b499d76a294/model_index.json
[flux-te]: https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/blob/e7b7dc27f91deacad38e78976d1f2b499d76a294/text_encoder/config.json
[flux-vae]: https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/blob/e7b7dc27f91deacad38e78976d1f2b499d76a294/vae/config.json
[z-card]: https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/blob/f332072aa78be7aecdf3ee76d5c247082da564a6/README.md
[z-code-license]: https://github.com/Tongyi-MAI/Z-Image/blob/26f23eda626ffadda020b04ff79488e1d72004cd/LICENSE
[z-index]: https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/blob/f332072aa78be7aecdf3ee76d5c247082da564a6/model_index.json
[z-te]: https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/blob/f332072aa78be7aecdf3ee76d5c247082da564a6/text_encoder/config.json
[z-vae]: https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/blob/f332072aa78be7aecdf3ee76d5c247082da564a6/vae/config.json
[qwen-license]: https://huggingface.co/Qwen/Qwen3-4B/blob/1cfa9a7208912126459214e8b04321603b3df60c/LICENSE
[flux1-api]: https://huggingface.co/api/models/black-forest-labs/FLUX.1-schnell/revision/169573f54945f633efbe126a40a5676b4228363c?blobs=true
[bfl-docs]: https://github.com/black-forest-labs/flux2/blob/50fe5162777813d869182b139e83b10743caef15/README.md#flux2-autoencoder
[apache]: https://www.apache.org/licenses/LICENSE-2.0
[mit]: https://spdx.org/licenses/MIT.html
