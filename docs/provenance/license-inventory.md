# License inventory

Evidence accessed 2026-12-05 UTC. The pinned records below describe the initial
model bundles and candidate software. Dependency selection, asset registration
and public redistribution each require their own review. Original Engine code
is [MIT](../../LICENSE).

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
license. The store uses the pinned [asset receipt](../../crates/model-store/src/z-image-assets.json)
and copies the assets only from an explicitly supplied local directory.
The store and conversion use the existing Rust dependencies.

## Candidate software

Cargo versions identify published artifacts. Rust crate declarations were
checked against registry metadata. Links point to the versioned license files
examined, with repository license files for the two binding crates whose
package listings lack them. Libraries remain candidates until G1 or a later
milestone selects exact dependencies and features.

| Candidate and role | Revision | Declared license and text |
| --- | --- | --- |
| MLX, native tensor runtime | `v0.32.5`, `cfc675e9e59cb6ee29a647cf8fe87ef844eff879` | MIT, [Apple license](https://github.com/ml-explore/mlx/blob/cfc675e9e59cb6ee29a647cf8fe87ef844eff879/LICENSE). |
| MLX C API, potential FFI | `663004b70284a9b0dae055bd7e6391224446d7d9` | MIT, [ml-explore license](https://github.com/ml-explore/mlx-c/blob/663004b70284a9b0dae055bd7e6391224446d7d9/LICENSE). |
| `mlx-rs`, Rust bindings | `0.34.0`, `73f6b47647ed5f573407f832ce7b97f9064da301` | MIT OR Apache-2.0, [MIT](https://github.com/oxiglade/mlx-rs/blob/73f6b47647ed5f573407f832ce7b97f9064da301/LICENSE-MIT), [Apache](https://github.com/oxiglade/mlx-rs/blob/73f6b47647ed5f573407f832ce7b97f9064da301/LICENSE-APACHE). |
| `mlx-sys`, raw Rust bindings | `0.7.0`, `01595fc4e05648175e4b52a5c209955ecdfb7638` | MIT OR Apache-2.0, [MIT](https://github.com/oxiglade/mlx-rs/blob/01595fc4e05648175e4b52a5c209955ecdfb7638/LICENSE-MIT), [Apache](https://github.com/oxiglade/mlx-rs/blob/01595fc4e05648175e4b52a5c209955ecdfb7638/LICENSE-APACHE). |
| `safetensors`, tensor file parsing | `0.8.0` | Apache-2.0, [LICENSE](https://docs.rs/crate/safetensors/0.8.0/source/LICENSE). |
| `rmcp`, MCP SDK | `3.12.1` | Apache-2.0, [LICENSE](https://docs.rs/crate/rmcp/3.12.1/source/LICENSE). |
| `tokenizers`, tokenizer runtime | `0.23.2` | Apache-2.0, [LICENSE](https://docs.rs/crate/tokenizers/0.23.2/source/LICENSE). |
| `serde`, serialization | `1.0.229` | MIT OR Apache-2.0, [MIT](https://docs.rs/crate/serde/1.0.229/source/LICENSE-MIT), [Apache](https://docs.rs/crate/serde/1.0.229/source/LICENSE-APACHE). |
| `serde_json`, JSON | `1.0.154` | MIT OR Apache-2.0, [MIT](https://docs.rs/crate/serde_json/1.0.154/source/LICENSE-MIT), [Apache](https://docs.rs/crate/serde_json/1.0.154/source/LICENSE-APACHE). |
| `clap`, command parsing | `4.6.10` | MIT OR Apache-2.0, [MIT](https://docs.rs/crate/clap/4.6.10/source/LICENSE-MIT), [Apache](https://docs.rs/crate/clap/4.6.10/source/LICENSE-APACHE). |
| `tokio`, async runtime | `1.54.1` | MIT, [LICENSE](https://docs.rs/crate/tokio/1.54.1/source/LICENSE). |
| `tracing`, diagnostics | `0.1.44` | MIT, [LICENSE](https://docs.rs/crate/tracing/0.1.44/source/LICENSE). |
| `sha2`, artifact integrity | `0.11.3` | MIT OR Apache-2.0, [MIT](https://docs.rs/crate/sha2/0.11.3/source/LICENSE-MIT), [Apache](https://docs.rs/crate/sha2/0.11.3/source/LICENSE-APACHE). |

## Selected MLX tuple from G1

G1 used `mlx-rs 0.34.0` and `mlx-sys 0.7.0` under their MIT/Apache-2.0
dual license above. The selected native dependencies are mlx-c 0.7.0
at `a341b4925024b88b2c593468f16e12f5e17315da` ([MIT license][selected-mlx-c])
and MLX 0.32.2 at `1f8e74e3f12f31365464a6867c6579f0e9b29d85`
([MIT license][selected-mlx]). These supersede the candidates for the
observed G1 build. The separate [G1 lock][g1-lock] records its Rust dependency
versions. G4 verifies a scoped Metal compiler wrapper and does not link these
packages into the contracts workspace.

## G4 resolved Cargo dependencies

Reconciled against the committed [workspace lock][g4-lock] and license
expressions reported by `cargo metadata --locked --format-version 1`.
`cargo tree --locked -p resut-contracts --target aarch64-apple-darwin` with
`-e normal,build` and `-e normal,build,dev` distinguishes the default
library/build graph from conformance tooling. Schemars is also available
via the optional schema publication feature. The validator has default
features disabled and uses self-contained schema files. Expressions reflect
registry declarations. Release packaging must record actual contents and
satisfy all chosen notices, including the Unicode terms where applicable.

| Crate | Locked version | Declared license | G4 scope |
| --- | --- | --- | --- |
| `ahash` | `0.8.16` | `MIT OR Apache-2.0` | Conformance or schema tooling |
| `aho-corasick` | `1.1.5` | `Unlicense OR MIT` | Default library/build |
| `allocator-api2` | `0.2.22` | `MIT OR Apache-2.0` | Conformance or schema tooling |
| `autocfg` | `1.5.1` | `Apache-2.0 OR MIT` | Conformance or schema tooling |
| `bit-set` | `0.8.0` | `Apache-2.0 OR MIT` | Conformance or schema tooling |
| `bit-vec` | `0.8.0` | `Apache-2.0 OR MIT` | Conformance or schema tooling |
| `bitflags` | `2.13.2` | `MIT OR Apache-2.0` | Other target or inactive |
| `borrow-or-share` | `0.2.4` | `MIT-0` | Conformance or schema tooling |
| `bumpalo` | `3.20.4` | `MIT OR Apache-2.0` | Other target or inactive |
| `bytecount` | `0.6.9` | `Apache-2.0/MIT` | Conformance or schema tooling |
| `cfg-if` | `1.0.5` | `MIT OR Apache-2.0` | Conformance or schema tooling |
| `data-encoding` | `2.11.1` | `MIT` | Conformance or schema tooling |
| `dyn-clone` | `1.0.20` | `MIT OR Apache-2.0` | Conformance or schema tooling |
| `email_address` | `0.2.10` | `MIT OR Apache-2.0` | Conformance or schema tooling |
| `equivalent` | `1.0.3` | `Apache-2.0 OR MIT` | Conformance or schema tooling |
| `fancy-regex` | `0.20.2` | `MIT` | Conformance or schema tooling |
| `fluent-uri` | `0.4.1` | `MIT` | Conformance or schema tooling |
| `foldhash` | `0.2.0` | `Zlib` | Conformance or schema tooling |
| `getrandom` | `0.3.4` | `MIT OR Apache-2.0` | Other target or inactive |
| `getrandom` | `0.4.3` | `MIT OR Apache-2.0` | Conformance or schema tooling |
| `hashbrown` | `0.17.2` | `MIT OR Apache-2.0` | Conformance or schema tooling |
| `heck` | `0.5.0` | `MIT OR Apache-2.0` | Conformance or schema tooling |
| `itoa` | `1.0.19` | `MIT OR Apache-2.0` | Default library/build |
| `js-sys` | `0.3.107` | `MIT OR Apache-2.0` | Other target or inactive |
| `jsonschema` | `0.64.1` | `MIT` | Conformance or schema tooling |
| `jsonschema-regex` | `0.64.1` | `MIT` | Conformance or schema tooling |
| `jsonschema-value` | `0.64.1` | `MIT` | Conformance or schema tooling |
| `libc` | `0.2.191` | `MIT OR Apache-2.0` | Conformance or schema tooling |
| `lock_api` | `0.4.14` | `MIT OR Apache-2.0` | Conformance or schema tooling |
| `memchr` | `2.8.3` | `Unlicense OR MIT` | Default library/build |
| `micromap` | `0.3.0` | `MIT` | Conformance or schema tooling |
| `num-bigint` | `0.4.8` | `MIT OR Apache-2.0` | Conformance or schema tooling |
| `num-cmp` | `0.1.0` | `MIT/Apache-2.0` | Conformance or schema tooling |
| `num-integer` | `0.1.47` | `MIT OR Apache-2.0` | Conformance or schema tooling |
| `num-traits` | `0.2.19` | `MIT OR Apache-2.0` | Conformance or schema tooling |
| `once_cell` | `1.21.4` | `MIT OR Apache-2.0` | Conformance or schema tooling |
| `outref` | `0.5.2` | `MIT` | Conformance or schema tooling |
| `parking_lot` | `0.12.5` | `MIT OR Apache-2.0` | Conformance or schema tooling |
| `parking_lot_core` | `0.9.12` | `MIT OR Apache-2.0` | Conformance or schema tooling |
| `percent-encoding` | `2.3.2` | `MIT OR Apache-2.0` | Conformance or schema tooling |
| `proc-macro2` | `1.0.107` | `MIT OR Apache-2.0` | Default library/build |
| `quote` | `1.0.47` | `MIT OR Apache-2.0` | Default library/build |
| `r-efi` | `5.3.0` | `MIT OR Apache-2.0 OR LGPL-2.1-or-later` | Other target or inactive |
| `r-efi` | `6.0.0` | `MIT OR Apache-2.0 OR LGPL-2.1-or-later` | Other target or inactive |
| `redox_syscall` | `0.5.18` | `MIT` | Other target or inactive |
| `ref-cast` | `1.0.27` | `MIT OR Apache-2.0` | Conformance or schema tooling |
| `ref-cast-impl` | `1.0.27` | `MIT OR Apache-2.0` | Conformance or schema tooling |
| `referencing` | `0.64.1` | `MIT` | Conformance or schema tooling |
| `regex` | `1.13.2` | `MIT OR Apache-2.0` | Default library/build |
| `regex-automata` | `0.4.19` | `MIT OR Apache-2.0` | Default library/build |
| `regex-syntax` | `0.8.12` | `MIT OR Apache-2.0` | Default library/build |
| `rustversion` | `1.0.23` | `MIT OR Apache-2.0` | Other target or inactive |
| `schemars` | `1.2.3` | `MIT` | Conformance or schema tooling |
| `schemars_derive` | `1.2.3` | `MIT` | Conformance or schema tooling |
| `scopeguard` | `1.2.0` | `MIT OR Apache-2.0` | Conformance or schema tooling |
| `serde` | `1.0.229` | `MIT OR Apache-2.0` | Default library/build |
| `serde_core` | `1.0.229` | `MIT OR Apache-2.0` | Default library/build |
| `serde_derive` | `1.0.229` | `MIT OR Apache-2.0` | Default library/build |
| `serde_derive_internals` | `0.30.0` | `MIT OR Apache-2.0` | Conformance or schema tooling |
| `serde_json` | `1.0.154` | `MIT OR Apache-2.0` | Default library/build |
| `smallvec` | `1.16.6` | `MIT OR Apache-2.0` | Conformance or schema tooling |
| `strum` | `0.28.0` | `MIT` | Conformance or schema tooling |
| `strum_macros` | `0.28.0` | `MIT` | Conformance or schema tooling |
| `syn` | `2.0.119` | `MIT OR Apache-2.0` | Conformance or schema tooling |
| `syn` | `3.0.10` | `MIT OR Apache-2.0` | Default library/build |
| `unicode-general-category` | `1.1.0` | `Apache-2.0` | Conformance or schema tooling |
| `unicode-ident` | `1.0.27` | `(MIT OR Apache-2.0) AND Unicode-3.0` | Default library/build |
| `uuid-simd` | `0.8.0` | `MIT` | Conformance or schema tooling |
| `version_check` | `0.9.5` | `MIT/Apache-2.0` | Conformance or schema tooling |
| `vsimd` | `0.8.0` | `MIT` | Conformance or schema tooling |
| `wasip2` | `1.0.4+wasi-0.2.12` | `Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT` | Other target or inactive |
| `wasm-bindgen` | `0.2.130` | `MIT OR Apache-2.0` | Other target or inactive |
| `wasm-bindgen-macro` | `0.2.130` | `MIT OR Apache-2.0` | Other target or inactive |
| `wasm-bindgen-macro-support` | `0.2.130` | `MIT OR Apache-2.0` | Other target or inactive |
| `wasm-bindgen-shared` | `0.2.130` | `MIT OR Apache-2.0` | Other target or inactive |
| `windows-link` | `0.2.1` | `MIT OR Apache-2.0` | Other target or inactive |
| `wit-bindgen` | `0.57.1` | `Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT` | Other target or inactive |
| `zerocopy` | `0.8.66` | `BSD-2-Clause OR Apache-2.0 OR MIT` | Conformance or schema tooling |
| `zerocopy-derive` | `0.8.66` | `BSD-2-Clause OR Apache-2.0 OR MIT` | Other target or inactive |
| `zmij` | `1.0.23` | `MIT` | Default library/build |


[selected-mlx-c]: https://github.com/ml-explore/mlx-c/blob/a341b4925024b88b2c593468f16e12f5e17315da/LICENSE
[selected-mlx]: https://github.com/ml-explore/mlx/blob/1f8e74e3f12f31365464a6867c6579f0e9b29d85/LICENSE
[g1-lock]: ../../drafts/g1-mlx/Cargo.lock
[g4-lock]: ../../Cargo.lock

## G5a Cargo dependency additions

Versions and declared expressions come from the workspace Cargo lock and
`cargo metadata --offline --locked --format-version 1`. The shipping scope
below comes from `cargo tree -p resut --target aarch64-apple-darwin -e normal,build`.
`libc 0.2.191`, already inventoried for G4, now also appears in the Apple
Silicon runtime graph. G5a uses an original, bounded Safetensors reader.

| Crate | Locked version | Declared license | G5a scope |
| --- | --- | --- | --- |
| `block-buffer` | `0.12.1` | `MIT OR Apache-2.0` | Runtime |
| `const-oid` | `0.10.3` | `Apache-2.0 OR MIT` | Runtime |
| `cpufeatures` | `0.3.1` | `MIT OR Apache-2.0` | Runtime |
| `crypto-common` | `0.2.2` | `MIT OR Apache-2.0` | Runtime |
| `digest` | `0.11.3` | `MIT OR Apache-2.0` | Runtime |
| `errno` | `0.3.15` | `MIT OR Apache-2.0` | Runtime |
| `fastrand` | `2.5.0` | `Apache-2.0 OR MIT` | Test tooling |
| `hybrid-array` | `0.4.15` | `MIT OR Apache-2.0` | Runtime |
| `linux-raw-sys` | `0.12.1` | `Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT` | Other target |
| `rustix` | `1.1.6` | `Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT` | Runtime |
| `sha2` | `0.11.3` | `MIT OR Apache-2.0` | Runtime |
| `tempfile` | `3.27.0` | `MIT OR Apache-2.0` | Test tooling |
| `typenum` | `1.20.1` | `MIT OR Apache-2.0` | Runtime |
| `windows-sys` | `0.61.2` | `MIT OR Apache-2.0` | Other target |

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

## Release consequences and open questions

- For each shipped binary variant, inventory the resolved dependency graph
  and distributed content, including statically linked crates, bundled native
  libraries, vendor code, generated bindings and GPU assets. Capture package
  versions, features, commits, license choices and distribution scope. Preserve
  MIT copyright and permission notices. Include Apache license copies,
  applicable upstream NOTICE attributions and change notices for modified
  files as §4 requires. Package and inspect the notices with the binaries under
  REL-004. The project's MIT license covers original code. [MIT text][mit],
  [Apache-2.0 text][apache].
- P0 packages use explicit upstream acquisition and ship without weights.
  Review any proposed inclusion of tokenizer assets, templates, converted
  weights or third-party-derived fixtures and outputs on their own terms.
  Any authorized redistribution needs applicable license text, attributions
  and modification notices. Review attribution for converted or repackaged
  derivatives before distribution. Model cards establish the publisher's
  stated terms. They do not settle third-party rights in training inputs,
  generated content or external patent claims.
- **Open, model attribution.** Obtain or verify publisher attribution and
  any required NOTICE or separate terms for the repackaged Qwen encoders and
  bundle-specific tokenizer files. FLUX and Z shard metadata do not establish
  complete derivation of the encoder exports. Resolve the notice chain for the
  Z VAE and confirm the Z publisher's grant for the exact distributed assets if
  packaging them is proposed. The matching FLUX.1 VAE digest establishes
  published file identity, not a complete attribution record.
- **Open, binary contents.** Exact MLX/MLX C/binding revisions, vendored SDK or
  shader material, macOS SDK redistribution constraints where applicable, the
  resolved transitive dependencies and their notices are unreviewed until an
  actual release candidate exists. Reconcile package contents and linkage at
  G1 and release review. A registry declaration is not the final notices file.
- **Open, rights and use.** Review rights in generated evidence before
  publishing it. Obtain legal review if provenance, patents, trademarks,
  upstream terms or redistribution rights remain uncertain. Any unresolved
  material rights issue blocks release under GOV-006.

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

## G5b Cargo dependency additions

Declarations below are from locked Cargo metadata. Scope follows the
`resut-flux` dependency graph for `aarch64-apple-darwin`. Build/runtime
includes build scripts and procedural macros. MLX uses the G1-selected
MLX C and MLX core revisions listed above with Accelerate and Metal.
Release packaging must also reconcile native transitive inputs and notices,
including the statically built Oniguruma used by the tokenizer, the
MLX-linked native libraries and the compiled Metal shader library.

| Crate | Locked version | Declared license | G5b scope |
| --- | --- | --- | --- |
| `base64` | `0.13.1` | `MIT/Apache-2.0` | Build/runtime |
| `bindgen` | `0.72.1` | `BSD-3-Clause` | Build/runtime |
| `castaway` | `0.2.4` | `MIT` | Build/runtime |
| `cc` | `1.13.0` | `MIT OR Apache-2.0` | Build/runtime |
| `cexpr` | `0.6.0` | `Apache-2.0/MIT` | Build/runtime |
| `clang-sys` | `1.9.1` | `Apache-2.0` | Build/runtime |
| `cmake` | `0.1.58` | `MIT OR Apache-2.0` | Build/runtime |
| `compact_str` | `0.9.1` | `MIT` | Build/runtime |
| `crossbeam-deque` | `0.8.8` | `MIT OR Apache-2.0` | Build/runtime |
| `crossbeam-epoch` | `0.9.21` | `MIT OR Apache-2.0` | Build/runtime |
| `crossbeam-utils` | `0.8.23` | `MIT OR Apache-2.0` | Build/runtime |
| `crunchy` | `0.2.4` | `MIT` | Other target or inactive |
| `darling` | `0.20.11` | `MIT` | Build/runtime |
| `darling` | `0.24.1` | `MIT` | Build/runtime |
| `darling_core` | `0.20.11` | `MIT` | Build/runtime |
| `darling_core` | `0.24.1` | `MIT` | Build/runtime |
| `darling_macro` | `0.20.11` | `MIT` | Build/runtime |
| `darling_macro` | `0.24.1` | `MIT` | Build/runtime |
| `dary_heap` | `0.3.9` | `MIT OR Apache-2.0` | Build/runtime |
| `derive_builder` | `0.20.2` | `MIT OR Apache-2.0` | Build/runtime |
| `derive_builder_core` | `0.20.2` | `MIT OR Apache-2.0` | Build/runtime |
| `derive_builder_macro` | `0.20.2` | `MIT OR Apache-2.0` | Build/runtime |
| `either` | `1.19.0` | `MIT OR Apache-2.0` | Build/runtime |
| `esaxx-rs` | `0.1.10` | `Apache-2.0` | Build/runtime |
| `find-msvc-tools` | `0.1.17` | `MIT OR Apache-2.0` | Build/runtime |
| `fnv` | `1.0.7` | `Apache-2.0 / MIT` | Build/runtime |
| `glob` | `0.3.4` | `MIT OR Apache-2.0` | Build/runtime |
| `half` | `2.7.1` | `MIT OR Apache-2.0` | Build/runtime |
| `ident_case` | `1.0.1` | `MIT/Apache-2.0` | Build/runtime |
| `indexmap` | `2.14.2` | `Apache-2.0 OR MIT` | Build/runtime |
| `itertools` | `0.13.0` | `MIT OR Apache-2.0` | Build/runtime |
| `itertools` | `0.14.0` | `MIT OR Apache-2.0` | Build/runtime |
| `itertools` | `0.15.0` | `MIT OR Apache-2.0` | Build/runtime |
| `libloading` | `0.8.9` | `ISC` | Build/runtime |
| `log` | `0.4.35` | `MIT OR Apache-2.0` | Build/runtime |
| `mach-sys` | `0.5.4` | `GPL-3.0 OR Apache-2.0` | Build/runtime |
| `macro_rules_attribute` | `0.2.3` | `Apache-2.0 OR MIT OR Zlib` | Build/runtime |
| `macro_rules_attribute-proc_macro` | `0.2.3` | `Apache-2.0 OR MIT OR Zlib` | Build/runtime |
| `minimal-lexical` | `0.2.1` | `MIT/Apache-2.0` | Build/runtime |
| `mlx-internal-macros` | `0.34.0` | `MIT OR Apache-2.0` | Build/runtime |
| `mlx-macros` | `0.34.0` | `MIT OR Apache-2.0` | Build/runtime |
| `mlx-rs` | `0.34.0` | `MIT OR Apache-2.0` | Build/runtime |
| `mlx-sys` | `0.7.0` | `MIT OR Apache-2.0` | Build/runtime |
| `monostate` | `0.1.18` | `MIT OR Apache-2.0` | Build/runtime |
| `monostate-impl` | `0.1.18` | `MIT OR Apache-2.0` | Build/runtime |
| `nom` | `7.1.3` | `MIT` | Build/runtime |
| `num-complex` | `0.4.6` | `MIT OR Apache-2.0` | Build/runtime |
| `num_enum` | `0.7.6` | `BSD-3-Clause OR MIT OR Apache-2.0` | Build/runtime |
| `num_enum_derive` | `0.7.6` | `BSD-3-Clause OR MIT OR Apache-2.0` | Build/runtime |
| `onig` | `6.5.3` | `MIT` | Build/runtime |
| `onig_sys` | `69.9.3` | `MIT` | Build/runtime |
| `paste` | `1.0.15` | `MIT OR Apache-2.0` | Build/runtime |
| `pastey` | `0.2.3` | `MIT OR Apache-2.0` | Build/runtime |
| `pkg-config` | `0.3.34` | `MIT OR Apache-2.0` | Build/runtime |
| `ppv-lite86` | `0.2.21` | `MIT OR Apache-2.0` | Build/runtime |
| `prettyplease` | `0.2.37` | `MIT OR Apache-2.0` | Build/runtime |
| `proc-macro-crate` | `3.5.0` | `MIT OR Apache-2.0` | Build/runtime |
| `rand` | `0.9.5` | `MIT OR Apache-2.0` | Build/runtime |
| `rand_chacha` | `0.9.0` | `MIT OR Apache-2.0` | Build/runtime |
| `rand_core` | `0.9.5` | `MIT OR Apache-2.0` | Build/runtime |
| `rayon` | `1.12.0` | `MIT OR Apache-2.0` | Build/runtime |
| `rayon-cond` | `0.4.0` | `Apache-2.0/MIT` | Build/runtime |
| `rayon-core` | `1.13.0` | `MIT OR Apache-2.0` | Build/runtime |
| `rustc-hash` | `2.1.4` | `Apache-2.0 OR MIT` | Build/runtime |
| `ryu` | `1.0.23` | `Apache-2.0 OR BSL-1.0` | Build/runtime |
| `serde_spanned` | `1.1.3` | `MIT OR Apache-2.0` | Test |
| `shlex` | `1.3.0` | `MIT OR Apache-2.0` | Build/runtime |
| `shlex` | `2.0.1` | `MIT OR Apache-2.0` | Build/runtime |
| `spm_precompiled` | `0.1.4` | `Apache-2.0` | Build/runtime |
| `static_assertions` | `1.1.0` | `MIT OR Apache-2.0` | Build/runtime |
| `strsim` | `0.11.1` | `MIT` | Build/runtime |
| `thiserror` | `2.0.21` | `MIT OR Apache-2.0` | Build/runtime |
| `thiserror-impl` | `2.0.21` | `MIT OR Apache-2.0` | Build/runtime |
| `tokenizers` | `0.22.2` | `Apache-2.0` | Build/runtime |
| `toml` | `0.9.12+spec-1.1.0` | `MIT OR Apache-2.0` | Test |
| `toml_datetime` | `0.7.5+spec-1.1.0` | `MIT OR Apache-2.0` | Test |
| `toml_datetime` | `1.1.3+spec-1.1.0` | `MIT OR Apache-2.0` | Build/runtime |
| `toml_edit` | `0.25.21+spec-1.1.0` | `MIT OR Apache-2.0` | Build/runtime |
| `toml_parser` | `1.1.7+spec-1.1.0` | `MIT OR Apache-2.0` | Build/runtime |
| `toml_writer` | `1.2.0+spec-1.1.0` | `MIT OR Apache-2.0` | Test |
| `unicode-normalization-alignments` | `0.1.12` | `MIT/Apache-2.0` | Build/runtime |
| `unicode-segmentation` | `1.13.3` | `MIT OR Apache-2.0` | Build/runtime |
| `unicode_categories` | `0.1.1` | `MIT OR Apache-2.0` | Build/runtime |
| `winnow` | `0.7.15` | `MIT` | Test |
| `winnow` | `1.0.5` | `MIT` | Build/runtime |

The production Metal build used these native dependency inputs retained
from G1. The source receipts establish their identity and the license files
accompany the native sources under the local build tree.

| Native input | Version or revision | License |
| --- | --- | --- |
| {fmt} | 12.1.0 | MIT with the optional object-form exception |
| nlohmann/json | 3.11.3 | MIT |
| gguf-tools (gguflib) | `8fa6eb65236618e28fd7710a0fba565f7faa1848` | MIT |
| Apple Metal C++ headers | metal-cpp 26 | Apache-2.0 |

### Repository-local native setup

Kitware CMake 4.2.3 is a build-only tool. The verified macOS universal
archive carries the BSD-3-Clause license in
`CMake.app/Contents/doc/cmake/LICENSE.rst` and bundled component notices
under `CMake.app/Contents/share/cmake-4.2/Licenses`. Setup extracts it
under ignored `build/`. The version, source archive URLs and SHA-256
digests for CMake and the native dependencies above are recorded in
[tools/native/inputs.lock](../../tools/native/inputs.lock). MLX C remains
part of the Cargo-locked `mlx-sys` registry package. The setup introduces
no Engine runtime packages.

### G5c local runtime

G5c adds no registry packages to the lock graph. The MIT Engine-owned
`resut-daemon` crate uses the already inventoried `libc 0.2.191`,
`rustix 1.1.6` and `sha2 0.11.3`, and the existing `resut-flux` service
built on `mlx-rs 0.34.0`. The daemon links Apple SDK libraries
`libsqlite3` (SQLite upstream is public domain) and `libz` (upstream
zlib license). The binaries use the operating system libraries
dynamically. The Engine bundles no SQLite or zlib sources or libraries.

## G6b Cargo dependency reuse

The local MIT workspace crates `resut-model-mlx` and `resut-z-image`
reuse the locked MLX, half, tokenizers and test dependencies inventoried
for G5b. No third-party package or version was added.

## G9c packaged graph

The [G9c audit](../validation/G9c-legal-provenance.md) reconciles the normal
and build dependency graphs for the four archive variants and the separate
verification tool. The variant-specific `THIRD_PARTY_NOTICES.md` and
`licenses/` are generated from the locked selection. Historical milestone
tables above describe the selected inputs at those milestones.

All four variant graphs resolve 130 registry crates each. They carry the
same dependency versions. Observable and Research also build the
workspace's MIT `resut-mcp`. The current native inputs are
[locked](../../tools/native/inputs.lock). SQLite and zlib use macOS dynamic
libraries. The archives contain the MLX Metal library and statically linked
native runtime inputs, including Oniguruma 6.9.10 through
`onig_sys 69.9.3`. Its vendored COPYING file and the Unicode data license
under `regex-syntax` are carried in addition to the crate licenses.
The MLX bindings and macros need the upstream workspace MIT and Apache
texts omitted from their registry roots. The checked-in copies match at
both the pinned [0.34.0 binding and macro revision](https://github.com/oxiglade/mlx-rs/tree/73f6b47647ed5f573407f832ce7b97f9064da301)
and the [0.7.0 binding revision](https://github.com/oxiglade/mlx-rs/tree/01595fc4e05648175e4b52a5c209955ecdfb7638).
The separate vendored MLX C MIT text is retained.

The standalone verifier graph resolves 44 registry crates. The additional
locked versions below complement the earlier inventory and the dependency
declarations in [ADR 0021](../adr/0021-release-manifest-and-trust.md).
The separate OpenSSL 3.6.3 CLI in the local fixture kit includes its
Apache-2.0 license and upstream acknowledgements. Its source pin is in
[setup-openssl](../../tools/release/setup-openssl).

| Crate | Locked version | Declared license |
| --- | --- | --- |
| `base64` | `0.22.1` | MIT OR Apache-2.0 |
| `block-buffer` | `0.10.4` | MIT OR Apache-2.0 |
| `cpufeatures` | `0.2.17` | MIT OR Apache-2.0 |
| `crypto-common` | `0.1.7` | MIT OR Apache-2.0 |
| `curve25519-dalek` | `4.1.3` | BSD-3-Clause |
| `digest` | `0.10.7` | MIT OR Apache-2.0 |
| `ed25519` | `2.2.3` | Apache-2.0 OR MIT |
| `ed25519-dalek` | `2.2.0` | BSD-3-Clause |
| `generic-array` | `0.14.7` | MIT |
| `rustc_version` | `0.4.1` | MIT OR Apache-2.0 |
| `semver` | `1.0.28` | MIT OR Apache-2.0 |
| `sha2` | `0.10.9` | MIT OR Apache-2.0 |
| `signature` | `2.2.0` | Apache-2.0 OR MIT |
| `subtle` | `2.6.1` | BSD-3-Clause |
| `zeroize` | `1.9.2` | Apache-2.0 OR MIT |
