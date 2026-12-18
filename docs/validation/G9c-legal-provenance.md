# G9c legal and provenance audit

Scope covers the locked arm64 macOS builds, both fixture offers, the local
verification tools, the tracked source and reachable Git history. The
findings are an inventory and evidence record for AT-18 and OD-11.

## Dependencies and archive contents

Compared each variant's `cargo tree --locked --offline --target aarch64-apple-darwin
-e normal,build` with `cargo metadata --locked --offline --filter-platform
aarch64-apple-darwin --format-version 1`, the archive file lists and the
notice rows. The selection used no default Engine features, then added
`telemetry`, `profiling` or `diagnostics` as appropriate, and
`resut-mcp` for Observable and Research. Each resolved 130 registry crates
with matching name, version and license declarations and a license file
directory. Both versions have the same notices for each variant. Build
dependencies are included conservatively. Checked the verifier separately
with `-p resut-release`: 44 matching registry entries.

Compared the source distributions' license, COPYING and NOTICE names with
the payload. Added the pinned upstream license texts omitted from the
four MLX binding and macro package roots, as well as Oniguruma's vendored
COPYING and the nested Unicode table license. The separate mlx-c license
already shipped. Component rows now identify mlx-c, Oniguruma, Unicode
data and the versions from the native input lock. The {fmt} license
carries an optional object-form exception. The five native runtime input
license files match the pinned MLX, {fmt}, nlohmann/json, gguflib and
metal-cpp inputs. The {fmt} documentation tool's Python license belongs
to its source documentation tooling. CMake, Clang and the Metal compiler
build the package and are absent from its contents. `otool -L` shows
macOS-provided libraries and frameworks including dynamically linked
SQLite and zlib. Neither library is bundled. The standalone OpenSSL tool
uses static OpenSSL libraries and ships the upstream license and
acknowledgements. See the [inventory in the historical checkout](https://github.com/brampf/resut-engine/blob/88c5d22/docs/provenance/license-inventory.md#g9c-packaged-graph).

Checked the extracted archives and review kit with file listings and
binary inspection. Observed the expected Engine executables and
`mlx.metallib`, contracts, documentation, build provenance and license
files. The small public schema fixture archives contain synthetic test
data. Fixture private PEMs are excluded by the packager and absent from
the kit. Weights, registered original tokenizer files, model conversion
files and credentials were absent in the inspected builds. The package
Metal library derives from the pinned native inputs.

## Pinned model declarations

Requeried immutable Hub metadata with `api/models/.../revision/<revision>?blobs=true`
and checked the pinned publisher license files for Klein and Qwen. Klein is
the distilled 4B release, marks Apache-2.0, includes `LICENSE.md` and is
ungated. The pinned Z-Image-Turbo metadata and card mark Apache-2.0, with
no standalone LICENSE or NOTICE in its file listing. The Qwen3-4B
`LICENSE` includes the Apache-2.0 declaration and 2024 Alibaba Cloud
attribution. FLUX.1-schnell reports Apache-2.0 and auto-gating. Its
published VAE LFS digest is corroborating attribution evidence. The
Engine install requires the separately obtained pinned Klein files only
for the quickstart. [Pinned model sources and component details](../provenance/license-inventory.md#model-releases-and-license-text).

## Git history and clean-room record

Enumerated `git rev-list --objects --all`, checked object types and sizes
with `git cat-file --batch-check`, and scanned reachable named blob bytes
for weight container signatures, LFS pointers, credential patterns and
builder paths. Reviewed filenames across reachable revisions for
checkpoint, key and vendored-source indicators. The two intentionally
untrusted E2 fixture PEMs were the only credential-pattern hits. The
largest blobs were the tracked Klein numerical manifests (about 1.4 MB).
The four tracked reference `.bin` files are seeded noise fixtures, as
recorded in the handoffs. Inspected tracked build, fixture, oracle and
license directories for unexpected source copies. These checks found no
model weights, live token patterns or unexplained vendor trees. They do
not establish the origin of every line of history or detect arbitrary
secrets, transformed weights or copied expression. The scan covers
reachable refs. It does not cover discarded objects, local reflogs,
research storage, subprojects or artifacts outside this checkout.

Read the role and exposure records, review dispositions and historical
hash mapping. Rehashed the seven tracked specification files, six
reference fixture files, three R2 fixtures, the R1 block fixture, the
schema 8 tolerance file and the E2 trust inputs against the applicable
later handoffs and freezes. Older handoff hashes describe older revisions.
The prior path rewrite preserves a commit mapping. The session register
records the G0 metadata responses with patch fields confined to research,
the G3 research-only incidental process path, and the R1 target-source
pointer that was removed before sanitization acceptance. G9a recorded a
compiler diagnostic with an upstream include directive. The recorded
reviews and scope boundaries do not identify an unresolved transfer of
target implementation material into the production Engine. The raw
research evidence, process access logs and prior model training exposure
were outside this audit.

## Questions for the decision owner before publication

- Have the compiled shaders, generated bindings, Apple SDK use and
  metal-cpp inputs reviewed for the intended redistribution and required
  notices. This audit identified the inputs and license files.
- Decide whether any externally derived model assets, tokenizer files or
  generated evidence will be distributed in future. If so, resolve the
  Qwen attribution chain, the Z VAE's upstream declaration and any bundle
  NOTICE and derivative obligations first.
- Resolve outstanding patent, trademark and third-party rights questions
  under OD-11, and choose the controlled production verifier, OpenSSL and
  publisher-pin bootstrap under G10. This milestone uses fixture trust.
