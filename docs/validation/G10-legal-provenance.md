# G10 source-release legal and provenance audit

AT-18 and OD-11. The source release consists of tracked source,
documentation, schemas and fixtures. Cargo, the native setup and the
model acquisition instructions fetch separate inputs. No dependencies,
weights, compiled shader, executable or review kit are uploaded as
release assets. The [G9c legal audit](G9c-legal-provenance.md) records the
earlier package scope.

- Compared the full locked Cargo registry inventory and native input lock
  with [Third-party notices](../../THIRD_PARTY_NOTICES.md). The notices
  list 179 locked registry packages, with 130 in each arm64 build/runtime
  graph, and identify nested MLX C, Oniguruma and Unicode material. The tracked MLX
  binding license files carry their original upstream terms.
- Checked the [model receipts](https://github.com/brampf/resut-engine/tree/swift-migration-evidence/crates/model-store/src) and pinned
  [publisher declarations](../provenance/license-inventory.md#model-releases-and-license-text).
  The quickstart acquires 18 Klein assets and verifies them against the
  committed catalog. The [publication audit](G10-publication-audit.md)
  covers the tracked files and reachable history, including reference
  fixtures, old fixture archives and keys.
- The [clean-room session register](../provenance/sessions.md) and prior
  audit record the review and known incident dispositions. This review is
  limited to the Engine repository and public license and asset metadata.

The source-only rights questions for the decision owner are whether the
checked-in upstream license copies and reference fixtures have the needed
attributions, whether the native-input and Cargo notices adequately
describe the intended source and build workflow, and whether patent,
trademark, or other third-party terms affect publishing the source and
its pinned acquisition instructions. Review the Apple SDK, Metal C++
and toolchain terms for that workflow. See the
[license inventory](../provenance/license-inventory.md).
