# 0021 Release manifest, local packaging and publisher trust

> **Superseded 2026-12-18.** The user decided that the Engine is released as source
> only ([requirements §13.1](../requirements/Resut_Engine_Requirements.md#131-source-only-releases)).
> Nothing below will be used for a release. G10 removes the code it describes.

Requirements REL-001–009, REL-011–012, REL-016–017, AT-23, AT-25, OD-13–014.
E2 defines the contract. G9 qualifies physical support. G10 provisions and
exercises production trust, publication and recovery.

## Assets and selection

The publisher identity is the GitHub repository `brampf/resut-engine` and the
product identifier is `resut-engine`. Discover tags and assets in the official
repository. A release supplies one `release-manifest.json` and its
`release-manifest.sig` for all four archives. Download the chosen archive by
its exact signed basename from that tag's assets. GitHub delivery redirects
are allowed. Signed metadata supplies no URL or alternate origin.

| Variant | CLI/daemon collectors | Extra executable |
| --- | --- | --- |
| Minimal | None | |
| Standard | Telemetry | |
| Observable | Telemetry, profiling | `resut-mcp` |
| Research | Telemetry, profiling, diagnostics | `resut-mcp` |

This is the compiled feature progression in ADR 0017 and the MCP distribution
policy in requirements §8.1. The authoritative CLI build identity is embedded
verbatim in each archive entry. The optional MCP digest advertises the
separately built MCP executable. All variants carry the same SemVer, Git
commit, CLI/IPC/discovery revisions, native arm64 target and minimum macOS
version. The packages declare macOS 27.0.0 as a packaging floor.
Physical qualification covers macOS 27.3 on the reference M5 Pro, 64 GB.

### Manifest requirements and enforcement

| Property | Revision 1 JSON Schema | Reference verifier | Packager and publisher |
| --- | --- | --- | --- |
| `cli_build.dirty: false` | Required boolean | Requires `false` on every entry, including fixtures | The packager requires a clean working tree and checks the emitted identity. The publisher must apply release-mode verification to staged inputs. |
| `cli_build.profile: release` | Required identifier | Requires `release` on every entry, including fixtures | The packager builds with Cargo's release profile and checks the emitted identity. The publisher verifies it before publication. |
| All four variants | Requires one to four archive entries | Release mode requires four distinct recognized variants. Fixture mode accepts a subset, with no duplicates, and still requires the selected variant. | The packager builds one variant per call and emits a one-entry fixture manifest. The publisher must assemble one manifest for all four archives, verify each and sign through the G10 gate. |

These are normative acceptance rules in the existing verifier. The
single-variant signed fixtures exercise the fixture exception. The JSON
Schema describes the common structure. It does not enforce these
cross-field or mode-specific rules. G9c changes their documentation only.

Assets use `resut-engine-<SemVer>-macos-arm64-<variant>.tar.gz` and
`v<SemVer>` tags. SemVer build metadata is excluded from release versions.
An immutable archive contains `bin/resut`, `bin/resutd`, `bin/mlx.metallib`,
and variant-appropriate `bin/resut-mcp`, plus Engine contracts, licenses,
notices and build provenance. The archive uses regular files under those
relative paths. Engine-owned assets carry no weights. The manifest binds
each archive's size and SHA-256, the CLI build and its binary digest, the
daemon binary digest and any MCP binary digest. Archive integrity covers
its other contents. Verify the archive before trusting its contents or
executing a program from it. `SHA256SUMS` is a convenience copy of the
authenticated hashes. Consumers take digests from the verified manifest.
The packaged provenance identifies the commit, toolchain, flags, feature
set, input lock, SDK and binaries. G10 adds release workflow provenance.

Select the highest compatible stable SemVer from authenticated offers. The
client supplies its allowed SemVer interval, inclusive CLI, IPC and discovery
revision ranges, actual host architecture and OS, and explicit variant.
Prereleases require explicit opt-in and use normal SemVer precedence. The
manifest flag must agree with the version. Reject unsupported revisions,
unexpected variants and unsupported platforms. Revision 1 metadata and
local pins are each capped at 64 KiB, use UTF-8 JSON with unique member
names and closed shapes. Validate the schema and apply the cross-field
and host policy even when the signature is valid.

`issued_unix` and `expires_unix` are integer UTC seconds. Accept only within
`[issued_unix, expires_unix)` using a reliable local clock and a lifetime of at
most 30 days. The same monotonic positive `sequence` spans all variants and
keeps increasing across key rotation. Retain the highest accepted version
and sequence together in the managed root. A new accepted offer must exceed
both values. Preserve this checkpoint across explicit rollback and uninstall.
A fresh, authenticated offer can still be suppressed or replayed to a client
with no prior checkpoint while the offer and pin are valid. A signed pin floor,
trusted clock and expiry bound that exposure. G10 must qualify how currently
installable releases stay discoverable through authenticated fresh offers
without replacing immutable versioned archives.

## Signature, bootstrap and recovery

`release-manifest.sig` is exactly 64 raw signature bytes. Plain Ed25519 signs
the complete manifest file, including its original whitespace and final
newline. Enforce the algorithm by manifest revision. `key_id` is in the
signed document. It identifies exactly one locally pinned public key.
Clients with multiple pins may use the unsigned-as-yet ID only as a lookup
hint in that local set. After signature verification, compare the signed
ID with the selected pin. There is no remote key lookup or discovery by ID.
A stale or missing pin, signature, archive, clock or authenticated offer
blocks installation. CryptoKit consumes the decoded 32 bytes as
`Curve25519.Signing.PublicKey(rawRepresentation:)` and the signature as
raw bytes. The OpenSSL procedure wraps those bytes in the Ed25519
SubjectPublicKeyInfo header solely for its public-key input.

A revision 1 pin records its purpose, key ID, canonical RFC 4648 padded
base64 encoding of the raw 32-byte public key, its issuance window and
minimum sequence. Its `valid_from_unix`, `valid_until_unix` bound the
complete manifest validity interval. Bootstrap production pins through an
already authenticated channel independently of release assets, such as a
reviewed client trust-store update or a separately pinned recovery
authority. The pin's sequence floor is local trust data. Never take the
initial pin, window or sequence floor from the offered release.

Provision a product-dedicated production signing key at G10. Planned
rotation preprovisions the new key with a distinct ID, activation time and
sequence floor through the authenticated trust channel. During an overlap
accept only pins valid for the offered manifest. Stop signing with the old
key at cutover and remove it from trusted clients at retirement. Maintain
one sequence across the cutover. A manifest signed with a retiring key
cannot authorize a replacement pin.

On suspected compromise, halt signing and publication, revoke the old
pin through the independent trust channel, and provision a new pin with a
floor above the last legitimate published sequence. Keep verified releases
and their original metadata for audit. If forged metadata advanced a
client's checkpoint, an independently authenticated recovery update must
explicitly repair the checkpoint before normal update verification resumes.
Require user authorization for that procedure. Release discovery alone
cannot reset state. Restrict signing, workflow and publication privileges,
protect branches and tags, pin external workflow actions and review
publication. Keep encrypted offline backups under split custody with
access logged. Test recovery without exposing key material to source,
build logs, release artifacts or general CI. Sign only reviewed staged
outputs after validation. G10 owns these operational checks.

Fixture pins and manifests use purpose `fixture`. The reference verifier
requires explicit fixture mode and also denies the committed fixture public
keys in release mode even if their pin metadata is relabeled. Their private
keys are intentionally public and may only be used for synthetic acceptance
and local package checks. No production trust anchor is provisioned in E2.
Developer ID signing and notarization are separate from publisher signature
verification and are deferred to the release gate.

## Dependencies

`resut-release` uses maintained `ed25519-dalek` with strict signature
verification. The package builder uses repository tooling and the macOS and
Ruby standard tools. The verifier is separate from the Engine executables.

| Dependency added or reused | License |
| --- | --- |
| ed25519-dalek, curve25519-dalek, subtle | BSD-3-Clause |
| curve25519-dalek-derive, ed25519 | Apache-2.0 OR MIT |
| fiat-crypto | MIT OR Apache-2.0 OR BSD-1-Clause |
| base64 0.22, semver, rustc_version, zeroize | MIT OR Apache-2.0 |
| sha2 0.10 (Ed25519 dependency), generic-array | MIT |
| block-buffer 0.10, cpufeatures 0.2, crypto-common 0.1, digest 0.10 | MIT OR Apache-2.0 |
| base64ct, const-oid 0.9, der, pkcs8, signature, spki | Apache-2.0 OR MIT |
| getrandom 0.2, rand_core 0.6, wasi 0.11 | MIT OR Apache-2.0 (wasi also offers Apache-2.0 WITH LLVM-exception) |
| sha2 0.11, rustix, serde, serde_json (already present) | MIT OR Apache-2.0, with rustix also allowing Apache-2.0 WITH LLVM-exception |

The lockfile contains alternate-target and optional dependencies. The release
notices inventory covers the selected binary build. The isolated OpenSSL CLI
used to cross-check fixtures is under the Apache-2.0 license and is local
verification tooling. It is not a workspace dependency.
