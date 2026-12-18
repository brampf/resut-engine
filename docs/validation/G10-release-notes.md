# Resut Engine 0.1.0 release notes

Draft for the first source release.

Resut Engine generates images locally on Apple Silicon. The `resut` CLI
starts the per-user daemon, verifies and converts pinned model snapshots,
submits jobs and exports PNGs. FLUX.2 Klein 4B and Z-Image-Turbo support
BF16 and separately converted 8-bit and 4-bit profiles. Jobs and model
state persist locally. Observable and Research builds optionally expose
read-only evidence through `resut-mcp`.

Clone the release tag with Git and build with full Xcode and its Metal Toolchain, rustup
and the pinned Cargo and native inputs. The [README](../../README.md)
walks through setup, building Standard, acquiring Klein and exporting the
first image. [Third-party notices](../../THIRD_PARTY_NOTICES.md) identify
build dependencies. The release page supplies notes and the source
archives generated from the tag. These archives lack Git metadata and
cannot be built.

The physical reference results cover Apple M5 Pro, 64 GB, macOS 27.3.
Other hardware and OS combinations are unverified. Generation is local
text-to-image from explicitly acquired models. Deliberate physical
memory-pressure refusal remains unqualified. Packed-profile speed and
quality results apply to the measured workloads. See the
[support matrix](G10-support.md) and
[source-candidate verification](G10-source-release.md).
