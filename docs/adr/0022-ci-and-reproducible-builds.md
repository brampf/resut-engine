# 0022 Hosted CI and repeatable native packaging

Requirements REL-005, REL-008, REL-011 and NFR-007. Scope is G9a.

## Trust and execution

Run [Engine CI](../../.github/workflows/ci.yml) only on pushes to `main`
and `m/*` on GitHub-hosted arm64 macOS. Checkout is pinned to a full commit
SHA and does not persist credentials. The workflow token has read-only
contents access. All jobs use fresh runner storage with zero shared caches.
Packages and unsigned manifests stay in the job. Release publication,
signing, tag protection and key custody follow the release gate and
[ADR 0021](0021-release-manifest-and-trust.md).

Run fmt, both Clippy configurations and the entire workspace suite with
GPU opt-in unset. Hosted checks compile MLX with the Metal backend disabled
so CPU operations can allocate arrays on hosts without a Metal device.
They run the same maintained tests. A separate native matrix builds and
packages the four variants in [ADR 0017](0017-observability-builds.md)
with the Metal backend enabled. The physical GPU and model tiers remain
on the reference Mac.

CI checks the v1 E2 fixture outcomes using the Engine verifier and OpenSSL
3.6.3. The fixture verifier uses `--fixture --at … --os 27.0.0` to match
the workspace test's clock and OS inputs on hosted macOS 26. Release mode
reads the actual host OS and clock.
[The setup script](../../tools/release/setup-openssl) verifies the SHA-256
of the official OpenSSL release archive, builds it with the selected Xcode
compiler and keeps a static-library-linked CLI under ignored
`build/release-tools/`. It requires the macOS Perl and make tools.
Run `OPENSSL="$(tools/release/setup-openssl)" tools/release/check-openssl`
after `cargo build --locked -p resut-release` to reproduce the check.

## Native build and archive

Use the [checked-in native setup](../validation/engine-development.md#development-checks) from
ADR 0005 and the pinned Rust version, Cargo lockfile and hash-verified native
input lock. On the runner, download Xcode's Metal component if preflight
cannot launch the compiler. Preflight invokes the same wrapper used by
CMake and gives the exact install command on failure. A session whose
launcher cannot resolve an installed compiler may explicitly select that
compiler and use the selected Xcode SDK.

For archive comparison, package the same commit in the same checkout with
the same build inputs and tool versions, using separate empty Cargo target
directories. The packager checks the CLI's clean commit and feature identity
and requires a Metal library built alongside the binaries. The archive uses
sorted paths, fixed file modes, zero tar timestamps, fixed tar ownership,
and a fixed gzip timestamp. Provenance records the source commit, version,
Cargo flags, lockfile digests, expanded variant features, binary hashes,
Xcode, SDK, Metal, Clang, CMake, Rust, Cargo, Ruby, zlib and tar versions.
Runner image and run identity stay in Actions logs, so run-specific values
do not change package bytes. The hosted image and selected Apple tools can
change over time. Compare archives within the recorded toolchain and input
boundary. [G9a validation](../validation/G9a-ci-reproducible.md).
