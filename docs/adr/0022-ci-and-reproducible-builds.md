# 0022 Hosted CI and repeatable native builds

> **Written for the Rust Engine.** Where it names Rust crates, Cargo or MLX, read it as history. [ADR 0038](0038-native-swift-engine.md) describes the Swift Engine.

Requirements REL-005, REL-008, REL-011 and NFR-007.

[Engine CI](../../.github/workflows/ci.yml) runs on pushes to `main`, pull
requests and manual starts on GitHub-hosted arm64 macOS. Its jobs are skipped
while the repository is private (user decision, 2026-12-18): one run uses about
30 billed macOS minutes, and the free plan includes about 190 a month for private
repositories. Standard runners are free for public ones. Until publication the
same checks run locally on the reference Mac for each milestone. A skipped job is
not a passing check, so a release still needs a completed run on its commit. Checkout is pinned to a full commit
SHA and does not persist credentials. The workflow token has read-only
contents access. Jobs use fresh runner storage with zero shared caches.

The CPU job runs formatting, both Clippy configurations and the workspace
suite with GPU opt-in unset and the MLX Metal backend disabled. The Metal
matrix builds the four [variants](0017-observability-builds.md) using the
release profile. Each job verifies the CLI's clean commit, features,
variant, architecture, build profile and binary digest. Each checks for
the daemon and its Metal library, with MCP required only in Rust Observable and
Research builds. The physical GPU and model tiers remain on the reference Mac.

Use the [native setup](../validation/engine-development.md#development-checks)
from ADR 0005 and the pinned Rust version, Cargo lockfile and hash-verified
native inputs. On the runner, download Xcode's Metal component if preflight
fails to launch it. Preflight invokes the wrapper used by CMake. Record
Apple tool versions when comparing builds because the hosted image may change.

The [G9a archive comparison](../validation/G9a-ci-reproducible.md) is historical
evidence for the former fixture packager. Source CI checks the inputs and
build identity. Publication follows [ADR 0024](0024-source-releases.md).
