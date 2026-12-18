# G9c README completeness audit

The review follows the kit's README without an Engine checkout. The development
procedures moved to [Engine development and external measurements](engine-development.md).

| Requirement item | README section | Evidence or open check |
| --- | --- | --- |
| REL-006 installation | Verify and install, Choose the managed paths and verify the offers, Activate and generate a PNG | Paths, commands, variant checks and fixture setup are explicit. Passed in the [clean-account run](G9c-install-journey.md#clean-account-result). |
| REL-006 quickstart | Configure the offline Klein model store, Activate and generate a PNG | Exact BF16 store paths and a standalone generation request. The export path and hash command are explicit. Generation and export passed in the clean-account run. |
| REL-006 supported models | Supported models and CLI examples | Pinned model revisions and installed precision profiles. Links to offline conversion and license inventory. |
| REL-006 compatibility | Compatibility | Engine SemVer policy, revision discovery and public schemas. |
| REL-006 CLI examples | Activate and generate a PNG, Supported models and CLI examples | Commands bind to the managed stable path. Job and artifact examples use generated IDs. |
| REL-006 offline operation | Configure the offline Klein model store | Preconverted-store and local original-import paths, with explicit separate snapshot acquisition. No model is downloaded by the Engine. |
| REL-006 external measurements | External measurements and development | Retains the lease, pinned workload sequence, timed CLI calls, physical footprint sampling, evidence schemas and collector options. |
| REL-006 security boundaries | Verify and install, Security boundaries | Independent pin, signature and archive checks, private roots, quarantined files, socket authorization, export and MCP scope. |
| REL-006 limitations | Support and limits | Reference system, packaging floor, physical refusal gap and linked test envelopes. |
| REL-016 official GitHub Releases | Verify and install | Exact official origin and release asset names. Production tooling and pin bootstrap are pending G10. |
| REL-016 trust anchor, OpenSSL and SHA-256 | Verify and install, Choose the managed paths and verify the offers | Out-of-band kit hash, untrusted fixture pin, separately authenticated production inputs, reference verifier and OpenSSL 3, verification before execution or extraction of package content. |
| REL-016 manual install and upgrade | Activate and generate a PNG, Upgrade, roll back and recover | User-scoped commands, signed identity checks, managed switch and health checks with the retained replay checkpoint. |
| REL-016 recovery | Upgrade, roll back and recover | Explicit retained rollback and journal recovery with the previous launcher and data paths. |
| REL-016 uninstall | Uninstall | Stops the authenticated managed daemon and checks removal of binaries and preservation of data. |
| REL-016 package manager and GitHub CLI | Verify and install | The kit supplies its verifier and OpenSSL. Review uses macOS shell tools and system Ruby. No Rust, Xcode or package manager is required on the review account. |

The independent [clean-account run](G9c-install-journey.md#clean-account-result) exercised AT-21 and AT-26 with
fixture-signed offers. A production download awaits G10.
The local [rehearsal record](G9c-install-journey.md) specifies its own scope.
