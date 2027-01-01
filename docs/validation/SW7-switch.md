# SW7 · Source switch to 0.7.0

The dual-engine tree is preserved at `swift-migration-evidence`.
Each numbered step below is a separate commit. Stop on any failed check.

1. **Freeze the comparison.** Record the candidate SHA, both toolchains,
   pinned snapshots, external capture digests, build manifests, numerical
   results and image comparisons. Finish the five-model switch, long run,
   Studio acceptance and Benchmark comparison. Ask the owner to tag the
   complete dual-engine source (suggested name `swift-migration-evidence`)
   before deleting anything. Use the actual evidence SHA for each result
   if it predates the tag. A checkout of the tag retains the Cargo workspace,
   native setup, locked inputs, Swift witnesses, teacher/control binaries'
   sources and runners. Reproduction requires the matching SDK, model files,
   external captures and Rust build inputs. Rebuild both sides using
   `sh drafts/swift/teacher/build.sh`, regenerate all receipts and rerun the
   per-model commands in the SW reports. A tag contains neither captures nor
   accepted receipts. A new build cannot inherit an old pass.
2. **Detach data and build identity — done.** Moved these five files from
   `crates/model-store/src/` to `swift/Sources/ResutEngine/Assets/`, unchanged.

   ```text
   flux-assets.json
   flux3-assets.json
   z-image-assets.json
   qwen-image-assets.json
   qwen-image-turbo-assets.json
   ```

   Each file matched `git show "swift-migration-evidence:crates/model-store/src/$name"`
   byte for byte with `cmp`. Individual SwiftPM copies preserve flat bundle
   lookup. Rust catalog and teacher includes, verification tools, scripts
   and live documentation links use the new paths. Historical digest logs
   retain the paths at capture time.

   Swift builds put the SHA-256 of Package.swift in v1’s legacy
   `cargo_lock_sha256` field. `sh swift/Tests/install.sh` checks the installed
   CLI against the manifest. Rust still hashes Cargo.lock. Schemas are unchanged.
   Final service interop passed. CLI interop passed with only the intentional
   build-manifest hash difference excluded.

3. **Retire migration tooling — done.** Removed FluxSpike, drafts, sweeps,
   paired comparison scripts, teacher tools and control readers. The
   [evidence tag](https://github.com/brampf/resut-engine/tree/swift-migration-evidence)
   retains those commands and their original qualification rules.
   The Swift suite keeps kernel tests, fixture checks and exact replay.
   See [test commands](../../README.md#reference-checks) for authenticated
   captures and independent comparisons. Missing captures fail. Retired
   paired commands cannot fall back to an exact-only run.

4. **Remove Rust and replace CI — done.** Removed the Cargo workspace,
   toolchain configuration, Rust test support, native and shader setup,
   E5 and Q4 comparisons, and staged-repeat. Kept the fixtures and isolated
   oracle. CI checks the Swift tree for Rust files, then builds, stages
   and CPU-tests all four variants. Private repositories skip these jobs.
   Xcode and macOS SDK 27.3 are required. Hosted availability is unverified.
5. **Publish the source layout — done.** Promoted README and AGENTS,
   clarified review roles, updated PLAN, notices and CHANGELOG, and recorded
   the requirements amendment. Rust 0.5.x retains its MCP server. The Swift
   tree keeps the published v1 vocabulary, empty `mcp_tools`, evidence
   bundle schema, fixtures and historical release notes.

Final tree: Package.swift, swift/{Sources,Tests} and build/install/geometry
scripts, schemas/, tests/fixtures/, tools/oracle/, docs/, CI and root
project files. From a clean checkout run the README commands in each variant,
verify all seven installed entries outside the checkout, then run the
opt-in GPU and client checks on isolated roots. Record warnings and SHA.
Only the owner decides on merge and the separate release tag.

Local CPU check, 2027-01-01, steps 4–5 on `3531e24`. Standard, minimal,
observable and research built offline in an isolated source copy. Each
passed 147 tests, the installer test and a seven-entry install outside
the checkout with matching variant. SwiftPM warned that the native build
system flag is deprecated. The sandbox denied a scheduling priority change.
GPU, client and hosted CI runs remain separate.
