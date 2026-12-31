# SW7 · Source switch to 0.7.0

Preparation only. Keep the evidence checkout intact through qualification.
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
2. **Detach data and build identity.** Move exactly these five files from
   `crates/model-store/src/` to `swift/Sources/ResutEngine/Assets/`, unchanged.

   ```text
   flux-assets.json
   flux3-assets.json
   z-image-assets.json
   qwen-image-assets.json
   qwen-image-turbo-assets.json
   ```

   Use individual `.copy("Assets/…")` entries in Package.swift so bundle
   lookup stays flat. Update `Snapshot.manifest` in Tensors.swift, the Z path
   in Teacher.swift, swift/compare-cli.sh and tools/oracle/qwen_image_21.py.
   Compare each new file with `git show "$tag:crates/model-store/src/$name"`
   using `cmp`. Leave role tables under docs/specs, normal data and Metal
   sources in their targets, and both schema directories in place.
   Replace the Cargo.lock read in swift/build.sh. Proposed v1 convention
   pending owner agreement: use SHA-256 of Package.swift in the required
   legacy `cargo_lock_sha256` slot for Swift-only builds. Document the
   meaning, test it against the installed CLI and check both clients.
   Do not change published schemas. Remove this intermediate commit's Rust
   build dependency on the old asset paths by updating any compile-time
   includes in crates/model-store/src/catalog.rs and drafts/swift/teacher/src/main.rs.
   Run interop one last time.
3. **Retire migration tooling.** Remove the FluxSpike test target and all
   of drafts/ (including g1-mlx, g8b and swift/{control,teacher,flux3}).
   Retain production kernel tests, CPU exact replays, independent reference
   checks and generation in resut-dev. Separate them from TeacherBuild,
   Rust dump readers, teacher-only test entry points and `teacher-manifest`.
   Remove commands that require controls, including these scripts under swift/:
   `compare-{cli,service}.sh`, `test-roots.sh`, `z-{image,sweep}.sh`,
   `qwen.sh`, `flux3.sh`, `test-{qwen,flux3}-resume.sh` and `evidence.jq`.
   Keep geometry.sh. Preserve the Swift-only exact commands in the test
   instructions before retiring wrappers. Verify missing evidence cannot
   turn into a successful partial qualification. Historical paired comparisons
   run only from the tagged tree.
4. **Remove Rust and replace CI.** Delete crates/, .cargo/config.toml,
   Cargo.toml, Cargo.lock, rust-toolchain.toml and tests/support/. Keep
   tests/fixtures/. Remove tools/native/ and tools/metal/, tools/e5-compare,
   tools/q4-{size,support.rb,switch} and tools/staged-repeat (MLX counters).
   Keep tools/oracle/ isolated. Replace the Rust steps in .github/workflows/ci.yml
   with the offline Swift build, CPU suite and installer test on macOS.
   Audit .gitignore and THIRD_PARTY_NOTICES.md, preserving historical
   attribution. Check `git ls-files '*.rs' 'Cargo.*' '*/Cargo.*' 'rust-toolchain*'`
   is empty and `git grep -nE 'crates/|build/target|sw1-teacher|mlx.metallib|Cargo.lock' -- Package.swift swift tools .github`
   finds no live dependency.
5. **Publish the source layout.** Promote the SW7 README and AGENTS drafts
   to the root under their original names.
   Reconcile CLAUDE.md with the role assignments. Update PLAN and complete
   the two pending CHANGELOG comparisons. Removing crates/mcp and
   tools/native/measure-mcp.rb ends the server and its acceptance exercise.
   Check all four build variants, CI, startup instructions and staged files
   for stale server requirements. Preserve v1's empty `mcp_tools`, valid
   feature vocabulary, evidence-bundle schema and fixtures, ADRs and
   historical release notes. The Rust 0.5.x line retains the server.

Final tree: Package.swift, swift/{Sources,Tests} and build/install/geometry
scripts, schemas/, tests/fixtures/, tools/oracle/, docs/, CI and root
project files. From a clean checkout run the README commands in each variant,
verify all seven installed entries outside the checkout, then run the
opt-in GPU and client checks on isolated roots. Record warnings and SHA.
Only the owner decides on merge and the separate release tag.
