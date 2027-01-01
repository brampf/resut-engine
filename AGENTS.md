# AGENTS.md — Resut Engine

Read [README.md](README.md), [PLAN.md](PLAN.md), the
[requirements](docs/requirements/Resut_Engine_Requirements.md) and
[verification strategy](docs/validation/verification-strategy.md) first.
Use the active milestone's explicit assignments. Keep one role per session.

- Codex implementers write Swift, Metal, tests and docs. They cannot approve their work.
- Researchers supply sanitized specs and fixtures. Implementers and reviewers
  must never open the research workspace or third-party inference source,
  including cached and generated copies. The system SDK, public documentation
  and this project's own source are permitted. Record role, inputs, handoff
  hashes and any exposure in `docs/provenance/sessions.md` (GOV-001/002), as one
  short entry per milestone.
- Claude reviews milestones in a separate read-only session. Report against
  requirement IDs and gates. Only the decision owner approves requirement or
  tolerance changes, merges, publication, tags, releases and keys.

Never reuse an implementation session for research or vice versa.
Researchers must not write product code or pass upstream code, pseudocode,
screenshots or copied comments to implementers. Keep the research corpus
outside all repositories. Do not label a compromised process clean-room.

## Boundaries

The Engine must never depend on, link, take requirements from or require
any client. Clients build on the Engine CLI and schemas. Public contracts live in `schemas/`.
Use English, MIT for original work, Swift 6 strict concurrency, Metal and
system frameworks only. Preserve `resut`, `resutd` and the
`de.brampf.resut.engine` namespace. Keep model assets pinned. No implicit
downloads or weights, tokens, private paths, personal details, host identifiers
or raw evidence in Git. Use ignored `build/` for outputs and `artifacts/` for
local captures. Keep small deterministic fixtures in `tests/fixtures/`.
Python belongs only in isolated reference tooling. Production never depends on
experiments. Ship source only. No signing, binary distribution, packaging or updater code.
Never change global settings, permissions or system configuration to pass tests.
Use the normal Hugging Face cache. Keep provenance notes for local captures.
Never create signing keys, tags or releases or make repositories public
without explicit owner authorization.

- These repositories are public-release material. Tracked files (above all README and
  project documentation), commit messages and PRs never contain personal information
  or anything identifying the user's specific machine or local environment: absolute
  local paths, home or user names, workspace location, host names, serial numbers or
  device identifiers, local accounts, tool or agent configuration, credentials.
  Describing the reference hardware setup in general (chip, memory, OS version) is
  fine, and so is the configured git author identity. Use repository-relative paths
  and `$RESUT_GPU_LOCK`, and describe workspace-only material (logs, research) without
  its location. Before every commit, check the changed README and documentation for
  such references and remove them.

## Check and deliver

From the checkout root set `RESUT_GPU_LOCK` to the shared lock file. Run
`sh swift/build.sh`, `sh swift/Tests/install.sh` and `sh swift/build.sh test`.
Test writes use isolated temporary roots. Never mutate the user's cache or
contact a running user daemon. Add real regression tests. Check all affected
build variants as listed in README.

GPU runs require explicit opt-in (`RESUT_GPU_TESTS=1`) on the reference Mac.
Follow verification strategy §11, with the shared lock per case, a short
visual check in both precisions first, smallest cases first, an early
Engine image for comparison and native size last. Never loosen a frozen check,
substitute models or report an unmeasured result.

Work on the assigned milestone branch only. Check `git diff --check` and
`git diff --numstat`, review privacy and record the actual test tier and
remaining gaps. Update PLAN, README and CHANGELOG as appropriate. Commit
coherent slices when authorized. Never push or publish without authorization.

## Review

Use `m/<ID>-short-name` for milestones and `spike/<gate>` for spikes.
Record spike commands, versions, observations and the decision in
`docs/validation/`. When acceptance checks pass, set PLAN status to
`review` with the candidate commit, checks, tier and known limits.
Claude reports blocking findings to the implementing session. Merge to
main only after independent approval and the full suite on the candidate.
