# AGENTS.md — Resut Engine

Read [README.md](README.md), [PLAN.md](PLAN.md), the
[requirements](docs/requirements/Resut_Engine_Requirements.md) and
[verification strategy](docs/validation/verification-strategy.md) first.
Use the active milestone's explicit assignments. Keep one role per session.

- Implementers write Swift, Metal, tests and docs. They cannot approve their work.
- Researchers supply sanitized specs and fixtures. Implementers and reviewers
  must never open the research workspace or third-party inference source,
  including cached and generated copies. The system SDK, public documentation
  and this project's own source are permitted. Record role, inputs, handoff
  hashes and any exposure in `docs/provenance/sessions.md` (GOV-001/002).
- Independent reviewers use a separate read-only session. Report against
  requirement IDs and gates. Only the decision owner approves requirement or
  tolerance changes, merges, publication, tags, releases and keys.

## Boundaries

Keep the Engine independent of clients. Public contracts live in `schemas/`.
Use English, MIT for original work, Swift 6 strict concurrency, Metal and
system frameworks only. Preserve `resut`, `resutd` and the
`de.brampf.resut.engine` namespace. Keep model assets pinned. No implicit
downloads or weights, tokens, private paths, personal details, host identifiers
or raw evidence in Git. Use ignored `build/` for outputs and `artifacts/` for
local captures. Keep small deterministic fixtures in `tests/fixtures/`.
Python belongs only in isolated reference tooling. Production never depends on
experiments. Ship source only. No signing, updater or system setting changes.

## Check and deliver

From the checkout root set `RESUT_GPU_LOCK` to the shared lock file. Run
`sh swift/build.sh`, `sh swift/Tests/install.sh` and `sh swift/build.sh test`.
Test writes use isolated temporary roots. Never mutate the user's cache or
contact a running user daemon. Add real regression tests. Check all affected
build variants as listed in README.

GPU runs require explicit opt-in (`RESUT_GPU_TESTS=1`) on the reference Mac.
Follow verification strategy §11, with the shared lock per case, a short
visual smoke first and native size last. Never loosen a frozen check,
substitute models or report an unmeasured result.

Work on the assigned milestone branch only. Check `git diff --check` and
`git diff --numstat`, review privacy and record the actual test tier and
remaining gaps. Update PLAN, README and CHANGELOG as appropriate. Commit
coherent slices when authorized. Never push or publish without authorization.
