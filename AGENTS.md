# AGENTS.md — Resut Engine

A native image generator for Apple silicon, in Swift, Metal and MPSGraph. Five pinned models, a command line
tool (`resut`) and a local service (`resutd`). No outside packages.

## Read only what your task needs

| Task | Read |
|---|---|
| Any | This file and [PLAN.md](PLAN.md): current state and open items |
| Commands, service, files, formats | [schemas/README.md](schemas/README.md) and the [decision](docs/adr/README.md) for that area |
| Model math, GPU code, memory | [How the Engine calculates](docs/adr/0038-compute-and-accuracy.md), [memory budget](docs/adr/0023-memory-budget.md), the [spec](docs/specs/) of that model, [verification strategy](docs/validation/verification-strategy.md) |
| User documentation | [docs/README.md](docs/README.md) |
| Scope or acceptance | The matching IDs in the [requirements](docs/requirements/Resut_Engine_Requirements.md). Search for the ID, the file is long |
| How we work together | [Development process](docs/development-process.md) |

Skip `docs/validation/G3…`, `N1…`, `Q1…` and `T2…` unless you repeat a reference. Everything about the Rust versions
up to 0.5.1 is in the tag `swift-migration-evidence` and does not describe this code. If documents disagree, the order is:
requirements, decisions, this file, everything else. Report the contradiction.

## Code map

| Path | Contents |
|---|---|
| `swift/Sources/ResutContracts` | Public formats, limits, errors |
| `swift/Sources/ResutEngine` | Service, queue, history, model files, downloads, memory plans |
| `swift/Sources/ResutMetal` | GPU layer and Metal kernels |
| `swift/Sources/ResutModels` | Tokenizer, text encoders, denoisers, decoders, checks |
| `swift/Sources/{resut,resutd,resut-dev}` | Command line, service, developer checks |
| `swift/Tests`, `tests/fixtures` | Tests and their small inputs |
| `schemas` | The published JSON formats |
| `tools/oracle` | Python for reference recordings only. Never part of the product |

## Build and test

From the repository root:

```sh
mkdir -p build
export RESUT_GPU_LOCK="$PWD/build/engine.lock"   # on a shared Mac, the same path in all checkouts
sh swift/build.sh
sh swift/build.sh test
sh swift/Tests/install.sh
```

These need no model. Changes to the service, telemetry or package also need the
[other three variants](docs/install.md#build-variants). GPU tests are opt-in with `RESUT_GPU_TESTS=1`.
[What to run after which change](docs/validation/verification-strategy.md#5-after-a-change).

## Roles

One role per session. Nobody approves their own work.

| Role | Does | Does not |
|---|---|---|
| Researcher | Reads permitted sources, runs references as black boxes, writes specs and fixtures | Write product code or pass on source code, pseudocode, screenshots or comments |
| Implementer | Writes Swift, Metal, tests and documentation | Open research files or the source of other image engines, including cached copies |
| Reviewer | Checks a candidate against requirement IDs and reports findings | Edit product code |
| Owner | Decides on requirements, limits, merges, pushes, tags and releases | |

Implementers may use this repository, Apple's SDK and public documentation allowed by the
[clean-room rules](docs/provenance/clean-room-process.md). Exclude pages that show another engine's implementation.
Add one short line per milestone to
[sessions.md](docs/provenance/sessions.md), including any accidental exposure.

## Rules

- **Independence.** The Engine never depends on Studio, Benchmark or another client.
- **No outside packages.** Swift 6 with strict concurrency and system frameworks only. MIT for original work. English everywhere.
- **Stable names:** `resut`, `resutd`, `de.brampf.resut.engine`. Published formats change only under [0004](docs/adr/0004-compatibility.md).
- **Limits are frozen.** Only the owner may change a limit. Never replace a model or report something you did not measure.
- **Models** stay pinned and come from the normal Hugging Face cache. No silent downloads, no weights in Git.
- **The user's Mac.** Do not change system settings, the model cache or a running service to make a test pass. Tests use temporary folders.
- **Output** goes to `build/`, local recordings to `artifacts/`. Both are ignored by Git.
- **Source only.** No binaries, signing, installers or updaters.
- **Privacy.** This repository is public. Files, commits and pull requests contain no personal details, absolute local
  paths, host names, device identifiers, credentials or settings of local tools. Chip, memory and macOS version
  are fine. Check every change for this before you commit.

## Deliver

1. Work on a branch: `m/<ID>-short-name` for milestones, `spike/<name>` for experiments.
2. Add real regression tests. Run `git diff --check`.
3. Update PLAN, CHANGELOG and the affected pages. Documentation describes what **is**. History belongs in the changelog and in Git.
4. Name the commit, the checks you ran and the ones you did not. Then ask for a review.
5. Merging, pushing, tags and releases need the owner's approval.
