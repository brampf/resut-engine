# Design decisions

Each file describes a decision that applies **today**. When a decision changes, its file is rewritten.
Git keeps the old text.

| No. | Subject |
|---|---|
| [0001](0001-local-ipc-and-cli.md) | Commands, output and the local socket protocol |
| [0002](0002-paths-and-permissions.md) | Folders, permissions and exports |
| [0003](0003-runtime-limits.md) | Size limits, queue and deadlines |
| [0004](0004-compatibility.md) | Versions and compatibility |
| [0006](0006-schema-conformance.md) | Schemas and code must agree |
| [0007](0007-evidence-and-persistence.md) | Job history, retention and evidence bundles |
| [0008](0008-lifecycle.md) | States of jobs, models and the service, leases |
| [0011](0011-daemon-and-jobs.md) | The service and its jobs |
| [0017](0017-build-variants-and-measurements.md) | Build variants and measurements |
| [0023](0023-memory-budget.md) | Memory budget and loaded models |
| [0024](0024-source-releases.md) | Releases as source code |
| [0031](0031-hugging-face-cache.md) | Using the Hugging Face cache directly |
| [0035](0035-full-models-only.md) | Full models only |
| [0036](0036-qwen-image-turbo.md) | Qwen Turbo is the recommended Qwen model |
| [0038](0038-compute-and-accuracy.md) | How the Engine calculates, and the accuracy rule |

Limits of each model, such as sizes, steps and prompt length, are on the [models page](../models.md)
and in the [specs](../specs/).

**Missing numbers** belong to the Rust versions up to 0.5.1. Their rules are replaced or now part of a file above. The old
files are in the [`swift-migration-evidence` tree](https://github.com/brampf/resut-engine/tree/swift-migration-evidence/docs/adr).
Do not reuse the numbers. The next one is 0039.
