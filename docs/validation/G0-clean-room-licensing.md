# G0 findings on clean-room process and licensing

Observed 2026-12-05 UTC against Engine baseline
`a6801270fcf916458d56632d637c53ea0bf5cedc`. See the
[workflow](../provenance/clean-room-process.md),
[license inventory](../provenance/license-inventory.md) and
[session register](../provenance/sessions.md).

## Evidence and checks

- Queried `https://huggingface.co/api/models/<repo>/revision/<sha>?blobs=true` for
  archived file listings, gating, license metadata and published blob identities.
  Read pinned model cards, license files and a small set of configuration JSON
  through `https://huggingface.co/<repo>/raw/<sha>/<path>`. The FLUX.1-schnell
  raw card returned HTTP 401. The public listing provided its Apache-2.0 label,
  gating status and VAE blob metadata.
- Queried `https://crates.io/api/v1/crates/<crate>/<version>`, read license files
  in versioned docs.rs package views, and read pinned repository license files
  for MLX, MLX C and the two binding crates. The upstream VCS metadata ties the
  binding license files to the published packages. No workspace dependency
  graph or release binary exists yet.
- Ran `python3 ../research/g0/check.py` against saved metadata.
  The check passed for all four pinned Hub listings, the five roles in each P0
  bundle, Qwen architecture configuration and tokenizer blob comparisons, the
  partial match of Z's Qwen encoder shards, and Z's matching FLUX.1 VAE weight
  digest and differing config. Digests came from publisher metadata.
- `git -C ../research rev-parse --is-inside-work-tree`
  confirmed the research workspace is outside a Git working tree.
  SHA-256 for the candidate documents was computed with `shasum -a 256` and is
  recorded in the session register.
- Tools used include Python 3.9.6, curl 8.7.1 and jq 1.7.1. This was a
  documentation and metadata check. The pure, GPU and model test tiers were
  inapplicable. No weights were downloaded and no inference ran.

## Recommendation

Approve the workflow for separate research and implementation sessions and use
the inventory as the licensing baseline for the next gates. The reviewed metadata
supports Apache-2.0 for the listed components of both P0 bundles. Keep component
notice chains, exact binary dependency and asset contents, and other open rights
questions in scope for the separate redistribution review. G3 starts only after
the decision owner records G0 approval.

The G0 candidate is the SHA-256-identified working-tree draft. The managed
sandbox rejected the Git ref write needed for `spike/g0`, and the escalation
request failed. The branch and candidate commit remain pending.
