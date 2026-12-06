# Resut Engine

*Dreams made visible.* A CLI-first, local image-generation engine for Apple Silicon,
written in Rust on MLX: persistent daemon (`resutd`), public CLI (`resut`) and an
optional read-only MCP server (`resut-mcp`). Initial models: FLUX.2 Klein 4B (distilled)
and Z-Image-Turbo, BF16 reference first.

## Status

The [G4 public contracts](schemas/README.md) include Engine-owned JSON Schemas,
Rust types, state machines and labelled conformance fixtures. The `resut`
CLI manages the pinned FLUX.2 Klein 4B bundle offline. Runtime milestones
are tracked in [PLAN.md](PLAN.md).

## Offline model store

Build the CLI with `cargo build --locked --release -p resut`. Use the
pinned snapshot already in your local Hugging Face cache.

```sh
resut_cli="$PWD/build/target/release/resut"
model=black-forest-labs/FLUX.2-klein-4B
revision=e7b7dc27f91deacad38e78976d1f2b499d76a294
snapshot="$HOME/.cache/huggingface/hub/models--black-forest-labs--FLUX.2-klein-4B/snapshots/$revision"

"$resut_cli" model list
"$resut_cli" model inspect "$model" --revision "$revision"
"$resut_cli" model import "$model" --revision "$revision" --directory "$snapshot"
"$resut_cli" model convert "$model" --revision "$revision" --json
```

Inspect shows expected assets, checksums and license before import. Import
requires the complete 18-file local bundle and copies 15,980,131,745 bytes
of originals. Allow approximately 28 GiB for the originals and the BF16
conversion together. Add `--store-root "$PWD/build/local-model-store"`
to every invocation to use an isolated store. The default data root is
`~/Library/Application Support/de.brampf.resut.engine`.

The model becomes `available` after conversion. List and inspect verify
committed files by SHA-256, so checks on an installed model can take several
seconds. `resut model remove MODEL --revision SHA` removes the originals
and conversion for the specified revision from the Engine store. Add
`--json` to any model operation for the public machine contract.
[Store and conversion format](docs/adr/0009-offline-flux-model-store.md).

## Documents

- Requirements: [docs/requirements/Resut_Engine_Requirements.md](docs/requirements/Resut_Engine_Requirements.md)
- Verification strategy (proposal): [docs/validation/verification-strategy.md](docs/validation/verification-strategy.md)
- G0 clean-room process and licensing: [docs/validation/G0-clean-room-licensing.md](docs/validation/G0-clean-room-licensing.md)
- How agents work in this repository: [AGENTS.md](AGENTS.md)

## Development checks

With Rust stable, rustfmt and Clippy installed through rustup, run from the
repository root:

```sh
cargo test --locked -p resut-contracts
cargo fmt --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace
```

Cargo outputs go to `build/target`. This is the pure verification tier.
It exercises contract documents, model-store integrity and the CLI without
a daemon or GPU. The pinned real-bundle acceptance is a separate offline
model check. [G5a verification](docs/validation/G5a-model-store.md).
See the [G1 findings](docs/validation/G1-mlx-feasibility.md) for standalone
MLX and GPU spike commands and the [Metal build decision](docs/adr/0005-metal-shader-build.md)
for the repository-local compiler workaround.

## License

MIT for original code — see [LICENSE](LICENSE). Model weights are not included and keep
their own licenses.
