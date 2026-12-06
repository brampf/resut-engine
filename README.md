# Resut Engine

*Dreams made visible.* A CLI-first, local image-generation engine for Apple Silicon,
written in Rust on MLX: persistent daemon (`resutd`), public CLI (`resut`) and an
optional read-only MCP server (`resut-mcp`). Initial models: FLUX.2 Klein 4B (distilled)
and Z-Image-Turbo, BF16 reference first.

## Status

The [G4 public contracts](schemas/README.md) include Engine-owned JSON Schemas,
Rust types, state machines and labelled conformance fixtures. This workspace
contains the contracts library and schema tools. Runtime milestones are
tracked in [PLAN.md](PLAN.md).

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
cargo clippy --locked --workspace -- -D warnings
cargo test --locked --workspace
```

Cargo outputs go to `build/target`. This is the pure verification tier.
It exercises contract documents and Rust types without a daemon or GPU.
See the [G1 findings](docs/validation/G1-mlx-feasibility.md) for standalone
MLX and GPU spike commands and the [Metal build decision](docs/adr/0005-metal-shader-build.md)
for the repository-local compiler workaround.

## License

MIT for original code — see [LICENSE](LICENSE). Model weights are not included and keep
their own licenses.
