# Resut Engine

*Dreams made visible.* A CLI-first, local image-generation engine for Apple Silicon,
written in Rust on MLX: persistent daemon (`resutd`), public CLI (`resut`) and an
optional read-only MCP server (`resut-mcp`). Initial models: FLUX.2 Klein 4B (distilled)
and Z-Image-Turbo, BF16 reference first.

## Status

Feasibility gates G0–G3 are done; development milestones G4–G5 are planned in [PLAN.md](PLAN.md).
The [G1 Rust/MLX spike](docs/validation/G1-mlx-feasibility.md) passed standalone
CPU and Metal tests on the M5 Pro reference Mac. There is no production build,
supported model or release yet.

## Documents

- Requirements: [docs/requirements/Resut_Engine_Requirements.md](docs/requirements/Resut_Engine_Requirements.md)
- Verification strategy (proposal): [docs/validation/verification-strategy.md](docs/validation/verification-strategy.md)
- G0 clean-room process and licensing: [docs/validation/G0-clean-room-licensing.md](docs/validation/G0-clean-room-licensing.md)
- How agents work in this repository: [AGENTS.md](AGENTS.md)

## Prerequisites (expected)

Apple Silicon Mac, macOS 27 (initial development target), Xcode command-line tools,
Rust stable via rustup. The G1 spike also requires CMake on PATH.
From the repository root, run its CPU test:

```sh
CARGO_TARGET_DIR="$PWD/build/g1-target" MLX_RS_METAL_PATH="$PWD/build/g1-metallib-cpu" \
  cargo test --locked --manifest-path drafts/g1-mlx/Cargo.toml
```

See the [G1 findings](docs/validation/G1-mlx-feasibility.md) for the opt-in
reference Mac GPU command.

## License

MIT for original code — see [LICENSE](LICENSE). Model weights are not included and keep
their own licenses.
