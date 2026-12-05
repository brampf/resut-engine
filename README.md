# Resut Engine

*Dreams made visible.* A CLI-first, local image-generation engine for Apple Silicon,
written in Rust on MLX: persistent daemon (`resutd`), public CLI (`resut`) and an
optional read-only MCP server (`resut-mcp`). Initial models: FLUX.2 Klein 4B (distilled)
and Z-Image-Turbo, BF16 reference first.

## Status

Pre-development. Feasibility gates G0, G1 and G3 are open — see [PLAN.md](PLAN.md).
There is no buildable code, no supported model and no release yet.

## Documents

- Requirements: [docs/requirements/Resut_Engine_Requirements.md](docs/requirements/Resut_Engine_Requirements.md)
- Verification strategy (proposal): [docs/validation/verification-strategy.md](docs/validation/verification-strategy.md)
- How agents work in this repository: [AGENTS.md](AGENTS.md)

## Prerequisites (expected)

Apple Silicon Mac, macOS 27 (initial development target), Xcode command-line tools,
Rust stable via rustup. Build, run and test commands will be documented here with the
first implementation milestone.

## License

MIT for original code — see [LICENSE](LICENSE). Model weights are not included and keep
their own licenses.
