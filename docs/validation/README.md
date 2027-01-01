# Test and measurement records

Start with [Accuracy](../accuracy.md) and [Performance](../performance.md). They explain the
results in plain words. This folder holds the detailed records behind them.

**Engine 0.7.0, in Swift**

- [Swift milestones and the comparison with Rust](SW-swift-engine.md)
- [FLUX 3 in Swift](SW6-flux3.md)
- [Checks at the switch](SW7-switch.md)
- [Release notes](0.7.0-release-notes.md)

**Apply to both**

- [Verification strategy](verification-strategy.md) and the frozen limits in `tolerances*.toml`
- References from independent programs: [FLUX.2 klein and Z-Image](G3-reference.md), [FLUX 3](N1-flux3-reference.md), [Qwen-Image-2.1](Q1-qwen-image-reference.md), [Turbo](T2-qwen-turbo-reference.md)

**Engine 0.1 to 0.5.1, in Rust**

All other files. Their speeds, memory figures and commands do not apply to 0.7.0. They stay because
they explain how the limits were chosen, including results that went against us.

Version IDs in records from before 9 December 2026 were updated on 1 January 2027, after an earlier
clean-up of the Git history had changed them. Captured files outside Git can still name the old IDs.
