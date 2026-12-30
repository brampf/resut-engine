// swift-tools-version: 6.2
import PackageDescription

let package = Package(
  name: "spike", platforms: [.macOS(.v26)],
  targets: [
    .executableTarget(name: "spike", resources: [.copy("Kernels.metal")]),
    .testTarget(name: "spikeTests", dependencies: ["spike"]),
  ])
