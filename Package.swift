// swift-tools-version: 6.2
import PackageDescription

let package = Package(
  name: "Resut", platforms: [.macOS(.v26)],
  traits: [
    .trait(name: "Telemetry"), .trait(name: "Profiling", enabledTraits: ["Telemetry"]),
    .trait(name: "Diagnostics", enabledTraits: ["Profiling"]),
    .default(enabledTraits: ["Telemetry"]),
  ],
  targets: [
    .target(
      name: "ResutContracts", path: "swift/Sources/ResutContracts",
      resources: [.copy("../../../schemas/v1"), .copy("../../../schemas/v2")]),
    .target(
      name: "ResutEngine", dependencies: ["ResutContracts"], path: "swift/Sources/ResutEngine",
      resources: [
        .copy("../../../crates/model-store/src/flux-assets.json"),
        .copy("../../../crates/model-store/src/flux3-assets.json"),
        .copy("../../../docs/specs/flux3-image-klein-tensor-roles.tsv"),
        .copy("../../../crates/model-store/src/z-image-assets.json"),
        .copy("../../../crates/model-store/src/qwen-image-assets.json"),
        .copy("../../../crates/model-store/src/qwen-image-turbo-assets.json"),
        .copy("../../../docs/specs/qwen-image-2.1-turbo-tensor-roles.tsv"),
        .copy("../../../docs/specs/qwen-image-2.1-tensor-roles.tsv"),
        .copy("../../../docs/specs/z-image-turbo-tensor-roles.tsv"),
        .copy("../../../docs/specs/flux2-klein-4b-tensor-roles.tsv"),
      ]),
    .testTarget(
      name: "StoreTests", dependencies: ["ResutEngine", "ResutContracts"],
      path: "swift/Tests/StoreTests"),
    .executableTarget(
      name: "resutd", dependencies: ["ResutEngine", "ResutModels"], path: "swift/Sources/resutd"),
    .executableTarget(
      name: "resut", dependencies: ["ResutContracts", "ResutEngine"], path: "swift/Sources/resut"),
    .testTarget(
      name: "ContractTests", dependencies: ["ResutContracts"], path: "swift/Tests/ContractTests"),
    .target(name: "ResutMetal", path: "swift/Sources/ResutMetal", resources: [.copy("Ops.metal"), .copy("Flux.metal")]),
    .target(
      name: "ResutModels", dependencies: ["ResutMetal", "ResutContracts", "ResutEngine"],
      path: "swift/Sources/ResutModels",
      resources: [.copy("Normal.bin")]),
    .executableTarget(
      name: "resut-dev", dependencies: ["ResutModels"], path: "swift/Sources/resut-dev"),
    .testTarget(
      name: "FluxSpike", dependencies: ["ResutModels", "ResutMetal"],
      path: "drafts/swift/flux3", exclude: ["run.sh"]),
    .testTarget(
      name: "ResutTests", dependencies: ["ResutModels", "ResutMetal", "ResutEngine"],
      path: "swift/Tests/ResutTests"),
  ])
