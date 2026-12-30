// swift-tools-version: 6.2
import PackageDescription

let package = Package(
  name: "Resut", platforms: [.macOS(.v26)],
  targets: [
    .target(
      name: "ResutContracts", path: "swift/Sources/ResutContracts",
      resources: [.copy("../../../schemas/v1"), .copy("../../../schemas/v2")]),
    .executableTarget(name: "resut", dependencies: ["ResutContracts"], path: "swift/Sources/resut"),
    .testTarget(
      name: "ContractTests", dependencies: ["ResutContracts"], path: "swift/Tests/ContractTests"),
    .target(name: "ResutMetal", path: "swift/Sources/ResutMetal", resources: [.copy("Ops.metal")]),
    .target(
      name: "ResutModels", dependencies: ["ResutMetal", "ResutContracts"],
      path: "swift/Sources/ResutModels",
      resources: [.copy("Normal.bin")]),
    .executableTarget(
      name: "resut-dev", dependencies: ["ResutModels"], path: "swift/Sources/resut-dev"),
    .testTarget(
      name: "ResutTests", dependencies: ["ResutModels", "ResutMetal"],
      path: "swift/Tests/ResutTests"),
  ])
