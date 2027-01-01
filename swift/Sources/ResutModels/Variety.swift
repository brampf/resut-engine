import Foundation
import ResutMetal
import struct ResutContracts.BundleSpec

// The checked-in V1 fixture binds both recordings directly, without a separate manifest.
struct Variety: Decodable {
  struct Environment: Decodable { let model_id, revision, assets_sha256: String }
  struct Teacher: Decodable { let inputs: [String: String] }
  struct Capture: Decodable {
    let inputs: QFixture.Input
    let reserved: Bool, token_count: Int
    let witness_tensor_file, witness_tensor_file_sha256: String
  }
  let model: String, revision_format: Int, environment: Environment
  let cases: [String: Capture], teacher_forced: [String: Teacher], distance_stages: [String]

  static let pictures = [
    "sign": (768, 512, 11), "portrait": (512, 768, 12), "panorama": (1024, 448, 13),
    "long": (640, 640, 14), "night": (512, 512, 15), "market": (768, 512, 16),
  ]
  static let reserved: Set<String> = ["night", "market"]

  static func assets(_ bundle: BundleSpec) throws -> String {
    let path: String
    if bundle.flux3 || bundle == .image(false) {
      path = "docs/specs/\(bundle.pipeline)-assets.json"
    } else {
      path = "swift/Sources/ResutEngine/Assets/\(bundle.assets)-assets.json"
    }
    return try digest(Data(contentsOf: URL(fileURLWithPath: path)))
  }

  func check(_ bundle: BundleSpec, _ name: String, _ f: Fixtures.Case) throws -> Capture {
    guard model == bundle.pipeline, revision_format == 1, environment.model_id == bundle.model,
      environment.revision == bundle.pin, try environment.assets_sha256 == Self.assets(bundle),
      let c = cases[name], let (width, height, seed) = Self.pictures[name],
      c.reserved == Self.reserved.contains(name), c.inputs.seed == seed,
      f.inputs.width == width, f.inputs.height == height, f.steps == bundle.steps,
      (1...512).contains(c.token_count), !f.inputs.prompt.isEmpty,
      f.reference_tensor_file == "\(model)/bf16/\(name)/tensors.safetensors",
      c.witness_tensor_file == "\(model)/fp32/\(name)/tensors.safetensors"
    else { throw Failure("invalid variety fixture for \(bundle.pipeline)/\(name)") }

    var expected = Set(teacher_forced.keys).union(["initial_noise", "final_image"])
    for check in teacher_forced.values { expected.formUnion(check.inputs.values) }
    if bundle == .klein || bundle.flux3 { expected.formUnion(["image_positions", "text_positions"]) }
    guard Set(f.stages.keys) == expected, Set(distance_stages) == Coverage.distances(bundle),
      distance_stages.count == teacher_forced.count + 1,
      Set(distance_stages) == Set(teacher_forced.keys).union(["final_image"]),
      f.stages.values.allSatisfy({ $0.file == nil && $0.shape.indices.contains($0.channel_axis ?? -1) })
    else { throw Failure("incomplete variety stages for \(model)/\(name)") }
    return c
  }
}
