import Foundation
import MetalPerformanceShadersGraph
import Testing

import struct ResutContracts.BundleSpec
import struct ResutEngine.Catalog

@testable import ResutModels

@Test func fluxThreeInputs() throws {
  for (n, p) in [(79, 80), (80, 80), (81, 160), (8161, 8192), (8192, 8192)] {
    let t = try FluxInput(Array(repeating: 7, count: n))
    #expect(t.ids.count == p && t.mask.reduce(0, +) == n)
    #expect(t.ids.dropFirst(n).allSatisfy { $0 == 151643 })
    #expect(t.positions.dropFirst(n).allSatisfy { $0 == 1 })
  }
  #expect(throws: (any Error).self) { try FluxInput(Array(repeating: 7, count: 8193)) }
  let f = try FluxFixtures.load()
  let s = FluxSchedule()
  #expect(f.cases.count == 4 && s.sigmas == f.sigmas && s.times == f.timesteps)
  #expect(s.model.map(rounded) == f.model_times_bf16 && s.model != f.model_times_bf16)
  for c in f.cases.values {
    let g = try Geometry(c.inputs.width, c.inputs.height)
    let t = try FluxInput(Array(c.token_ids.prefix(while: { $0 != 151643 })))
    #expect(t.ids == c.token_ids && t.positions == c.position_ids && t.mask == c.attention_mask)
    #expect(digest(bytes(g.qNoise(c.inputs.seed, flux3: true))) == c.initial_noise_sha256)
    #expect(digest(bytes(t.text)) == c.text_positions_sha256)
    #expect(digest(bytes(g.fluxImage)) == c.image_positions_sha256)
  }
  let g = try Geometry(256, 256)
  let rgb = try RGB(flux3: g, Array(repeating: Float(-0.4), count: 256 * 256 * 3))
  #expect(rgb.data.first == 76)
}

@Test func fluxProductsAndCoverage() throws {
  for v in ["w", "wideout", "split", "fp32", "strict", "relaxed", "wideout+mpp+split"] {
    #expect(try FluxMode(v, 2_088_961).name == "strict+fp32+strict")
  }
  #expect(try FluxMode("wideout+mpp+split", 2_088_960).name == "wideout+mpp+split")
  #expect(throws: (any Error).self) { try FluxMode("split+w+relaxed", 1) }
  #expect(try fluxStages("trajectory").count == 13)
  #expect(try fluxStages("denoiser").count == 10)
  #expect(throws: (any Error).self) { try fluxStages("other") }
}

@Test func fluxGraphContracts() throws {
  let catalog = try Catalog(.fluxThree)
  func shapes(_ prefix: String) -> [String: [Int]] {
    var values = [String: [Int]]()
    for file in catalog.roles.values {
      for (key, spec) in file where key.hasPrefix(prefix) && catalog.active.contains(key) {
        values[String(key.dropFirst(prefix.count))] = spec.shape
      }
    }
    return values
  }
  func check(_ outputs: [Node], _ expected: [[Int]]) {
    #expect(outputs.map { $0.shape?.map(\.intValue) ?? [] } == expected)
    #expect(outputs.allSatisfy { $0.dataType == .float32 })
  }
  try check(QWitness(shapes("model.language_model.layers.0.")).qwen(80, 2560), [[80, 2560]])
  try check(
    Graph(shapes("")).fluxStart(256),
    Array(repeating: [1, 9216], count: 4) + [[1, 6144], [256, 3072]])
  try check(Graph(shapes("")).fluxHead(256), [[256, 128]])
  let decoder = Graph(shapes("decoder.mid_block.attentions.0."))
  decoder.decoder32 = true
  try check(decoder.spatial([1, 32, 32, 512]), Array(repeating: [1, 1, 1024, 512], count: 3))
  for prefix in ["txt_mode_blocks.0.", "mode_blocks.image.0.", "single_transformer_blocks.0."] {
    let weights = shapes(prefix)
    #expect(weights.count == 8)
    #expect(weights["ff.linear_in.weight"] == [18432, 3072])
    #expect(weights["ff.linear_out.weight"] == [3072, 9216])
  }
}
