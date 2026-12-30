import Foundation
import MetalPerformanceShadersGraph
import Testing

import struct ResutContracts.BundleSpec
import struct ResutEngine.Catalog

@testable import ResutModels

@Test func qwenExactFixtures() throws {
  for turbo in [true, false] {
    let b = BundleSpec.image(turbo)
    let cases = try JSONDecoder().decode(
      QFixtures.self,
      from: Data(contentsOf: fixtureRoot.appendingPathComponent(b.pipeline + "-inputs.json")))
    #expect(cases.cases.count == 5)
    for f in cases.cases.values {
      let g = try Geometry(f.inputs.width, f.inputs.height)
      try f.check(
        g, Schedule(g, b.steps, qwen: true), Tokens(ids: f.token_ids, mask: f.attention_mask))
    }
    #expect(b.capability.max_prompt_tokens == 8205)
    #expect(b.capability.guidance == nil)
    #expect(b.capability.width.multiple_of == 32)
    #expect(b.capability.license == b.license)
    #expect(b.fp32Weights.contains("vae") != turbo)
    #expect(b.fp32Arithmetic.contains("vae"))
  }
}
@Test func retainedLimit() throws {
  let prefix = [Int64](repeating: 1, count: 14)
  func count(_ ids: [Int64]) throws -> Int { try Tokens(ids: prefix + ids, mask: []).retained() }
  #expect(try count(Array(repeating: 1, count: 8191)) == 8191)
  #expect(throws: (any Error).self) { try count(Array(repeating: 1, count: 8192)) }
  for token: Int64 in [151655, 151656] { #expect(throws: (any Error).self) { try count([token]) } }
}
@Test func qwenGraphs() throws {
  for fast in [true, false] {
    let catalog = try Catalog(.image(fast))
    #expect(catalog.active.count == 822)
    for wide in [false, true] {
      func graph(_ prefix: String = "", decoder: Bool = false) -> Graph {
        var shapes = [String: [Int]]()
        for file in catalog.roles.values {
          for (name, spec) in file where name.hasPrefix(prefix) {
            shapes[String(name.dropFirst(prefix.count))] = spec.shape
          }
        }
        let g = wide && !decoder ? QWitness(shapes) : Graph(shapes)
        g.decoder32 = decoder
        return g
      }
      func check(_ nodes: [Node], _ dims: [[Int]]) {
        #expect(nodes.map { $0.shape?.map(\.intValue) ?? [] } == dims)
      }
      try check(graph("model.language_model.layers.0.").qwen(37, 4096), [[37, 4096]])
      try check(graph().qStart(23, true), [[23, 4096], [4, 4096]])
      try check(graph().qStart(256, false), [[256, 4096], [4, 4096], [1, 4096]])
      try check(
        graph("transformer_blocks.0.").qBlock(23, 0),
        [[23, 4096], [1, 32, 23, 128], [1, 32, 23, 128]])
      try check(graph("transformer_blocks.0.").qBlock(256, 23), [[256, 4096]])
      try check(graph("transformer_blocks.0.").qBlock(544, 23, attention32: true), [[544, 4096]])
      try check(graph("model.language_model.layers.0.").qwen(513, 4096), [[513, 4096]])
      let head = try graph().qHead(256)
      check(head, [[256, 64]])
      #expect(head.first?.dataType == (wide ? .float32 : .bFloat16))
      for i in 0..<5 {
        let c = [1152, 1152, 576, 288, 144][i]
        let prefix = "decoder.up_blocks.\(i)."
        try check(
          graph(prefix + "resnets.0.", decoder: true).qResidual([1, 16, 20, i < 2 ? c : c * 2], c),
          [[1, 16, 20, c]])
        if i < 4 {
          try check(graph(prefix, decoder: true).qUp([1, 16, 20, c], i), [[1, 32, 40, c]])
        }
      }
    }
  }
}

@Test func terminalEvaluationCounts() throws {
  let geo = try Geometry(256, 256)
  let z = try Schedule(geo, 9, z: true)
  #expect(z.times.count == 9 && z.evaluations == 8)
  #expect(z.sigmas.suffix(2) == [0, 0])
  for n in [8, 40] { #expect(try Schedule(geo, n, qwen: true).evaluations == n) }
}

@Test func qwenFixedProfile() throws {
  for turbo in [true, false] {
    let b = BundleSpec.image(turbo)
    var request = try Request.read(URL(fileURLWithPath: "tests/fixtures/g5c/pear.json"))
    request.model = b.model
    request.revision = b.pin
    request.parameters.steps = nil
    request.parameters.guidance = nil
    request.parameters.scheduler = nil
    #expect(try request.validate().2 == b.steps)
    request.parameters.steps = b.steps + 1
    #expect(throws: (any Error).self) { try request.validate() }
    request.parameters.steps = b.steps
    request.parameters.guidance = 0
    #expect(throws: (any Error).self) { try request.validate() }
    request.parameters.guidance = nil
    request.width = 272
    #expect(throws: (any Error).self) { try request.validate() }
  }
}
