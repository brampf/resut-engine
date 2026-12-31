import Foundation
import Testing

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
