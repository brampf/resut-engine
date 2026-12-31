import Foundation
import ResutContracts
import Testing

@testable import ResutEngine

@Test func fluxThreeProfile() throws {
  let b = BundleSpec.fluxThree
  let profile = try ModelProfile.fluxThree { _ in { _ in 0 } }
  #expect(b.localOnly && b.capability.max_prompt_tokens == 8192)
  #expect(b.capability.guidance == nil && b.capability.state == .absent)
  #expect(try Catalog(b).assets.count == 26)
  let slot = try Slot(profile)
  let peak = 17_192_561_420 + (31 << 30) + (384 << 20)
  let worst = profile.worstPromptBytes
  #expect(worst == 4 << 30)
  #expect(try slot.plan(2048, 2048, peak, .converted, worst).peak_bytes == peak)
  #expect(throws: StructuredError.self) {
    try slot.plan(2048, 2048, peak - 1, .converted, worst)
  }
  #expect(
    try slot.plan(2048, 2048, peak, .mappedOriginal, 80 << 19).resident_bytes == 17_192_461_452)
  var r = try Wire.decode(
    GenerationRequest.self, Data(contentsOf: URL(fileURLWithPath: "tests/fixtures/g5c/pear.json")))
  r.model = b.model
  r.revision = b.pin
  r.parameters.steps = nil
  r.parameters.scheduler = nil
  r.parameters.guidance = nil
  let s = try EffectiveSettings.reference(r, b)
  #expect(s.steps == 16 && s.precision.allSatisfy { $0.arithmetic == .f32 })
  #expect(s.precision.map(\.weights.rawValue) == ["bf16", "bf16", "f32", "f32", "f32"])
  #expect(throws: StructuredError.self) { try profile.validate(r) }
  r.parameters.guidance = 0
  #expect(throws: StructuredError.self) { try EffectiveSettings.reference(r, b) }
  r.parameters.guidance = nil
  r.parameters.steps = 15
  #expect(throws: StructuredError.self) { try EffectiveSettings.reference(r, b) }
  r.parameters.steps = 16
  r.revision = String(repeating: "0", count: 40)
  #expect(throws: StructuredError.self) { try EffectiveSettings.reference(r, b) }
}
