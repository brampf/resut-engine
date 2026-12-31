import Foundation
import ResutContracts
import Testing

@testable import ResutEngine

@Test func fluxThreeProfile() throws {
  let b = BundleSpec.fluxThree
  let profile = try ModelProfile.fluxThree(counter: { _ in { _ in 0 } }) { _ in throw Failure("unused") }
  #expect(b.localOnly && b.capability.max_prompt_tokens == 8192)
  #expect(b.capability.guidance == nil && b.capability.state == .absent)
  #expect(try Catalog(b).assets.count == 26)
  let slot = try Slot(profile)
  let peak = 17_192_561_420 + (31 << 30) + (384 << 20)
  let worst = profile.worstPromptBytes
  #expect(worst == 4 << 30)
  let plan = try slot.plan(2048, 2048, peak, .converted, worst)
  #expect(plan.peak_bytes == peak && plan.activation_bytes == 31 << 30)
  #expect(try slot.plan(2048, 2048, peak - 1, .converted, 8160 << 19).peak_bytes == peak - (16 << 20))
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
  #expect(try profile.validate(r).optimizations == ["accelerated_fp32_products": true])
  r.width = 1920
  r.height = 1088
  #expect(try profile.validate(r).optimizations == ["accelerated_fp32_products": true])
  r.height += 16
  #expect(try profile.validate(r).optimizations == ["split_bf16_products": true])
  #if Telemetry
    for fast in [false, true] {
      let settings = try fast ? s : profile.validate(r)
      let trace = try Trace(Sampling([:]) { _, d, _ in d }, uptime())
      trace.precision(settings)
      let rows = try trace.finish(slot.plan(512, 512, peak, .converted, 0), false, 1)
        .filter { $0.source == "resut_profile" }
      let product = fast ? "accelerated_fp32_products" : "split_bf16_products"
      #expect(rows.map { ($0.stage ?? "") + "/" + $0.metric } == [
        "text_encoder/arithmetic_dtype_f32", "text_encoder/stored_weights_bf16",
        "denoiser/" + product, "denoiser/stored_weights_bf16", "scheduler/arithmetic_dtype_f32",
        "vae/arithmetic_dtype_f32", "vae/stored_weights_f32", "pixels/arithmetic_dtype_f32",
      ])
    }
  #endif
  r.parameters.guidance = 0
  #expect(throws: StructuredError.self) { try EffectiveSettings.reference(r, b) }
  r.parameters.guidance = nil
  r.parameters.steps = 15
  #expect(throws: StructuredError.self) { try EffectiveSettings.reference(r, b) }
  r.parameters.steps = 16
  r.revision = String(repeating: "0", count: 40)
  #expect(throws: StructuredError.self) { try EffectiveSettings.reference(r, b) }
}
