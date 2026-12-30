import Foundation
import MetalPerformanceShadersGraph
import ResutMetal
import Testing

@testable import ResutModels

@Test func r1LayerIndex() throws {
  let index = try LayerIndex.load()
  #expect(index.artifact == "flux2-klein-4b/text_encoder.safetensors")
  for i in [0, 8, 17, 26] {
    let output = try #require(index.blocks["qwen-layer-\(i)"]?.expected)
    #expect(output.tensor == "qwen-layer-\(i).out")
    #expect(output.shape == [1, 512, 2560])
  }
}

@Test func sweepSelection() throws {
  let cases = try Variant.parse(
    "text:rope32+linear32,denoiser:linear32,baseline,rope32+attention32,text:mpp/denoiser:mpp+linear32"
  )
  try #require(cases.count == 4)
  #expect(cases[0].text == [.rope32, .linear32])
  #expect(cases[0].denoiser == [.linear32])
  #expect(cases[1].text.isEmpty && cases[1].denoiser.isEmpty)
  #expect(cases[2].text == [.rope32, .attention32])
  #expect(cases[2].denoiser == [.attention32])
  #expect(cases[3].denoiser == [.mpp, .linear32])
  for bad in ["", "baseline,", "unknown", "denoiser:rope32", "all32+mpp", "text:", "text:a+b"] {
    #expect(throws: Failure.self) { try Variant.parse(bad) }
  }
  var result = SweepResult()
  let zero = Dictionary(uniqueKeysWithValues: metricNames.map { ($0, 0.0) })
  let units = zero.mapValues { _ in 1.0 }
  try result.record("teacher", "scheduler_00", zero, zero)
  try result.record("teacher", "text_encoder", units, units.mapValues { $0 / 2 })
  try result.record("trajectory", "text_encoder", units, units)
  let fields = result.fields(cases[0], "pear", [:])
  #expect(fields["teacher_misses"] as? Int == 5)
  #expect(fields["misses"] as? Int == 0)
  #expect(fields["pass"] as? Bool == true)
  #expect(fields["worst_ratio"] as? Double == 1)
  #expect(JSONSerialization.isValidJSONObject(fields))
  try result.record("teacher", "scheduler_00", units, zero)
  let missed = result.fields(cases[0], "pear", [:])
  #expect(missed["teacher_misses"] as? Int == 10)
  #expect(JSONSerialization.isValidJSONObject(missed))
}

@Test func fp64Witnesses() {
  var rng = PrecisionRandom()
  let bits = (0..<8192).map { _ in rng.next() }
  #expect(Set(bits.map { $0 & 127 }).count == 128)
  #expect(bits.contains { wide($0) * 256 != (wide($0) * 256).rounded() })
  let tie = 1.0 + 1.0 / 256
  #expect(Sample(index: 0, reference: tie).rounded == bf(1))
  #expect(Sample(index: 0, reference: tie.nextUp).rounded == bf(1 + 1.0 / 128))
  #expect(Sample(index: 0, reference: -tie.nextUp).rounded == bf(-1 - 1.0 / 128))
  let a = [Float(1), -2, 3].map(bf)
  let b = [Float(7), 2, -4].map(bf)
  let product = productSamples(a, b, m: 1, n: 1, k: 3)
  #expect(product.allSatisfy { $0.reference == -9 })
  let zero = [UInt16](repeating: 0, count: 512)
  let v = (0..<512).map { bf(Float($0 / 128)) }
  let attention = attentionSamples(zero, zero, v, n: 2, heads: 2, causal: true)
  #expect(attention.prefix(128).allSatisfy { $0.reference == 0 })
  #expect(attention.suffix(128).allSatisfy { $0.reference == 2.5 })
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["RESUT_GPU_TESTS"] == "1"))
func cooperativeProduct() throws {
  let gpu = try Runtime()
  let m = 67
  let n = 71
  let k = 128
  let a = (0..<m * k).map { bf(Float($0 % 13 - 6)) }
  let b = (0..<n * k).map { bf(Float($0 % 17 - 8)) }
  let x = try gpu.tensor([m, k], .bFloat16, bytes(a))
  let w = try Tensor(gpu.buffer(8 + b.count * 2), [n, k], offset: 8)
  bytes(b).copyBytes(to: w.pointer.assumingMemoryBound(to: UInt8.self), count: w.length)
  let y = try gpu.tensor([m, n])
  _ = try gpu.submit { try gpu.linear($0, x, w, y) }
  var expected = [UInt16]()
  for r in 0..<m {
    for c in 0..<n {
      var total: Float = 0
      for j in 0..<k { total += wide(a[r * k + j]) * wide(b[c * k + j]) }
      expected.append(bf(total))
    }
  }
  #expect(y.data() == bytes(expected))
}

@Test func heldOutRatios() throws {
  let fixtures = try Fixtures.load()
  let pitcher = try #require(fixtures.cases["pitcher"])
  let bars = try Bars()
  let keys = pitcher.stages.filter { $0.value.channel_axis != nil }
  #expect(keys.count == 9)
  for (key, meta) in keys {
    #expect(meta.witness_dtype == "float32")
    #expect(bars.values["flux2-klein-4b.pitcher." + key]?.count == 5)
    #expect(meta.sha256 != nil)
  }
  let unit = Dictionary(uniqueKeysWithValues: metricNames.map { ($0, 1.0) })
  var result = SweepResult()
  try result.record("trajectory", "one", unit.mapValues { $0 / 4 }, unit)
  try result.record("trajectory", "two", unit, unit)
  try result.record("teacher", "three", unit.mapValues { $0 * 100 }, unit)
  #expect(abs(result.cosineGeomean - 0.5) < 1e-14)
  try result.record("trajectory", "zero", unit.mapValues { _ in 0 }, unit)
  #expect(result.cosineGeomean == 0)
  let v = try #require(Variant.parse("small32+residual32+mod32+qk32+solver32").first)
  #expect(v.text == [.residual32, .qk32])
  #expect(v.denoiser == [.small32, .residual32, .mod32, .qk32, .solver32])
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["RESUT_GPU_TESTS"] == "1"))
func solverState() throws {
  let r = try Runtime()
  let x = try r.tensor([1, 128], .bFloat16, bytes(Array(repeating: bf(1), count: 128)))
  let v = try r.tensor(x.shape, .bFloat16, bytes(Array(repeating: bf(0.125), count: 128)))
  let a = try r.tensor(x.shape, .float32)
  let b = try r.tensor(x.shape, .float32)
  let mean = try r.tensor([128], .bFloat16, bytes(Array(repeating: bf(-1), count: 128)))
  let variance = try r.tensor([128], .bFloat16, bytes(Array(repeating: bf(1), count: 128)))
  let latent = try r.tensor([1, 2, 2, 32])
  let step: Float = -1 / 128
  _ = try r.submit { cb in
    try r.dispatch(cb, "widenSample", [x, a], [0], count: 128)
    try r.dispatch(cb, "euler32", [a, v, b], [step.bitPattern], count: 128)
    try r.dispatch(cb, "euler32", [b, v, a], [step.bitPattern], count: 128)
    try r.dispatch(cb, "unpack32", [a, mean, variance, latent], [1], count: 128)
  }
  let final: Float = 1 + 2 * step * 0.125
  #expect(a.data() == bytes(Array(repeating: final, count: 128)))
  #expect(rounded(final) == 1)
  #expect(latent.data() == bytes(Array(repeating: bf(final * sqrt(Float(1.0001)) - 1), count: 128)))
}
