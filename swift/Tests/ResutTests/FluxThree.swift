import Foundation
import MetalPerformanceShadersGraph
import ResutMetal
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

@Test func fluxProducts() throws {
  #expect(FluxMode(pixels: 2_088_960) == .corrected)
  #expect(FluxMode(pixels: 2_088_961) == .split)
  #expect(try FluxMode.developer(2560 * 1440, nil) == .split)
  #expect(try FluxMode.developer(2560 * 1440, "strict") == .strict)
  #expect(try FluxMode.developer(2560 * 1440, "split").effective(nil) == "split")
  #expect(try FluxMode.developer(1024 * 1024, "strict") == .strict)
  for invalid in ["corrected", "reference", "pair", "relaxed"] {
    #expect(throws: (any Error).self) { try FluxMode.developer(2560 * 1440, invalid) }
  }
  #expect(FluxMode.corrected.effective(.fallback) == "strict_fallback")
  #expect(FluxMode.corrected.effective(.corrected(1.00032)) == "corrected")
  #expect(FluxMode.split.effective(.fallback) == "split")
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
  try check(FP32TextGraph(shapes("model.language_model.layers.0.")).qwen(80, 2560), [[80, 2560]])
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

@Test func fluxSyntheticCorrection() throws {
  func sample(_ scale: Double) -> FluxError {
    var e = FluxError()
    for x in [-2.0, 1.0, 0.5] { e.add(x * scale, x) }
    return e
  }
  let f = 0.9996
  let one = sample(f)
  let two = sample(f * f)
  #expect(abs(one.slope - (f - 1)) < 1e-12 && one.residual < 1e-10)
  #expect(one.validatedGain(one, two, two) == Float(1 / f))
  #expect(one.validatedGain(one, two, sample(1)) == nil)
  #expect(one.validatedGain(sample(1.001), two, two) == nil)
  let tiny = sample(1 - 4e-8), squared = sample((1 - 4e-8) * (1 - 4e-8))
  #expect(tiny.validatedGain(tiny, squared, squared) == nil)
  #expect(FluxError().validatedGain(one, two, two) == nil)
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["RESUT_GPU_TESTS"] == "1"))
func fluxShortAttention() throws {
  let gpu = try Runtime()
  let arena = FluxArena(gpu)
  for n in [80, 160] {
    let stride = max(n, 128)
    let count = 24 * stride * 128
    let zero = try gpu.tensor([count], .float32, bytes([Float](repeating: 0, count: count)))
    var values = [Float](repeating: 0, count: count)
    for i in values.indices {
      let row = (i / 128) % stride
      if row < n { values[i] = Float(row + 1) }
    }
    let v = try gpu.tensor([count], .float32, bytes(values))
    let out = try gpu.tensor([n, 3072], .float32)
    for corrected in [true, false] {
      _ = try gpu.submit { try arena.attention($0, [zero, zero, v, out], n, corrected: corrected) }
      let result = try floats(out.data(), "F32")
      #expect(result.allSatisfy { $0 == Float(n + 1) / 2 })
    }
  }
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["RESUT_GPU_TESTS"] == "1"))
func fluxSplitProduct() throws {
  let gpu = try Runtime()
  let arena = FluxArena(gpu)
  // Half a BF16 ULP above one. Dropping the low half gives 256 instead of 257.
  let x = try gpu.tensor(
    [65, 256], .float32, bytes([Float](repeating: 1 + 1 / 256, count: 65 * 256)))
  let w = try gpu.tensor([64, 256], .bFloat16, bytes([UInt16](repeating: bf(1), count: 64 * 256)))
  let pair = try gpu.tensor([130, 256], .bFloat16)
  let y = try gpu.tensor([65, 64], .float32)
  _ = try gpu.submit { cb in
    try gpu.dispatch(cb, "fluxPack", [x, pair], [UInt32(x.count), 1], count: x.count)
    try arena.dispatch(cb, "split", [pair, w, y], [65, 64, 256], 1, 2)
  }
  #expect(try floats(y.data(), "F32").allSatisfy { $0 == 257 })
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["RESUT_GPU_TESTS"] == "1"))
func fluxRescaledAttention() throws {
  let gpu = try Runtime()
  let arena = FluxArena(gpu)
  arena.gain = 1.125
  let n = 160, count = n * 3072
  // Exactly representable operands. The final 32 keys raise each row maximum.
  var q = [Float](repeating: 0, count: count), k = q, v = q
  for i in 0..<count {
    let h = i / (128 * n), row = (i / 128) % n
    q[i] = Float(1 + row % 3) / 8
    k[i] = Float(row / 32 + h % 2) / 4
    v[i] = Float(h + 1) / 32 + Float(row / 32) / 4 + Float(i % 4) / 16
  }
  let inputs = try [q,k,v].map { try gpu.tensor([count], .float32, bytes($0)) }
  let dst = try gpu.tensor([n, 3072], .float32)
  _ = try gpu.submit { try arena.attention($0, inputs + [dst], n, corrected: true) }
  let result = try floats(dst.data(), "F32")
  let factor = arena.gain * arena.gain
  var worst: Float = 0
  for h in 0..<24 {
    let start = h * 128 * n
    for row in [0, 1, 2, 159] {
      let scale = q[start + row * 128] * sqrt(Float(128)) * factor
      for c in 0..<4 {
        var sum: Float = 0, out: Float = 0
        for j in 0..<n {
          let weight = expf(k[start + j * 128] * scale)
          sum += weight
          out += weight * v[start + j * 128 + c]
        }
        let expected = out / sum * factor
        worst = max(worst, abs(result[row * 3072 + h * 128 + c] - expected))
      }
    }
  }
  #expect(result.allSatisfy(\.isFinite) && worst < 0.004)
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["RESUT_GPU_TESTS"] == "1"))
func fluxGroupCancellation() throws {
  let gpu = try Runtime()
  var count = 0
  let dst = try gpu.tensor([16], .float32)
  do {
    _ = try gpu.groups(9, checkpoint: {
      if count == 2 { throw CancellationError() }
    }) { cb, i in
      let e = try #require(cb.makeBlitCommandEncoder())
      e.fill(buffer: dst.buffer, range: 0..<dst.length, value: UInt8(i+1))
      e.endEncoding()
      count += 1
    }
    Issue.record("ignored cancellation")
  } catch is CancellationError {}
  #expect(count == 2 && dst.data().allSatisfy { $0 == 2 })
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["RESUT_GPU_TESTS"] == "1"))
func fluxHeldOutCorrection() throws {
  let arena = try FluxArena(Runtime())
  guard case .corrected(let gain) = try arena.calibrate() else {
    #expect(arena.gain == 1)
    return
  }
  let before = try arena.probe(3072, "positive", seed: 8128).relative
  let after = try arena.probe(3072, "positive", seed: 8128, gain: gain).relative
  #expect(after * 3 <= before && before > 0)
}
