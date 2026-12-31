import Foundation
import ResutMetal

// Orthogonal decomposition of the error along the exact product and across it.
struct FluxError {
  var square = 0.0, dot = 0.0, norm = 0.0
  mutating func add(_ actual: Double, _ exact: Double) {
    let d = actual - exact
    square += d * d
    dot += d * exact
    norm += exact * exact
  }
  mutating func add(_ actual: Tensor, _ exact: Tensor, count: Int? = nil) {
    let a = actual.pointer.assumingMemoryBound(to: Float.self)
    let b = exact.pointer.assumingMemoryBound(to: Float.self)
    for i in 0..<(count ?? exact.count) { add(Double(a[i]), Double(b[i])) }
  }
  var slope: Double { dot / norm }
  var relative: Double { sqrt(square / norm) }
  var residual: Double { sqrt(max(0, square / norm - slope * slope)) }
  func improves(_ g: Double) -> Bool {
    let after = hypot(g * residual, g * (1 + slope) - 1)
    return relative.isFinite && after < relative && abs(g * (1 + slope) - 1) < abs(slope) / 2
  }
  func validatedGain(_ positive: FluxError, _ score: FluxError, _ value: FluxError) -> Float? {
    let gain = Float(1 / (1 + slope))
    let g = Double(gain), square = Double(gain * gain)
    guard abs(slope) < 0.002, gain != 1, g.isFinite, square.isFinite, improves(g),
      positive.improves(g), score.improves(square), value.improves(square)
    else { return nil }
    return gain
  }
}

enum FluxCalibration: Equatable {
  case corrected(Float), fallback
  var gain: Float {
    if case .corrected(let gain) = self { return gain }
    return 1
  }
}

extension FluxArena {
  // Fixed synthetic inputs only. A BF16 weight already fits the multiplier.
  func probe(
    _ k: Int, _ kind: String, _ blocked: Bool = true, seed: UInt64 = 1_234_567, gain: Float = 1
  ) throws -> FluxError {
    let dual = kind == "score" || kind == "value"
    let m = dual ? 128 : 64
    let x = try gpu.tensor([m, k], .float32)
    let y = try gpu.tensor([m, k], dual ? .float32 : .bFloat16)
    let exact = try gpu.tensor([m, m], .float32)
    let fast = try gpu.tensor([m, m], .float32)
    var state = seed
    func next() -> Float {
      state = state &* 6_364_136_223_846_793_005 &+ 1
      let v = Float(state >> 40) / 8_388_608 - 1
      return kind == "positive" ? abs(v) : v
    }
    for i in 0..<x.count {
      var v = next()
      if kind == "rounded" { v = Float(bitPattern: UInt32(bf(v)) << 16) }
      if kind == "dominant" && i % k == 0 { v = k == 128 ? 8 : k == 3072 ? 32 : 64 }
      x.pointer.assumingMemoryBound(to: Float.self)[i] = v
      if dual {
        y.pointer.assumingMemoryBound(to: Float.self)[i] = next()
      } else {
        y.pointer.assumingMemoryBound(to: UInt16.self)[i] = bf(next())
      }
    }
    let op = kind == "score" ? "score" : "value32"
    let p = SIMD3(UInt32(m), UInt32(m), UInt32(k))
    _ = try gpu.submit { cb in
      try dispatch(
        cb, dual ? op + "Exact" : "strict", [x, y, exact], dual ? [128, 128, 0] : p, 1, 1)
      try dispatch(
        cb, dual ? op + "R" : blocked ? "corrected" : "relaxed", [x, y, fast],
        dual ? [128, 128, 0] : p, 1, 1, extra: gain.bitPattern)
    }
    var error = FluxError()
    error.add(fast, exact)
    return error
  }

  func calibrated(_ mode: FluxMode) throws -> FluxMode {
    guard mode == .corrected else { return mode }
    return try calibrate() == .fallback ? .strict : mode
  }

  func calibrate() throws -> FluxCalibration {
    gain = 1
    let sample = try probe(512, "signed")
    if let g = try sample.validatedGain(
      probe(1024, "positive"), probe(128, "score"), probe(128, "value"))
    {
      // Independent, full-mantissa data through both tiles of the deployed kernel.
      let n = 160
      var seed: UInt64 = 7919
      let inputs = try (0..<3).map { _ in
        let t = try gpu.tensor([24, n, 128], .float32)
        let p = t.pointer.assumingMemoryBound(to: Float.self)
        for i in 0..<t.count {
          seed = seed &* 6364136223846793005 &+ 1
          p[i] = Float(seed >> 40) / 8388608 - 1
        }
        return t
      }
      let y = try (0..<3).map { _ in try gpu.tensor([n, 3072], .float32) }
      _ = try gpu.submit { cb in
        for i in 0...2 {
          gain = i == 2 ? g : 1
          try attention(cb, inputs + [y[i]], n, corrected: i != 0)
        }
      }
      var raw = FluxError(), fixed = FluxError()
      raw.add(y[1], y[0])
      fixed.add(y[2], y[0])
      if fixed.relative < raw.relative { return .corrected(g) }
    }
    gain = 1
    return .fallback
  }
}
