import Foundation
import MetalPerformanceShadersGraph
import ResutMetal

// Sample all seven BF16 fraction bits with independent signs and exponents.
// A fixed-point grid can hide split reductions by making partial sums exact.
struct PrecisionRandom {
  var state: UInt64 = 0x41_2ba7_d311
  mutating func next() -> UInt16 {
    state ^= state << 13
    state ^= state >> 7
    state ^= state << 17
    let bits = UInt16(truncatingIfNeeded: state)
    return (bits & 0x807f) | (UInt16(120 + ((state >> 16) & 7)) << 7)
  }
}

struct Sample {
  let index: Int, reference: Double
  // Round directly to nearest-even BF16, avoiding FP64 → FP32 → BF16 ties.
  var rounded: UInt16 {
    if reference == 0 { return 0 }
    let approx = bf(Float(reference))
    let sign = approx & 0x8000
    let center = Int(approx & 0x7fff)
    var best = approx
    var error = abs(reference - Double(wide(best)))
    for i in max(0, center - 1)...(center + 1) {
      let bits = sign | UInt16(i)
      let delta = abs(reference - Double(wide(bits)))
      if delta < error || (delta == error && bits & 1 == 0) {
        best = bits
        error = delta
      }
    }
    return best
  }
}

func productSamples(_ x: UnsafePointer<UInt16>, _ w: UnsafePointer<UInt16>, m: Int, n: Int, k: Int)
  -> [Sample]
{
  var samples = [Sample]()
  for i in 0..<min(8192, m * n) {
    let row = (i * 7919 + 13) % m
    let col = m == 1 ? (i * 104729 + 7) % n : (i * 104729 + i / m * 37 + 7) % n
    var sum = 0.0
    for j in 0..<k { sum += Double(wide(x[row * k + j])) * Double(wide(w[col * k + j])) }
    samples.append(Sample(index: row * n + col, reference: sum))
  }
  return samples
}

func attentionSamples(
  _ q: UnsafePointer<UInt16>, _ k: UnsafePointer<UInt16>, _ v: UnsafePointer<UInt16>, n: Int,
  heads: Int, causal: Bool
) -> [Sample] {
  var samples = [Sample]()
  for h in 0..<heads {
    let row = h * (n - 1) / (heads - 1)
    let base = h * n * 128
    var logits = [Double]()
    for j in 0..<(causal ? row + 1 : n) {
      var score = 0.0
      for d in 0..<128 {
        score += Double(wide(q[base + row * 128 + d])) * Double(wide(k[base + j * 128 + d]))
      }
      logits.append(score / sqrt(128.0))
    }
    let peak = logits.max() ?? 0
    var sum = 0.0
    var result = [Double](repeating: 0, count: 128)
    for (j, score) in logits.enumerated() {
      let p = exp(score - peak)
      sum += p
      for d in 0..<128 { result[d] += p * Double(wide(v[base + j * 128 + d])) }
    }
    for d in 0..<128 {
      samples.append(Sample(index: base + row * 128 + d, reference: result[d] / sum))
    }
  }
  return samples
}

private func measurePrecision(
  _ gpu: Runtime, _ kind: String, _ size: Int, product: (Int, Int)? = nil
) throws {
  let attention = kind == "sdpa"
  let causal = size == 512
  let heads = causal ? 32 : 24
  let width = causal ? 2560 : 3072
  let n = product?.0 ?? (kind == "up" ? (causal ? 9728 : 27648) : width)
  let k = product?.1 ?? (kind == "up" ? width : (causal ? 9728 : 12288))
  let shape = [1, heads, size, 128]
  var rng = PrecisionRandom()
  func random(_ shape: [Int]) throws -> Tensor {
    let t = try gpu.tensor(shape)
    let values = t.pointer.assumingMemoryBound(to: UInt16.self)
    for i in 0..<t.count { values[i] = rng.next() }
    return t
  }
  func ptr(_ t: Tensor) -> UnsafePointer<UInt16> {
    UnsafePointer(t.pointer.assumingMemoryBound(to: UInt16.self))
  }
  let x = try random(attention ? shape : [size, k])
  let w = try random(attention ? shape : [n, k])
  let output = try gpu.tensor(attention ? shape : [size, n])
  var feeds = ["x": x, "w": w]
  let samples: [Sample]
  if attention {
    let v = try random(shape)
    feeds["v"] = v
    if causal {
      let mask: [UInt16] = (0..<size * size).map { $0 % size <= $0 / size ? 0 : 0xff80 }
      feeds["mask"] = try gpu.tensor([1, 1, size, size], .bFloat16, bytes(mask))
    }
    samples = attentionSamples(ptr(x), ptr(w), ptr(v), n: size, heads: heads, causal: causal)
  } else {
    samples = productSamples(ptr(x), ptr(w), m: size, n: n, k: k)
  }
  var fp32 = [UInt16]()
  for method in ["graph32", "graphBF16", "mpp"] {
    try autoreleasepool {
      // Bound the score workspace if FP32 SDPA falls back to unfused math.
      let batches = attention && size == 14912 && method == "graph32" ? heads : 1
      let encode: (MPSCommandBuffer) throws -> Void
      if method == "mpp" {
        if let v = feeds["v"] {
          encode = { cb in
            try gpu.dispatch(
              cb, "online", [x, w, v, output],
              [UInt32(size), UInt32(size), 128, 0, UInt32(size), 1, causal ? 1 : 0], count: 0,
              groups: MTLSize(width: 1, height: (size + 31) / 32, depth: heads))
          }
        } else {
          encode = { try gpu.linear($0, x, w, output) }
        }
      } else {
        let g = Graph([:])
        let type: MPSDataType = method == "graph32" ? .float32 : .bFloat16
        func operand(_ name: String, _ shape: [Int]) -> Node { g.cast(g.input(name, shape), type) }
        let part = [1, heads / batches, size, 128]
        let a = operand("x", attention ? part : x.shape)
        let b = operand("w", attention ? part : w.shape)
        let y: Node
        if attention {
          y = g.g.scaledDotProductAttention(
            query: a, key: b, value: operand("v", part),
            mask: causal ? operand("mask", [1, 1, size, size]) : nil, scale: 1 / sqrt(Float(128)),
            name: nil)
        } else {
          y = g.g.matrixMultiplication(primary: a, secondary: g.perm(b, [1, 0]), name: nil)
        }
        let block = try Block(gpu, g.g, g.feeds, [g.cast(y)])
        encode = { cb in
          for i in 0..<batches {
            func view(_ t: Tensor) throws -> Tensor {
              try batches == 1 ? t : Tensor(t.buffer, part, offset: i * t.length / batches)
            }
            try block.encode(cb, feeds.mapValues(view), [view(output)]) {
              throw Failure("unexpected feed \($0)")
            }
          }
        }
      }
      for sample in samples {
        output.pointer.assumingMemoryBound(to: UInt16.self)[sample.index] = 0x7fc0
      }
      _ = try gpu.submit(encode)
      let times = try (0..<3).map { _ in try gpu.submit(encode) }
      let observed = samples.map { ptr(output)[$0.index] }
      if method == "graph32" { fp32 = observed }
      var peak = 0.0
      var sse = 0.0
      var roundedSSE = 0.0
      var misses = 0
      var differences = 0
      for (i, s) in samples.enumerated() {
        let actual = Double(wide(observed[i]))
        guard actual.isFinite else { throw Failure("nonfinite precision output") }
        let error = actual - s.reference
        let delta = actual - Double(wide(s.rounded))
        peak = max(peak, abs(error))
        sse += error * error
        roundedSSE += delta * delta
        if delta != 0 { misses += 1 }
        if observed[i] != fp32[i] { differences += 1 }
      }
      try emit([
        "op": kind, "batches": batches, "shape": attention ? shape : [size, n, k], "method": method,
        "gpu_ms": times.sorted()[1], "samples": samples.count, "mismatch_rounded_fp64": misses,
        "mismatch_graph32": differences, "max_abs_fp64": peak,
        "rmse_fp64": sqrt(sse / Double(samples.count)),
        "rmse_rounded_fp64": sqrt(roundedSSE / Double(samples.count)),
      ])
    }
  }
}

func precisionCheck(size: Int? = nil, small: Bool = false) throws {
  let sizes = [512, 1536, 4608, 14912]
  if let size, !sizes.contains(size) { throw Failure("expected 512, 1536, 4608 or 14912") }
  let gpu = try Runtime()
  if size == nil {
    for (name, m, n, k) in [
      ("time1", 1, 3072, 256), ("time2", 1, 3072, 3072), ("norm_out", 1, 6144, 3072),
      ("single_mod", 1, 9216, 3072), ("dual_mod", 1, 18432, 3072), ("context", 512, 3072, 7680),
    ] {
      try autoreleasepool { try measurePrecision(gpu, name, m, product: (n, k)) }
    }
    for m in [256, 320, 1024, 4096, 14400] {
      try autoreleasepool { try measurePrecision(gpu, "x_embedder", m, product: (3072, 128)) }
      try autoreleasepool { try measurePrecision(gpu, "proj_out", m, product: (128, 3072)) }
    }
    if small { return }
  }
  for n in sizes where size == nil || size == n {
    for kind in ["sdpa", "up", "down"] {
      try autoreleasepool { try measurePrecision(gpu, kind, n) }
    }
  }
}
