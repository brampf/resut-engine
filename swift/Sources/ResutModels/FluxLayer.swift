import Foundation
import struct ResutContracts.EffectiveSettings
import MetalPerformanceShadersGraph
import ResutMetal

enum FluxMode: String {
  case strict, corrected, split
  case reference  // frozen graph witness and draft baseline
  init(pixels: Int) {
    self = EffectiveSettings.fluxProducts(pixels) == EffectiveSettings.splitProducts ? .split : .corrected
  }
  static func developer(
    _ pixels: Int, _ override: String? = ProcessInfo.processInfo.environment["RESUT_FLUX_PRODUCTS"]
  ) throws -> Self {
    switch override {
    case nil, "": return Self(pixels: pixels)
    case "strict": return .strict
    case "split": return .split
    default: throw Failure("expected strict or split for RESUT_FLUX_PRODUCTS")
    }
  }
  func effective(_ calibration: FluxCalibration?) -> String {
    self == .corrected && calibration == .fallback ? "strict_fallback" : rawValue
  }
}

// Serial stages reuse the same named slots. Build the largest (joint) layer first.
final class FluxArena {
  let gpu: Runtime
  var buffers = [String: MTLBuffer]()
  var library: MTLLibrary?
  var kernels = [String: MTLComputePipelineState]()
  var gain: Float = 1
  init(_ gpu: Runtime) { self.gpu = gpu }
  func tensor(_ key: String, _ shape: [Int], _ type: MPSDataType = .float32) throws -> Tensor {
    if buffers[key] == nil { buffers[key] = try gpu.tensor(shape, type).buffer }
    guard let b = buffers[key] else { throw Failure("missing arena slot") }
    return try Tensor(b, shape, type)
  }
  func kernel(_ key: String) throws -> MTLComputePipelineState {
    if let k = kernels[key] { return k }
    if library == nil { library = try gpu.fluxLibrary() }
    guard let f = library?.makeFunction(name: key) else { throw Failure("missing " + key) }
    let k = try gpu.device.makeComputePipelineState(function: f)
    kernels[key] = k
    return k
  }
  // Bands partition independent queries. Every row reads all keys in the same order.
  func attention(_ cb: Submission, _ tensors: [Tensor], _ n: Int, corrected: Bool) throws {
    let factor: Float = corrected ? gain * gain : 1
    let band = n > 6144 ? 4096 : n
    for start in stride(from: 0, to: n, by: band) {
      if start > 0 { cb.commitAndContinue() }
      try dispatch(
        cb, corrected ? "online" : "onlineStrict", tensors,
        [UInt32(n), factor.bitPattern, UInt32(start)], 1, (min(band, n - start) + 31) / 32, 24)
    }
  }
  func dispatch(
    _ cb: Submission, _ key: String, _ args: [Tensor], _ p: SIMD3<UInt32>, _ x: Int, _ y: Int = 1,
    _ z: Int = 1, extra: UInt32 = Float(1).bitPattern
  ) throws {
    let k = try kernel(key)
    guard let e = cb.makeComputeCommandEncoder() else { throw Failure("MPP encoder") }
    defer { e.endEncoding() }
    let threads =
      key.hasPrefix("soft")
      ? 32
      : key.hasPrefix("online")
        ? 128
        : 64
    guard threads <= k.maxTotalThreadsPerThreadgroup else {
      throw Failure("unsupported group size")
    }
    e.setComputePipelineState(k)
    for (i, t) in args.enumerated() { e.setBuffer(t.buffer, offset: t.offset, index: i) }
    var v = SIMD4(p, extra)
    e.setBytes(&v, length: 16, index: args.count)
    e.dispatchThreadgroups(
      .init(width: x, height: y, depth: z),
      threadsPerThreadgroup: .init(width: threads, height: 1, depth: 1))
  }
}
private let d = 3072
struct FluxLayer {
  let arena: FluxArena, n: Int, mode: FluxMode
  var gpu: Runtime { arena.gpu }
  var work = [(Submission, String) throws -> Void]()
  var dump = false
  var observations = [String: Tensor]()
  mutating func graph(
    _ g: Graph, _ args: [String: Tensor], _ outputs: [Node], _ dest: [Tensor], _ w: Weights
  ) throws {
    let b = try Block(gpu, g.g, g.feeds, outputs)
    work.append { cb, key in try b.encode(cb, args, dest) { try w.get(key + $0) } }
  }
  mutating func project(_ x: Tensor, _ name: String, _ width: Int, _ w: Weights) throws -> Tensor {
    let k = x.shape[1]
    let m = n
    let y = try arena.tensor(name, [n, width])
    let pair = mode == .split
    let a = try pair ? arena.tensor("pack" + String(k), [2 * m, k], .bFloat16) : x
    let reuse = name == "attn.to_k" || name == "attn.to_v"
    let kernel = mode == .reference ? "strict" : mode.rawValue
    work.append { [arena] cb, prefix in
      let b = try w.get(prefix + name + ".weight")
      guard b.shape == [width, k] else { throw Failure("wrong projection shape") }
      if pair && !reuse {
        try arena.gpu.dispatch(cb, "fluxPack", [x, a], [UInt32(x.count), 1], count: x.count)
      }
      try arena.dispatch(
        cb, kernel, [a, b, y], [UInt32(m), UInt32(width), UInt32(k)], width / 64, (m + 63) / 64,
        extra: arena.gain.bitPattern)
    }
    return y
  }
  mutating func build(_ w: Weights, _ x: Tensor, _ mods: [Tensor], _ split: Int, _ coords: [Float])
    throws -> Tensor
  {
    let a = Graph([:])
    let state = a.input("x", [n, d], .float32)
    let starts = split == 0 ? [0] : [0, split]
    let ranges = starts.map { $0..<($0 == 0 && split > 0 ? split : n) }
    func part(_ g: Graph, _ x: Node, _ r: Range<Int>) -> Node {
      ranges.count == 1 ? x : g.slice(x, 0, r.lowerBound, r.count)
    }
    func join(_ g: Graph, _ xs: [Node]) -> Node { xs.count == 1 ? xs[0] : g.cat(xs, 0) }
    var args = ["x": x]
    let modulated = ranges.enumerated().map { i, r in
      args["m\(i)"] = mods[i]
      let m = a.input("m\(i)", [1, 3 * d], .float32)
      let ln = a.normalized(part(a, state, r), axes: [-1], center: true)
      return a.add(a.mul(ln, a.add(a.scalar(1), a.slice(m, 1, d, d))), a.slice(m, 1, 0, d))
    }
    let z = try arena.tensor("z", [n, d])
    try graph(a, args, [join(a, modulated)], [z], w)
    let q = try project(z, "attn.to_q", d, w)
    let k = try project(z, "attn.to_k", d, w)
    let v = try project(z, "attn.to_v", d, w)

    let axes = [n, 64, 1]
    let angles = coords.flatMap { p in (0..<16).map { p * powf(10000, -Float($0) / 16) } }
    let cosines = try gpu.tensor(axes, .float32, bytes(angles.map(cosf)))
    let sines = try gpu.tensor(axes, .float32, bytes(angles.map(sinf)))
    let context = try arena.tensor("context", [n, d])
    if mode != .reference {
      let rows = max(n, 128)
      let heads = try ["rq", "rk", "rv"].map { try arena.tensor($0, [24, rows, 128]) }
      work.append { [arena, n] cb, key in
        let gains = try ["q", "k"].map { try w.get(key + "attn.norm_" + $0 + ".weight") }
        try arena.dispatch(
          cb, "prepareHeads", [q, k, v] + gains + [cosines, sines] + heads, [UInt32(n), 0, 0],
          rows * 12)
      }
      work.append { [arena, n, mode] cb, _ in
        try arena.attention(cb, heads + [context], n, corrected: mode == .corrected)
      }
    } else {
      let g = Graph(["attn.norm_q.weight": [128], "attn.norm_k.weight": [128]])
      let c = g.input("fcos", axes, .float32)
      let s = g.input("fsin", axes, .float32)
      func heads(_ key: String) -> Node {
        g.heads(g.input(key, [n, d], .float32), n, 24)
      }
      func rope(_ key: String) throws -> Node {
        let norm = g.normalized(heads(key), axes: [-1], center: false)
        let gain = try g.cast(g.weight("attn.norm_" + key + ".weight"), .float32)
        let t = g.shape(g.mul(norm, gain), [1, 24, n, 64, 2])
        let r = g.slice(t, 4, 0, 1)
        let i = g.slice(t, 4, 1, 1)
        let rot = g.cat([g.sub(g.mul(r, c), g.mul(i, s)), g.add(g.mul(i, c), g.mul(r, s))], 4)
        return g.shape(rot, [1, 24, n, 128])
      }
      let qa = try rope("q")
      let ka = try rope("k")
      let va = heads("v")
      let feeds = ["q": q, "k": k, "v": v, "fcos": cosines, "fsin": sines]
      let band = n > 6144 ? 512 : n
      let spans = stride(from: 0, to: n, by: band).map { first in
        let query = band == n ? qa : g.slice(qa, 2, first, min(band, n - first))
        return g.g.scaledDotProductAttention(
          query: query, key: ka, value: va, mask: nil, scale: 1 / sqrt(Float(128)), name: nil)
      }
      let h = spans.count == 1 ? spans[0] : g.cat(spans, 2)
      var targets = [g.shape(g.perm(g.cast(h, .float32), [0, 2, 1, 3]), [n, d])]
      var outputs = [context]
      if dump {
        targets += [qa, ka, va]
        for name in ["rq", "rk", "rv"] { outputs.append(try arena.tensor(name, [1, 24, n, 128])) }
      }
      try graph(g, feeds, targets, outputs, w)
    }
    args["attn"] = try project(context, "attn.to_out.0", d, w)
    let ff = try project(z, "ff.linear_in", 6 * d, w)
    let u = Graph([:])
    let hidden = try arena.tensor("hidden", [n, 3 * d])
    let f = u.input("f", [n, 6 * d], .float32)
    let l = u.slice(f, 1, 0, 3 * d)
    try graph(
      u, ["f": ff], [u.mul(u.mul(l, u.g.sigmoid(with: l, name: nil)), u.slice(f, 1, 3 * d, 3 * d))],
      [hidden], w)
    args["ff"] = try project(hidden, "ff.linear_out", d, w)
    observations = [
      "q": q, "k": k, "v": v, "sdpa": context, "attention": args["attn"], "ff": args["ff"],
    ].compactMapValues { $0 }
    let b = Graph([:])
    let sum = b.add(b.input("attn", [n, d], .float32), b.input("ff", [n, d], .float32))
    let delta = ranges.enumerated().map { i, r in
      b.mul(part(b, sum, r), b.slice(b.input("m\(i)", [1, 3 * d], .float32), 1, 2 * d, d))
    }
    let out = try arena.tensor("updated", [n, d])
    try graph(b, args, [b.add(b.input("x", [n, d], .float32), join(b, delta))], [out], w)
    return out
  }
  func encode(_ cb: Submission, _ prefix: String) throws {
    for (i, op) in work.enumerated() {
      if n > 6144 && (i == 4 || i == work.count - 5) { cb.commitAndContinue() }
      try op(cb, prefix)
    }
  }
}
