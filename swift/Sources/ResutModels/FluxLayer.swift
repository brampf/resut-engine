import Foundation
import MetalPerformanceShadersGraph
import ResutMetal

// Projection, SDPA and MLP can be varied independently by the developer tool.
struct FluxMode {
  let attention, sdpa, ff: String
  init(_ value: String, _ pixels: Int) throws {
    let parts = value.components(separatedBy: "+")
    let products = ["w", "fp32", "strict", "relaxed", "wideout", "split"]
    let preset: [String]
    switch value {
    case "attention32": preset = ["fp32", "fp32", "w"]
    case "ff32": preset = ["w", "bf16", "fp32"]
    default: preset = parts.count == 1 ? [value, value == "w" ? "bf16" : "fp32", value] : parts
    }
    guard preset.count == 3, products.contains(preset[0]), products.contains(preset[2]),
      ["bf16", "fp32", "mpp"].contains(preset[1])
    else { throw Failure("invalid FLUX 3 products") }
    if pixels > 2_088_960 {
      attention = "strict"
      sdpa = "fp32"
      ff = "strict"
    } else {
      attention = preset[0]
      sdpa = preset[1]
      ff = preset[2]
    }
  }
  var name: String { [attention, sdpa, ff].joined(separator: "+") }
}

// Serial stages reuse the same named slots. Build the largest (joint) layer first.
final class FluxArena {
  let gpu: Runtime
  var buffers = [String: MTLBuffer]()
  var library: MTLLibrary?
  var kernels = [String: MTLComputePipelineState]()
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
  func dispatch(
    _ cb: Submission, _ key: String, _ args: [Tensor], _ p: SIMD3<UInt32>, _ x: Int, _ y: Int = 1,
    _ z: Int = 1
  ) throws {
    let k = try kernel(key)
    guard let e = cb.makeComputeCommandEncoder() else { throw Failure("MPP encoder") }
    e.setComputePipelineState(k)
    for (i, t) in args.enumerated() { e.setBuffer(t.buffer, offset: t.offset, index: i) }
    var v = p
    e.setBytes(&v, length: 16, index: args.count)
    e.dispatchThreadgroups(
      .init(width: x, height: y, depth: z),
      threadsPerThreadgroup: .init(width: key == "soft" ? 32 : 64, height: 1, depth: 1))
    e.endEncoding()
  }
}
private let d = 3072
struct FluxLayer {
  let arena: FluxArena, n: Int, mode: FluxMode
  var gpu: Runtime { arena.gpu }
  var work = [(Submission, String) throws -> Void]()
  var products = [String: Block]()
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
    let key = name + ".weight"
    let variant = name.hasPrefix("ff") ? mode.ff : mode.attention
    if variant == "w" || variant == "fp32" {
      let id = "\(k)-\(width)-\(variant)"
      if products[id] == nil {
        let g = Graph(["b.weight": [width, k]])
        let a = g.input("x", [m, k], .float32)
        let z =
          try variant == "fp32" ? g.project32(a, "b") : g.cast(g.linear(g.cast(a), "b"), .float32)
        products[id] = try Block(gpu, g.g, g.feeds, [z])
      }
      guard let b = products[id] else { throw Failure("missing product") }
      work.append { cb, prefix in try b.encode(cb, ["x": x], [y]) { _ in try w.get(prefix + key) } }
    } else {
      let split = variant == "split"
      let pack = split || variant == "wideout"
      let a = try pack ? arena.tensor("pack" + String(k), [split ? m * 2 : m, k], .bFloat16) : x
      let out = try split ? arena.tensor("split" + String(width), [m * 2, width]) : y
      work.append { [arena] cb, prefix in
        let b = try w.get(prefix + key)
        guard b.shape == [width, k] else { throw Failure("wrong projection shape") }
        if pack {
          try arena.gpu.dispatch(
            cb, "fluxPack", [x, a], [UInt32(x.count), split ? 1 : 0], count: x.count)
        }
        try arena.dispatch(
          cb, pack ? "wideout" : variant, [a, b, out],
          SIMD3(UInt32(a.shape[0]), UInt32(width), UInt32(k)), width / 64, (a.shape[0] + 63) / 64)
        if split {
          try arena.gpu.dispatch(cb, "fluxSum", [out, y], [UInt32(y.count)], count: y.count)
        }
      }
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

    let g = Graph(["attn.norm_q.weight": [128], "attn.norm_k.weight": [128]])
    let axes = [n, 64, 1]
    let angles = coords.flatMap { p in (0..<16).map { p * powf(10000, -Float($0) / 16) } }
    let c = g.input("fcos", axes, .float32)
    let s = g.input("fsin", axes, .float32)
    let dtype: MPSDataType = mode.sdpa != "fp32" ? .bFloat16 : .float32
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
      return g.cast(g.shape(rot, [1, 24, n, 128]), dtype)
    }
    let qa = try rope("q")
    let ka = try rope("k")
    let va = g.cast(heads("v"), dtype)
    let feeds = try [
      "q": q, "k": k, "v": v, "fcos": gpu.tensor(axes, .float32, bytes(angles.map(cosf))),
      "fsin": gpu.tensor(axes, .float32, bytes(angles.map(sinf))),
    ]
    let context = try arena.tensor("context", [n, d])
    if mode.sdpa == "mpp" {
      let shape = [1, 24, n, 128]
      let qkv = try ["rq", "rk", "rv"].map { try arena.tensor($0, shape, .bFloat16) }
      try graph(g, feeds, [qa, ka, va], qkv, w)
      let h = try arena.tensor("heads", shape)
      let band = min(n, 512)
      let scores = try arena.tensor("scores", [24, band, n])
      let probs = try arena.tensor("probs", [24, band, n], .bFloat16)
      work.append { [arena, n] cb, _ in
        for start in stride(from: 0, to: n, by: band) {
          let m = min(band, n - start)
          let p = SIMD3(UInt32(n), UInt32(m), UInt32(start))
          try arena.dispatch(
            cb, "score", [qkv[0], qkv[1], scores], p, (n + 63) / 64, (m + 63) / 64, 24)
          try arena.dispatch(cb, "soft", [scores, probs], p, 24 * m)
          try arena.dispatch(cb, "value32", [probs, qkv[2], h], p, 2, (m + 63) / 64, 24)
        }
      }
      let t = Graph([:])
      try graph(
        t, ["h": h], [t.shape(t.perm(t.input("h", shape, .float32), [0, 2, 1, 3]), [n, d])],
        [context], w)
    } else {
      let band = n > 6144 ? 512 : n
      let spans = stride(from: 0, to: n, by: band).map { first in
        let query = band == n ? qa : g.slice(qa, 2, first, min(band, n - first))
        return g.g.scaledDotProductAttention(
          query: query, key: ka, value: va, mask: nil, scale: 1 / sqrt(Float(128)), name: nil)
      }
      let h = spans.count == 1 ? spans[0] : g.cat(spans, 2)
      try graph(
        g, feeds, [g.shape(g.perm(g.cast(h, .float32), [0, 2, 1, 3]), [n, d])], [context], w)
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
    for op in work { try op(cb, prefix) }
  }
}
