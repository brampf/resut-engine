import MetalPerformanceShadersGraph
import ResutMetal
import struct ResutContracts.BundleSpec

extension BundleSpec {
  var conditioningType: MPSDataType { fp32Conditioning ? .float32 : .bFloat16 }
}

typealias Node = MPSGraphTensor
class Graph {
  var decoder32 = false
  let g = MPSGraph()
  var feeds = [String: Node]()
  let shapes: [String: [Int]]
  init(_ shapes: [String: [Int]]) {
    self.shapes = shapes
  }
  func input(_ name: String, _ shape: [Int], _ type: MPSDataType = .bFloat16) -> Node {
    if let t = feeds[name] { return t }
    let t = g.placeholder(shape: dims(shape), dataType: type, name: name)
    feeds[name] = t
    return t
  }
  func weight(_ name: String) throws -> Node {
    guard let shape = shapes[name] else { throw Failure("missing graph weight \(name)") }
    return input(name, shape, decoder32 ? .float32 : .bFloat16)
  }
  func cast(_ a: Node, _ dst: MPSDataType = .bFloat16) -> Node {
    return a.dataType == dst ? a : g.cast(a, to: dst, name: nil)
  }
  func residual(_ x: Node, _ update: Node, _ gate: Node? = nil) -> Node {
    let y = cast(update, .float32)
    return add(x, gate.map { mul($0, y) } ?? y)
  }
  func add(_ a: Node, _ b: Node) -> Node { g.addition(a, b, name: nil) }
  func sub(_ a: Node, _ b: Node) -> Node { g.subtraction(a, b, name: nil) }
  func mul(_ a: Node, _ b: Node) -> Node { g.multiplication(a, b, name: nil) }
  func shape(_ a: Node, _ s: [Int]) -> Node { g.reshape(a, shape: dims(s), name: nil) }
  func perm(_ a: Node, _ p: [Int]) -> Node { g.transpose(a, permutation: dims(p), name: nil) }
  func slice(_ a: Node, _ axis: Int, _ start: Int, _ length: Int) -> Node {
    g.sliceTensor(a, dimension: axis, start: start, length: length, name: nil)
  }
  func cat(_ a: [Node], _ axis: Int) -> Node { g.concatTensors(a, dimension: axis, name: nil) }
  func scalar(_ value: Double) -> Node {
    g.constant(value, dataType: .float32)
  }
  func linear(_ x: Node, _ key: String, bias: Bool = false) throws -> Node {
    let w = try weight(key + ".weight")
    let y = g.matrixMultiplication(primary: x, secondary: perm(w, [1, 0]), name: nil)
    return try bias ? add(y, weight(key + ".bias")) : y
  }
  // The modulation heads retain the FP32 result. Other small projections
  // round at the call site, before the next activation or stage boundary.
  func project32(_ x: Node, _ key: String) throws -> Node {
    let w = try cast(weight(key + ".weight"), .float32)
    return g.matrixMultiplication(
      primary: cast(x, .float32), secondary: perm(w, [1, 0]), name: nil)
  }
  func affine(_ x: Node, _ key: String) throws -> Node {
    try add(project32(x, key), cast(weight(key + ".bias"), .float32))
  }
  func prediction(_ x: Node) -> Node { cast(x) }
  func silu(_ a: Node) -> Node {
    let f = cast(a, .float32)
    return cast(mul(f, g.sigmoid(with: f, name: nil)), decoder32 ? .float32 : .bFloat16)
  }
  func normalized(_ a: Node, axes: [NSNumber], center: Bool, epsilon: Double = 1e-6) -> Node {
    let f = cast(a, .float32)
    let x = center ? sub(f, g.mean(of: f, axes: axes, name: nil)) : f
    let v = g.mean(of: mul(x, x), axes: axes, name: nil)
    return mul(x, g.reciprocalSquareRoot(add(v, scalar(epsilon)), name: nil))
  }
  func rms(_ x: Node, _ name: String) throws -> Node {
    let z = normalized(x, axes: [-1], center: false)
    let w = try weight(name + ".weight")
    return cast(mul(cast(z, x.dataType), cast(w, x.dataType)))
  }
  func rms32(_ x: Node, _ key: String, epsilon: Double = 1e-6) throws -> Node {
    try mul(
      normalized(x, axes: [-1], center: false, epsilon: epsilon),
      cast(weight(key + ".weight"), .float32))
  }
  func heads(_ x: Node, _ n: Int, _ h: Int) -> Node {
    perm(shape(x, [1, n, h, 128]), [0, 2, 1, 3])
  }
  func attend(_ q: Node, _ k: Node, _ v: Node, _ n: Int, _ h: Int, mask: Node? = nil) -> Node {
    // FP32 attention and masked long prompts can take an unfused SDPA path.
    // Split only query rows. Every slice still sees all the original keys.
    if n > 512 && h == 32 && (q.dataType == .float32 || mask != nil) {
      return cat(
        stride(from: 0, to: n, by: 512).map { start in
          let rows = min(512, n - start)
          return attend(
            slice(q, 2, start, rows), k, v, rows, h, mask: mask.map { slice($0, 2, start, rows) })
        }, 0)
    }
    let scale = 1 / sqrt(Float(128))
    let a = g.scaledDotProductAttention(
      query: q, key: k, value: v, mask: mask, scale: scale, name: nil)
    return shape(perm(cast(a), [0, 2, 1, 3]), [n, h * 128])
  }
  func qwenAttention(_ a: Node, _ n: Int) throws -> Node {
    let mask = input("mask", [1, 1, n, n])
    let c = input("cos", [n, 64])
    let s = input("sin", [n, 64])
    func project(_ key: String, _ count: Int) throws -> Node {
      let projection = try linear(a, "self_attn." + key + "_proj")
      let t = heads(projection, n, count)
      if key == "v" { return t }
      let z = try rms(t, "self_attn." + key + "_norm")
      let l = slice(z, 3, 0, 64)
      let r = slice(z, 3, 64, 64)
      return cast(
        cat([sub(mul(l, c), mul(r, s)), add(mul(r, c), mul(l, s))], 3))
    }
    func expand(_ t: Node) -> Node {
      let repeated = g.broadcast(shape(t, [8, 1, n, 128]), shape: dims([8, 4, n, 128]), name: nil)
      return shape(repeated, [1, 32, n, 128])
    }
    return try attend(
      project("q", 32), expand(project("k", 8)), expand(project("v", 8)), n, 32, mask: mask)
  }
  func qwen(_ n: Int = 512, _ width: Int = 2560) throws -> [Node] {
    let x = input("x", [n, width], .float32)
    let attention = try qwenAttention(rms(x, "input_layernorm"), n)
    let y = try residual(x, linear(attention, "self_attn.o_proj"))
    let f = try rms(y, "post_attention_layernorm")
    let ff = try mul(silu(linear(f, "mlp.gate_proj")), linear(f, "mlp.up_proj"))
    return try [residual(y, linear(ff, "mlp.down_proj"))]
  }
  func conditioning(_ bundle: BundleSpec, _ n: Int, _ rows: Int) -> Node {
    let states: Node
    if bundle.qwen {
      states = slice(input("last", [n, 4096], .float32), 0, 14, rows)
    } else if bundle == .z {
      states = slice(input("last", [n, 2560], .float32), 0, 0, rows)
    } else {
      states = cat((0..<3).map { input("tap\($0)", [n, 2560], .float32) }, 1)
    }
    return cast(states, bundle.conditioningType)
  }
  func start(_ n: Int) throws -> [Node] {
    let embed = "time_guidance_embed.timestep_embedder."
    let time = input("time", [1, 256], .float32)
    let hidden = try silu(cast(project32(time, embed + "linear_1")))
    let t = try silu(cast(project32(hidden, embed + "linear_2")))
    let mods = try [
      "double_stream_modulation_img", "double_stream_modulation_txt", "single_stream_modulation",
      "norm_out",
    ].map { try project32(t, $0 + ".linear") }
    let text = try cast(project32(input("text", [512, 7680]), "context_embedder"))
    let image = try cast(project32(input("latent", [n, 128], .float32), "x_embedder"))
    let x = cat([text, image], 0)
    return [cast(x, .float32), shape(cat(mods, 1), [17, 3072])]
  }
  func modulation(_ i: Int) -> Node { slice(input("mods", [17, 3072], .float32), 0, i, 1) }
  func modulate(_ a: Node, _ start: Int, final: Bool = false) -> Node {
    let x = normalized(a, axes: [1], center: true)
    let scale = add(modulation(start + (final ? 0 : 1)), scalar(1))
    let y = add(mul(x, scale), modulation(start + (final ? 1 : 0)))
    return final ? y : cast(y)
  }
  // Q and K stay in FP32 from RMS normalization through rotation. Round only for attention.
  func rotate(_ x: Node, _ n: Int, _ heads: Int = 24) -> Node {
    let c = input("cos", [n, 64, 1], .float32)
    let s = input("sin", [n, 64, 1], .float32)
    let pair = shape(x, [1, heads, n, 64, 2])
    let l = slice(pair, 4, 0, 1)
    let r = slice(pair, 4, 1, 1)
    return shape(
      cat(
        [
          cast(sub(mul(l, c), mul(r, s))),
          cast(add(mul(r, c), mul(l, s))),
        ], 4), [1, heads, n, 128])
  }
  func dual(_ n: Int) throws -> [Node] {
    let x = input("x", [n, 3072], .float32)
    let streams = [slice(x, 0, 0, 512), slice(x, 0, 512, n - 512)]
    let mod = [modulate(streams[0], 6), modulate(streams[1], 0)]
    func project(_ key: String) throws -> Node {
      let parts = try (0...1).map { i in
        let projection = i == 0 ? "add_" + key + "_proj" : "to_" + key
        let h = try heads(linear(mod[i], "attn." + projection), i == 0 ? 512 : n - 512, 24)
        return try key == "v"
          ? h : rms32(h, "attn.norm_" + (i == 0 ? "added_" : "") + key)
      }
      let joined = cat(parts, 2)
      return key == "v" ? joined : rotate(joined, n)
    }
    let a = try attend(project("q"), project("k"), project("v"), n, 24)
    let output = try (0...1).map { i in
      let base = i == 0 ? 6 : 0
      let ff = i == 0 ? "ff_context." : "ff."
      let part = i == 0 ? slice(a, 0, 0, 512) : slice(a, 0, 512, n - 512)
      let update = try linear(part, i == 0 ? "attn.to_add_out" : "attn.to_out.0")
      let y = residual(streams[i], update, modulation(base + 2))
      let z = try linear(modulate(y, base + 3), ff + "linear_in")
      let f = mul(silu(slice(z, 1, 0, 9216)), slice(z, 1, 9216, 9216))
      return try residual(y, linear(f, ff + "linear_out"), modulation(base + 5))
    }
    return [cat(output, 0)]
  }
  func joint(_ n: Int) throws -> [Node] {
    let x = input("x", [n, 3072], .float32)
    let z = try linear(modulate(x, 12), "to_qkv_mlp_proj")
    func head(_ i: Int) -> Node { heads(slice(z, 1, i * 3072, 3072), n, 24) }
    let a = try attend(
      rotate(rms32(head(0), "norm_q"), n), rotate(rms32(head(1), "norm_k"), n),
      head(2), n, 24)
    let f = mul(silu(slice(z, 1, 9216, 9216)), slice(z, 1, 18432, 9216))
    return try [residual(x, linear(cat([a, f], 1), "to_out"), modulation(14))]
  }
  func last(_ n: Int) throws -> [Node] {
    let img = slice(input("x", [n + 512, 3072], .float32), 0, 512, n)
    return try [project32(modulate(img, 15, final: true), "proj_out")]
  }
}

// FP32 text encoders widen only the current graph’s feeds.
final class FP32TextGraph: Graph {
  override func input(_ name: String, _ shape: [Int], _ type: MPSDataType = .bFloat16) -> Node {
    super.input(name, shape, .float32)
  }
  override func weight(_ name: String) throws -> Node {
    guard let dims = shapes[name] else { throw Failure("missing weight " + name) }
    return super.cast(super.input(name, dims, .bFloat16), .float32)
  }
  override func cast(_ a: Node, _ dst: MPSDataType = .bFloat16) -> Node { super.cast(a, .float32) }
}
