import MetalPerformanceShadersGraph
import ResutMetal

typealias Node = MPSGraphTensor
final class Graph {
  let g = MPSGraph()
  var feeds = [String: Node]()
  let shapes: [String: [Int]]
  init(_ shapes: [String: [Int]]) { self.shapes = shapes }
  func input(_ name: String, _ shape: [Int], _ type: MPSDataType = .bFloat16) -> Node {
    if let t = feeds[name] { return t }
    let t = g.placeholder(shape: dims(shape), dataType: type, name: name)
    feeds[name] = t
    return t
  }
  func weight(_ name: String) throws -> Node {
    guard let shape = shapes[name] else { throw Failure("missing graph weight \(name)") }
    return input(name, shape)
  }
  func cast(_ a: Node, _ type: MPSDataType = .bFloat16) -> Node { g.cast(a, to: type, name: nil) }
  func add(_ a: Node, _ b: Node) -> Node { g.addition(a, b, name: nil) }
  func sub(_ a: Node, _ b: Node) -> Node { g.subtraction(a, b, name: nil) }
  func mul(_ a: Node, _ b: Node) -> Node { g.multiplication(a, b, name: nil) }
  func shape(_ a: Node, _ s: [Int]) -> Node { g.reshape(a, shape: dims(s), name: nil) }
  func perm(_ a: Node, _ p: [Int]) -> Node { g.transpose(a, permutation: dims(p), name: nil) }
  func slice(_ a: Node, _ axis: Int, _ start: Int, _ length: Int) -> Node {
    g.sliceTensor(a, dimension: axis, start: start, length: length, name: nil)
  }
  func cat(_ a: [Node], _ axis: Int) -> Node { g.concatTensors(a, dimension: axis, name: nil) }
  func scalar(_ value: Double, _ type: MPSDataType = .float32) -> Node {
    g.constant(value, dataType: type)
  }
  func linear(_ x: Node, _ key: String, bias: Bool = false) throws -> Node {
    let w = try weight(key + ".weight")
    let y = g.matrixMultiplication(primary: x, secondary: perm(w, [1, 0]), name: nil)
    return try bias ? add(y, weight(key + ".bias")) : y
  }
  func silu(_ a: Node) -> Node {
    let f = cast(a, .float32)
    return cast(mul(f, g.sigmoid(with: f, name: nil)))
  }
  func normalized(_ a: Node, axes: [NSNumber], center: Bool) -> Node {
    let f = cast(a, .float32)
    let x = center ? sub(f, g.mean(of: f, axes: axes, name: nil)) : f
    let v = g.mean(of: mul(x, x), axes: axes, name: nil)
    return mul(x, g.reciprocalSquareRoot(add(v, scalar(1e-6)), name: nil))
  }
  func rms(_ x: Node, _ name: String) throws -> Node {
    try mul(cast(normalized(x, axes: [-1], center: false)), weight(name + ".weight"))
  }
  func heads(_ x: Node, _ n: Int, _ h: Int) -> Node {
    perm(shape(x, [1, n, h, 128]), [0, 2, 1, 3])
  }
  func attend(_ q: Node, _ k: Node, _ v: Node, _ n: Int, _ h: Int, mask: Node? = nil) -> Node {
    let a = g.scaledDotProductAttention(
      query: q, key: k, value: v, mask: mask, scale: 1 / sqrt(Float(128)), name: nil)
    return shape(perm(a, [0, 2, 1, 3]), [n, h * 128])
  }
  func qwen() throws -> [Node] {
    let x = input("x", [512, 2560])
    let mask = input("mask", [1, 1, 512, 512])
    let c = input("cos", [512, 64])
    let s = input("sin", [512, 64])
    let a = try rms(x, "input_layernorm")
    func project(_ key: String, _ count: Int) throws -> Node {
      let t = try heads(linear(a, "self_attn." + key + "_proj"), 512, count)
      if key == "v" { return t }
      let z = try rms(t, "self_attn." + key + "_norm")
      let l = slice(z, 3, 0, 64)
      let r = slice(z, 3, 64, 64)
      return cat([sub(mul(l, c), mul(r, s)), add(mul(r, c), mul(l, s))], 3)
    }
    func expand(_ t: Node) -> Node {
      let repeated = g.broadcast(shape(t, [8, 1, 512, 128]), shape: [8, 4, 512, 128], name: nil)
      return shape(repeated, [1, 32, 512, 128])
    }
    let attention = try attend(
      project("q", 32), expand(project("k", 8)), expand(project("v", 8)), 512, 32, mask: mask)
    let y = try add(x, linear(attention, "self_attn.o_proj"))
    let f = try rms(y, "post_attention_layernorm")
    let ff = try mul(silu(linear(f, "mlp.gate_proj")), linear(f, "mlp.up_proj"))
    return try [add(y, linear(ff, "mlp.down_proj"))]
  }
  func start(_ n: Int) throws -> [Node] {
    let embed = "time_guidance_embed.timestep_embedder."
    let t = try silu(
      linear(silu(linear(input("time", [1, 256]), embed + "linear_1")), embed + "linear_2"))
    let mods = try [
      "double_stream_modulation_img", "double_stream_modulation_txt", "single_stream_modulation",
      "norm_out",
    ].map { try linear(t, $0 + ".linear") }
    let x = try cat(
      [
        linear(input("text", [512, 7680]), "context_embedder"),
        linear(input("latent", [n, 128]), "x_embedder"),
      ], 0)
    return [x, shape(cat(mods, 1), [17, 3072])]
  }
  func modulation(_ i: Int) -> Node { slice(input("mods", [17, 3072]), 0, i, 1) }
  func modulate(_ a: Node, _ start: Int, final: Bool = false) -> Node {
    let x = cast(normalized(a, axes: [1], center: true))
    let scale = add(modulation(start + (final ? 0 : 1)), scalar(1, .bFloat16))
    return add(mul(x, scale), modulation(start + (final ? 1 : 0)))
  }
  func rotate(_ x: Node, _ n: Int) -> Node {
    let c = input("cos", [n, 64, 1], .float32)
    let s = input("sin", [n, 64, 1], .float32)
    let pair = shape(x, [1, 24, n, 64, 2])
    let l = cast(slice(pair, 4, 0, 1), .float32)
    let r = cast(slice(pair, 4, 1, 1), .float32)
    return shape(
      cat([cast(sub(mul(l, c), mul(r, s))), cast(add(mul(r, c), mul(l, s)))], 4), [1, 24, n, 128])
  }
  func dual(_ n: Int) throws -> [Node] {
    let x = input("x", [n, 3072])
    let streams = [slice(x, 0, 0, 512), slice(x, 0, 512, n - 512)]
    let mod = [modulate(streams[0], 6), modulate(streams[1], 0)]
    func project(_ key: String) throws -> Node {
      let parts = try (0...1).map { i in
        let projection = i == 0 ? "add_" + key + "_proj" : "to_" + key
        let h = try heads(linear(mod[i], "attn." + projection), i == 0 ? 512 : n - 512, 24)
        return try key == "v" ? h : rms(h, "attn.norm_" + (i == 0 ? "added_" : "") + key)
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
      let y = add(streams[i], mul(modulation(base + 2), update))
      let z = try linear(modulate(y, base + 3), ff + "linear_in")
      let f = mul(silu(slice(z, 1, 0, 9216)), slice(z, 1, 9216, 9216))
      return try add(y, mul(modulation(base + 5), linear(f, ff + "linear_out")))
    }
    return [cat(output, 0)]
  }
  func joint(_ n: Int) throws -> [Node] {
    let x = input("x", [n, 3072])
    let z = try linear(modulate(x, 12), "to_qkv_mlp_proj")
    func head(_ i: Int) -> Node { heads(slice(z, 1, i * 3072, 3072), n, 24) }
    let a = try attend(
      rotate(rms(head(0), "norm_q"), n), rotate(rms(head(1), "norm_k"), n), head(2), n, 24)
    let f = mul(silu(slice(z, 1, 9216, 9216)), slice(z, 1, 18432, 9216))
    return try [add(x, mul(modulation(14), linear(cat([a, f], 1), "to_out")))]
  }
  func last(_ n: Int) throws -> [Node] {
    let img = slice(input("x", [n + 512, 3072]), 0, 512, n)
    return try [linear(modulate(img, 15, final: true), "proj_out")]
  }
}
