import MetalPerformanceShadersGraph
import ResutMetal

typealias Node = MPSGraphTensor
enum Precision: String, CaseIterable {
  case small32, residual32, mod32, qk32, solver32
  case baseline, attention32, linear32, arithmetic32, roundEach, mpp, explicit32, rope32,
    phases64, oldQwen, capturedPhases, all32
}
extension Set where Element == Precision {
  // Working dtype of projections is independent of persistent block state.
  var stream: MPSDataType { contains(.residual32) ? .float32 : state }
  var mods: MPSDataType { contains(.mod32) ? .float32 : state }
  var rotary: MPSDataType { contains(.qk32) ? .float32 : state }
  var state: MPSDataType { contains(.all32) ? .float32 : .bFloat16 }
}

final class Graph {
  let precision: Set<Precision>
  let g = MPSGraph()
  var feeds = [String: Node]()
  let shapes: [String: [Int]]
  init(_ shapes: [String: [Int]], _ precision: Set<Precision> = []) {
    self.shapes = shapes
    self.precision = precision
  }
  func input(_ name: String, _ shape: [Int], _ type: MPSDataType = .bFloat16) -> Node {
    if let t = feeds[name] { return t }
    let t = g.placeholder(shape: dims(shape), dataType: type, name: name)
    feeds[name] = t
    return t
  }
  func weight(_ name: String) throws -> Node {
    guard let shape = shapes[name] else { throw Failure("missing graph weight \(name)") }
    return cast(input(name, shape))
  }
  func cast(_ a: Node, _ type: MPSDataType? = nil) -> Node {
    let dst = type ?? precision.state
    return a.dataType == dst ? a : g.cast(a, to: dst, name: nil)
  }
  func arithmetic(_ a: Node) -> Node { precision.contains(.arithmetic32) ? cast(a, .float32) : a }
  func residual(_ x: Node, _ update: Node, _ gate: Node? = nil) -> Node {
    let type: MPSDataType =
      precision.contains(.arithmetic32) || gate?.dataType == .float32 ? .float32 : precision.stream
    let y = cast(update, type)
    let delta = gate.map { mul(cast($0, type), y) } ?? y
    return cast(add(cast(x, type), delta), precision.stream)
  }
  func add(_ a: Node, _ b: Node) -> Node {
    if precision.contains(.roundEach) && a.dataType == .bFloat16 {
      return cast(g.addition(cast(a, .float32), cast(b, .float32), name: nil))
    }
    return g.addition(a, b, name: nil)
  }
  func sub(_ a: Node, _ b: Node) -> Node {
    if precision.contains(.roundEach) && a.dataType == .bFloat16 {
      return cast(g.subtraction(cast(a, .float32), cast(b, .float32), name: nil))
    }
    return g.subtraction(a, b, name: nil)
  }
  func mul(_ a: Node, _ b: Node) -> Node {
    if precision.contains(.roundEach) && a.dataType == .bFloat16 {
      return cast(g.multiplication(cast(a, .float32), cast(b, .float32), name: nil))
    }
    return g.multiplication(a, b, name: nil)
  }
  func shape(_ a: Node, _ s: [Int]) -> Node { g.reshape(a, shape: dims(s), name: nil) }
  func perm(_ a: Node, _ p: [Int]) -> Node { g.transpose(a, permutation: dims(p), name: nil) }
  func slice(_ a: Node, _ axis: Int, _ start: Int, _ length: Int) -> Node {
    g.sliceTensor(a, dimension: axis, start: start, length: length, name: nil)
  }
  func cat(_ a: [Node], _ axis: Int) -> Node { g.concatTensors(a, dimension: axis, name: nil) }
  func scalar(_ value: Double, _ type: MPSDataType = .float32) -> Node {
    g.constant(value, dataType: type)
  }
  func linear(
    _ x: Node, _ key: String, bias: Bool = false, small: Bool = false, result: MPSDataType? = nil
  ) throws -> Node {
    let w = try weight(key + ".weight")
    let type: MPSDataType =
      precision.contains(.linear32) || (small && precision.contains(.small32)) || result == .float32
      ? .float32 : precision.state
    let y = cast(
      g.matrixMultiplication(
        primary: cast(x, type), secondary: perm(cast(w, type), [1, 0]), name: nil), result)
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
  func rms(_ x: Node, _ name: String, head: Bool = false) throws -> Node {
    let z = normalized(x, axes: [-1], center: false)
    let w = try weight(name + ".weight")
    if head && precision.contains(.qk32) {
      return mul(z, cast(w, .float32))
    }
    return precision.contains(.arithmetic32) ? cast(mul(z, arithmetic(w))) : mul(cast(z), w)
  }
  func heads(_ x: Node, _ n: Int, _ h: Int) -> Node {
    perm(shape(x, [1, n, h, 128]), [0, 2, 1, 3])
  }
  func attend(_ q: Node, _ k: Node, _ v: Node, _ n: Int, _ h: Int, mask: Node? = nil) -> Node {
    let scale = 1 / sqrt(Float(128))
    let type: MPSDataType =
      !precision.isDisjoint(with: [.attention32, .explicit32]) ? .float32 : precision.state
    let query = cast(q, type)
    let key = cast(k, type)
    let value = cast(v, type)
    let bias = mask.map { cast($0, type) }
    let a: Node
    if precision.contains(.explicit32) {
      let scores = g.matrixMultiplication(
        primary: query, secondary: perm(key, [0, 1, 3, 2]), name: nil)
      let scaled = mul(scores, scalar(Double(scale)))
      let probabilities = g.softMax(
        with: bias.map { add(scaled, $0) } ?? scaled, axis: 3, name: nil)
      a = g.matrixMultiplication(primary: probabilities, secondary: value, name: nil)
    } else {
      a = g.scaledDotProductAttention(
        query: query, key: key, value: value, mask: bias, scale: scale, name: nil)
    }
    return shape(perm(cast(a), [0, 2, 1, 3]), [n, h * 128])
  }
  func qwenAttention(_ a: Node?) throws -> Node {
    let mask = input("mask", [1, 1, 512, 512])
    let c = input("cos", [512, 64], precision.rotary)
    let s = input("sin", [512, 64], precision.rotary)
    func project(_ key: String, _ count: Int) throws -> Node {
      let projection =
        try a.map { try linear($0, "self_attn." + key + "_proj") }
        ?? input(key, [512, count * 128])
      let t = heads(projection, 512, count)
      if key == "v" { return t }
      let z = try rms(t, "self_attn." + key + "_norm", head: true)
      func work(_ t: Node) -> Node { precision.contains(.rope32) ? cast(t, .float32) : t }
      let l = slice(work(z), 3, 0, 64)
      let r = slice(work(z), 3, 64, 64)
      return cast(
        cat([sub(mul(l, work(c)), mul(r, work(s))), add(mul(r, work(c)), mul(l, work(s)))], 3),
        precision.rotary)
    }
    func expand(_ t: Node) -> Node {
      let repeated = g.broadcast(shape(t, [8, 1, 512, 128]), shape: [8, 4, 512, 128], name: nil)
      return shape(repeated, [1, 32, 512, 128])
    }
    return try attend(
      project("q", 32), expand(project("k", 8)), expand(project("v", 8)), 512, 32, mask: mask)
  }
  func qwen() throws -> [Node] {
    let x = input("x", [512, 2560], precision.stream)
    let attention = try qwenAttention(rms(x, "input_layernorm"))
    let y = try residual(x, linear(attention, "self_attn.o_proj"))
    let f = try rms(y, "post_attention_layernorm")
    let ff = try mul(silu(linear(f, "mlp.gate_proj")), linear(f, "mlp.up_proj"))
    return try [residual(y, linear(ff, "mlp.down_proj"))]
  }
  func start(_ n: Int, fpLatent: Bool = false) throws -> [Node] {
    let embed = "time_guidance_embed.timestep_embedder."
    let t = try silu(
      linear(
        silu(linear(input("time", [1, 256], precision.state), embed + "linear_1", small: true)),
        embed + "linear_2", small: true))
    let mods = try [
      "double_stream_modulation_img", "double_stream_modulation_txt", "single_stream_modulation",
      "norm_out",
    ].map { try linear(t, $0 + ".linear", small: true, result: precision.mods) }
    let x = try cat(
      [
        linear(input("text", [512, 7680]), "context_embedder", small: true),
        linear(
          input("latent", [n, 128], fpLatent ? .float32 : .bFloat16), "x_embedder", small: true),
      ], 0)
    return [cast(x, precision.stream), shape(cat(mods, 1), [17, 3072])]
  }
  func modulation(_ i: Int) -> Node { slice(input("mods", [17, 3072], precision.mods), 0, i, 1) }
  func modulate(_ a: Node, _ start: Int, final: Bool = false) -> Node {
    let x = cast(
      normalized(a, axes: [1], center: true),
      precision.contains(.arithmetic32) ? .float32 : precision.mods)
    let scale = add(arithmetic(modulation(start + (final ? 0 : 1))), scalar(1, x.dataType))
    return cast(add(mul(x, scale), arithmetic(modulation(start + (final ? 1 : 0)))))
  }
  func rotate(_ x: Node, _ n: Int) -> Node {
    let c = input("cos", [n, 64, 1], .float32)
    let s = input("sin", [n, 64, 1], .float32)
    let pair = shape(x, [1, 24, n, 64, 2])
    let l = cast(slice(pair, 4, 0, 1), .float32)
    let r = cast(slice(pair, 4, 1, 1), .float32)
    return shape(
      cat(
        [
          cast(sub(mul(l, c), mul(r, s)), precision.rotary),
          cast(add(mul(r, c), mul(l, s)), precision.rotary),
        ], 4), [1, 24, n, 128])
  }
  func dual(_ n: Int) throws -> [Node] {
    let x = input("x", [n, 3072], precision.stream)
    let streams = [slice(x, 0, 0, 512), slice(x, 0, 512, n - 512)]
    let mod = [modulate(streams[0], 6), modulate(streams[1], 0)]
    func project(_ key: String) throws -> Node {
      let parts = try (0...1).map { i in
        let projection = i == 0 ? "add_" + key + "_proj" : "to_" + key
        let h = try heads(linear(mod[i], "attn." + projection), i == 0 ? 512 : n - 512, 24)
        return try key == "v"
          ? h : rms(h, "attn.norm_" + (i == 0 ? "added_" : "") + key, head: true)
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
    let x = input("x", [n, 3072], precision.stream)
    let z = try linear(modulate(x, 12), "to_qkv_mlp_proj")
    return try [residual(x, linear(jointFeatures(z, n), "to_out"), modulation(14))]
  }
  func jointFeatures(_ z: Node, _ n: Int) throws -> Node {
    func head(_ i: Int) -> Node { heads(slice(z, 1, i * 3072, 3072), n, 24) }
    let a = try attend(
      rotate(rms(head(0), "norm_q", head: true), n), rotate(rms(head(1), "norm_k", head: true), n),
      head(2), n, 24)
    let f = mul(silu(slice(z, 1, 9216, 9216)), slice(z, 1, 18432, 9216))
    return cat([a, f], 1)
  }
  func last(_ n: Int) throws -> [Node] {
    let img = slice(input("x", [n + 512, 3072], precision.stream), 0, 512, n)
    return try [linear(modulate(img, 15, final: true), "proj_out", small: true)]
  }
}
