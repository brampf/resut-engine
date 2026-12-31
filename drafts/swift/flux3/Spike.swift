import Foundation
import MetalPerformanceShadersGraph
import ResutMetal
import Testing

@testable import ResutModels

private let env = ProcessInfo.processInfo.environment
private let d = 3072

// One fixed sequence of graph/compute boundaries across all variants.
private struct Layer {
  let gpu: Runtime, n: Int, variant: String, kernel: MTLComputePipelineState?
  var work = [(Submission, String) throws -> Void]()
  var products = [String: Block]()

  init(_ gpu: Runtime, _ variant: String, _ n: Int) throws {
    self.gpu = gpu
    self.n = n
    self.variant = variant
    if ["strict", "relaxed"].contains(variant) {
      let lib = try gpu.device.makeLibrary(URL: URL(fileURLWithPath: "build/swift/flux3.metallib"))
      kernel = try gpu.device.makeComputePipelineState(
        function: #require(lib.makeFunction(name: variant)))
    } else {
      kernel = nil
    }
  }
  mutating func graph(_ g: Graph, _ args: [String: Tensor], _ outputs: [Node], _ w: Weights) throws
    -> [Tensor]
  {
    let b = try Block(gpu, g.g, g.feeds, outputs)
    let dest = try outputs.map { try gpu.tensor(#require($0.shape).map(\.intValue), .float32) }
    work.append { cb, key in try b.encode(cb, args, dest) { try w.get(key + $0) } }
    return dest
  }
  mutating func project(_ x: Tensor, _ name: String, _ width: Int, _ w: Weights) throws -> Tensor {
    let k = x.shape[1]
    let m = n
    let y = try gpu.tensor([n, width], .float32)
    let key = name + ".weight"
    if let kernel {
      work.append { cb, prefix in
        let b = try w.get(prefix + key)
        guard b.shape == [width, k], let e = cb.makeComputeCommandEncoder() else {
          throw Failure("invalid MPP projection")
        }
        e.setComputePipelineState(kernel)
        for (i, t) in [x, b, y].enumerated() { e.setBuffer(t.buffer, offset: t.offset, index: i) }
        var p = SIMD3<UInt32>(UInt32(m), UInt32(width), UInt32(k))
        e.setBytes(&p, length: 16, index: 3)
        e.dispatchThreadgroups(
          .init(width: (width + 63) / 64, height: (m + 63) / 64, depth: 1),
          threadsPerThreadgroup: .init(width: 64, height: 1, depth: 1))
        e.endEncoding()
      }
    } else {
      let full = variant == "fp32" || variant == (name.hasPrefix("ff") ? "ff32" : "attention32")
      let id = "\(k)-\(width)-\(full)"
      if products[id] == nil {
        let g = Graph(["b.weight": [width, k]])
        let a = g.input("x", [m, k], .float32)
        let z = try full ? g.project32(a, "b") : g.cast(g.linear(g.cast(a), "b"), .float32)
        products[id] = try Block(gpu, g.g, g.feeds, [z])
      }
      let b = try #require(products[id])
      work.append { cb, prefix in try b.encode(cb, ["x": x], [y]) { _ in try w.get(prefix + key) } }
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
    let z = try graph(a, args, [join(a, modulated)], w)[0]
    let q = try project(z, "attn.to_q", d, w)
    let k = try project(z, "attn.to_k", d, w)
    let v = try project(z, "attn.to_v", d, w)
    let ff = try project(z, "ff.linear_in", 6 * d, w)
    let g = Graph(["attn.norm_q.weight": [128], "attn.norm_k.weight": [128]])
    let axes = [n, 64, 1]
    let angles = coords.flatMap { p in (0..<16).map { p * powf(10000, -Float($0) / 16) } }
    let c = g.input("cos", axes, .float32)
    let s = g.input("sin", axes, .float32)
    let dtype: MPSDataType = ["w", "ff32"].contains(variant) ? .bFloat16 : .float32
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
    let h = try g.g.scaledDotProductAttention(
      query: rope("q"), key: rope("k"), value: g.cast(heads("v"), dtype), mask: nil,
      scale: 1 / sqrt(Float(128)), name: nil)
    let context = g.shape(g.perm(g.cast(h, .float32), [0, 2, 1, 3]), [n, d])
    let f = g.input("f", [n, 6 * d], .float32)
    let left = g.slice(f, 1, 0, 3 * d)
    let hidden = g.mul(g.mul(left, g.g.sigmoid(with: left, name: nil)), g.slice(f, 1, 3 * d, 3 * d))
    let mid = try graph(
      g,
      [
        "q": q, "k": k, "v": v, "f": ff, "cos": gpu.tensor(axes, .float32, bytes(angles.map(cosf))),
        "sin": gpu.tensor(axes, .float32, bytes(angles.map(sinf))),
      ], [context, hidden], w)
    args["attn"] = try project(mid[0], "attn.to_out.0", d, w)
    args["ff"] = try project(mid[1], "ff.linear_out", d, w)
    let b = Graph([:])
    let sum = b.add(b.input("attn", [n, d], .float32), b.input("ff", [n, d], .float32))
    let delta = ranges.enumerated().map { i, r in
      b.mul(part(b, sum, r), b.slice(b.input("m\(i)", [1, 3 * d], .float32), 1, 2 * d, d))
    }
    return try graph(b, args, [b.add(b.input("x", [n, d], .float32), join(b, delta))], w)[0]
  }
  func run(_ prefix: String) throws -> Double {
    try gpuMilliseconds(gpu.submit { cb in for op in work { try op(cb, prefix) } })
  }
}

@Test(.enabled(if: env["RESUT_GPU_TESTS"] == "1" && env["RESUT_TEACHER_MODEL"] == "flux3-image-klein"))
func fluxBlock() throws {
  let name = try #require(env["RESUT_TEACHER_CASE"])
  let mode = try #require(env["RESUT_SWEEP"])
  let ref = try fluxReferences(URL(fileURLWithPath: #require(env["RESUT_REFERENCE"])), name)
  let sample = try #require(FluxFixtures.load().cases[name])
  let g = try Geometry(sample.inputs.width, sample.inputs.height)
  let snapshot = try Snapshot(URL(fileURLWithPath: #require(env["RESUT_SNAPSHOT"])))
  guard snapshot.catalog.bundle.flux3, g.n == 4096 else {
    throw Failure("expected pinned FLUX 3 and 1024²")
  }
  let model = try ResidentModel(snapshot)
  let gpu = model.gpu
  let w = try model.prepare("transformer")
  model.readAhead.finish()
  let shapes = w.tensors.mapValues(\.shape)
  func capture(_ key: String) throws -> Data { try ref.data(key + "_00", witness: true) }
  func start(text: Bool) throws -> (Tensor, Tensor, Tensor) {
    var initLayer = try Layer(gpu, "fp32", 1)
    let stream = text ? "txt" : "image"
    let a = Graph(shapes)
    var args = [String: Tensor]()
    func embed(_ key: String, _ time: Float) throws -> Node {
      let angles = (0..<128).map { time * 1000 * expf(-logf(10000) * Float($0) / 128) }
      args[key] = try gpu.tensor([1, 256], .float32, bytes(angles.map(cosf) + angles.map(sinf)))
      let v = try a.project32(a.input(key, [1, 256], .float32), key + ".linear_1")
      return try a.project32(a.mul(v, a.g.sigmoid(with: v, name: nil)), key + ".linear_2")
    }
    let times = FluxSchedule().model
    let e = try a.add(
      embed("timestep_embedder", text ? 0 : times[0]), embed("target_timestep_embedder", times[1]))
    let act = a.mul(e, a.g.sigmoid(with: e, name: nil))
    let mods = try ["early", "single"].map {
      try a.project32(act, $0 + "_stream_modulations." + stream + ".linear")
    }
    let shape = text ? [sample.token_ids.count, 20480] : [g.n, 128]
    args["x"] = try gpu.tensor(
      shape, .float32,
      capture(text ? "denoiser_input_encoder_hidden_states" : "denoiser_input_hidden_states"))
    let x = try a.project32(
      a.input("x", shape, .float32), text ? "context_embedder" : "x_embedders.image")
    let out = try initLayer.graph(a, args, [x] + mods, w)
    _ = try initLayer.run("")
    return (out[0], out[1], out[2])
  }

  func evaluate(
    _ x: Tensor, _ mods: [Tensor], _ split: Int, _ coords: [Float], _ prefix: String, _ timed: Bool
  ) throws -> Tensor {
    var exact = try Layer(gpu, "strict", x.shape[0])
    let ref = try exact.build(w, x, mods, split, coords)
    _ = try exact.run(prefix + "0.")
    if timed {
      let baseline = gpu.device.currentAllocatedSize
      var candidate = try Layer(gpu, mode, x.shape[0])
      let y = try candidate.build(w, x, mods, split, coords)
      _ = try candidate.run(prefix + "0.")
      let times = try (0..<3).map { _ in try candidate.run(prefix + "0.") }
      var row = try memory(gpu.device)
      row["candidate_metal_delta_bytes"] = gpu.device.currentAllocatedSize - baseline
      row["gpu_ms"] = times.sorted()[1]
      row["variant"] = mode
      row["case"] = name
      row["layer"] = prefix + "0"
      row["mapped_bytes"] = model.mappedBytes
      row["error"] = try metrics(
        floats(y.data(), "F32"), floats(ref.data(), "F32"), shape: x.shape, axis: 1, floor: 1e-12,
        mean: true)
      try emit(row)
    }
    if split == 0 {
      for i in 1..<5 {
        memcpy(x.pointer, ref.pointer, x.length)
        _ = try exact.run(prefix + "\(i).")
      }
    }
    return ref
  }
  let image = try start(text: false)
  let text = try start(text: true)
  let ip = try floats(capture("denoiser_input_img_ids"), "F32")
  let tp = try floats(capture("denoiser_input_txt_ids"), "F32")
  let i = try evaluate(image.0, [image.1], 0, ip, "mode_blocks.image.", true)
  let t = try evaluate(text.0, [text.1], 0, tp, "txt_mode_blocks.", false)
  let joint = try gpu.tensor([t.shape[0] + g.n, d], .float32, t.data() + i.data())
  _ = try evaluate(
    joint, [text.2, image.2], t.shape[0], tp + ip, "single_transformer_blocks.", true)
}
