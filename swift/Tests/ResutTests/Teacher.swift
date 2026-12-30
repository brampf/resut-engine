import Foundation
import MetalPerformanceShadersGraph
import Testing

@testable import ResutMetal
@testable import ResutModels

// Test-only arithmetic witness. Use the same topology, widen mapped coefficients
// at the feed and suppress all activation rounding, including stage outputs.
private final class WideGraph: Graph {
  override func input(_ name: String, _ shape: [Int], _ type: MPSDataType = .bFloat16) -> Node {
    super.input(name, shape, .float32)
  }
  override func weight(_ name: String) throws -> Node {
    guard let shape = shapes[name] else { throw Failure("missing weight " + name) }
    return super.cast(super.input(name, shape, .bFloat16), .float32)
  }
  override func cast(_ a: Node, _ dst: MPSDataType = .bFloat16) -> Node {
    super.cast(a, .float32)
  }
  func activate(_ shape: [Int]) throws -> Node {
    let c = shape[3]
    let grouped = self.shape(input("x", shape), [shape[1], shape[2], 32, c / 32])
    let z = self.shape(normalized(grouped, axes: [0, 1, 3], center: true), shape)
    return try silu(add(mul(z, weight("weight")), weight("bias")))
  }
  func spatialOutput(_ image: [Int]) throws -> Node {
    let qkv = try spatial(image)
    let n = image[1] * image[2]
    let a = g.scaledDotProductAttention(
      query: qkv[0], key: qkv[1], value: qkv[2], scale: 1 / sqrt(Float(512)), name: nil)
    let out = try linear(shape(a, [n, 512]), "to_out.0", bias: true)
    return add(input("x", image), shape(out, image))
  }
}

@Test func teacherGraphTypes() throws {
  let snapshot = try Snapshot(URL(fileURLWithPath: "."))
  func graph(_ prefix: String) -> WideGraph {
    var shapes = [String: [Int]]()
    for file in snapshot.roles.values {
      for (key, spec) in file where key.hasPrefix(prefix) {
        shapes[String(key.dropFirst(prefix.count))] = spec.shape
      }
    }
    return WideGraph(shapes)
  }
  let text = graph("model.layers.0.")
  let start = graph("")
  let results = try [
    text.qwen(), start.start(256), graph("transformer_blocks.0.").dual(768),
    graph("single_transformer_blocks.0.attn.").joint(768), graph("").last(256),
    [graph("decoder.mid_block.attentions.0.").spatialOutput([1, 32, 32, 512])],
    [graph("decoder.conv_norm_out.").activate([1, 256, 256, 128])],
    graph("decoder.conv_out.").convolution([1, 256, 256, 128], 3, false),
  ]
  #expect(results.flatMap { $0 }.allSatisfy { $0.dataType == .float32 })
  #expect(text.feeds["mask"]?.dataType == .float32)
  #expect(text.feeds["self_attn.q_proj.weight"]?.dataType == .bFloat16)
  #expect(start.feeds["latent"]?.dataType == .float32)
  #expect(start.feeds["time"]?.dataType == .float32)
}

// Deliberately synchronize per block to bound FP32 temporaries.
private final class Witness {
  let gpu: Runtime, w: Weights
  var blocks = [String: Block]()
  init(_ p: Pipeline, _ component: String) throws {
    gpu = p.gpu
    w = try p.prepare(component)
  }
  func run(
    _ id: String, _ prefix: String, _ args: [String: Tensor], _ build: (WideGraph) throws -> [Node]
  ) throws -> [Tensor] {
    try autoreleasepool {
      let block: Block
      if let saved = blocks[id] {
        block = saved
      } else {
        var shapes = [String: [Int]]()
        for (key, t) in w.tensors where key.hasPrefix(prefix) {
          shapes[String(key.dropFirst(prefix.count))] = t.shape
        }
        let g = WideGraph(shapes)
        let targets = try build(g)
        block = try Block(gpu, g.g, g.feeds, targets)
        blocks[id] = block
      }
      let out = try block.results.map { try gpu.tensor($0, .float32) }
      _ = try gpu.submit { cb in try block.encode(cb, args, out) { try self.w.get(prefix + $0) } }
      return out
    }
  }
  func promote(_ t: Tensor) throws -> Tensor {
    try gpu.tensor(t.shape, .float32, bytes(floats(t.data(), "BF16")))
  }
  func text(_ tokens: Tokens) throws -> Tensor {
    let (c, s) = phases((0..<512).map(Int64.init), half: 64, base: 1e6, reciprocal: true)
    let mask: [Float] = (0..<512 * 512).map {
      $0 % 512 <= $0 / 512 && tokens.mask[$0 % 512] == 1 ? 0 : -.infinity
    }
    var args = try [
      "mask": gpu.tensor([1, 1, 512, 512], .float32, bytes(mask)),
      "cos": gpu.tensor([512, 64], .float32, bytes(c)),
      "sin": gpu.tensor([512, 64], .float32, bytes(s)),
    ]
    let ids = try gpu.tensor([512], .uInt32, bytes(tokens.ids.map(UInt32.init)))
    var x = try gpu.tensor([512, 2560], .float32)
    _ = try gpu.submit {
      try gpu.dispatch(
        $0, "embedding32", [w.get("model.embed_tokens.weight"), ids, x], [2560], count: x.count)
    }
    var taps = [String: Tensor]()
    for i in 0..<27 {
      args["x"] = x
      x = try run("text", "model.layers.\(i).", args) { try $0.qwen() }[0]
      if i % 9 == 8 { taps["tap\(i/9)"] = x }
    }
    return try run("join", "", taps) { g in
      [g.cat((0..<3).map { g.input("tap\($0)", [512, 2560]) }, 1)]
    }[0]
  }
  func predict(_ p: Pipeline, _ input: Pipeline.Prediction) throws -> Tensor {
    let n = p.geometry.n
    let time = wide(input.time) * 1000
    let angles = (0..<128).map { time * powf(10000, -Float($0) / 128) }
    let features = angles.map { cosf($0) } + angles.map { sinf($0) }
    let start = try run(
      "start", "",
      [
        "latent": promote(input.latent), "text": promote(input.text),
        "time": gpu.tensor([1, 256], .float32, bytes(features)),
      ]
    ) { try $0.start(n) }
    let (c, s) = try p.rotary(text: false)
    var x = start[0]
    for i in 0..<25 {
      let args = ["x": x, "mods": start[1], "cos": c, "sin": s]
      if i < 5 {
        x = try run("dual", "transformer_blocks.\(i).", args) { try $0.dual(n + 512) }[0]
      } else {
        x = try run("joint", "single_transformer_blocks.\(i-5).attn.", args) {
          try $0.joint(n + 512)
        }[0]
      }
    }
    return try run("last", "", ["x": x, "mods": start[1]]) { try $0.last(n) }[0]
  }
  func decode(_ latent: Tensor) throws -> Tensor {
    func conv(_ x: Tensor, _ key: String, up: Bool = false) throws -> Tensor {
      let filter = try w.get(key + ".weight").shape
      return try run("conv\(x.shape)\(filter)\(up)", key + ".", ["x": x]) {
        try $0.convolution(x.shape, filter[2], up)
      }[0]
    }
    func norm(_ x: Tensor, _ key: String) throws -> Tensor {
      try run("norm\(x.shape)", key + ".", ["x": x]) { [try $0.activate(x.shape)] }[0]
    }
    func residual(_ x: Tensor, _ key: String) throws -> Tensor {
      var y = try conv(norm(x, key + ".norm1"), key + ".conv1")
      y = try conv(norm(y, key + ".norm2"), key + ".conv2")
      let skip = try x.shape == y.shape ? x : conv(x, key + ".conv_shortcut")
      return try run("add\(y.shape)", "", ["x": skip, "y": y]) { g in
        [g.add(g.input("x", y.shape), g.input("y", y.shape))]
      }[0]
    }
    var x = try conv(conv(promote(latent), "post_quant_conv"), "decoder.conv_in")
    x = try residual(x, "decoder.mid_block.resnets.0")
    x = try run("spatial", "decoder.mid_block.attentions.0.", ["x": x]) {
      [try $0.spatialOutput(x.shape)]
    }[0]
    x = try residual(x, "decoder.mid_block.resnets.1")
    for level in 0..<4 {
      let prefix = "decoder.up_blocks.\(level)."
      for i in 0..<3 { x = try residual(x, prefix + "resnets.\(i)") }
      if level < 3 { x = try conv(x, prefix + "upsamplers.0.conv", up: true) }
    }
    return try conv(norm(x, "decoder.conv_norm_out"), "decoder.conv_out")
  }
}

private let env = ProcessInfo.processInfo.environment
@Test(.enabled(if: env["RESUT_GPU_TESTS"] == "1" && env["RESUT_TEACHER_STAGE"] != nil))
func teacherEvidence() throws {
  let name = try #require(env["RESUT_TEACHER_CASE"])
  let stage = try #require(env["RESUT_TEACHER_STAGE"])
  let fixtures = try Fixtures.load()
  let f = try #require(fixtures.cases[name])
  let spec = try #require(fixtures.teacher_forced[stage])
  let meta = try #require(f.stages[stage])
  let axis = try #require(meta.channel_axis)
  let root = URL(fileURLWithPath: try #require(env["RESUT_REFERENCE"]))
  let ref = try References(root, f)
  let snapshot = try Snapshot(URL(fileURLWithPath: try #require(env["RESUT_SNAPSHOT"])))
  let geo = try Geometry(f.inputs.width, f.inputs.height)
  let p = try Pipeline(snapshot, geo)
  func input(_ key: String) throws -> Data {
    try ref.data(#require(spec.inputs[key]))
  }
  let core: Tensor
  let fp: Tensor
  switch stage {
  case "text_encoder":
    func ints(_ key: String) throws -> [Int64] {
      try input(key).withUnsafeBytes { Array($0.bindMemory(to: Int64.self)) }
    }
    let tokens = try Tokens(ids: ints("input_ids"), mask: ints("attention_mask"))
    core = try p.text(tokens)
    fp = try Witness(p, "text_encoder").text(tokens)
  case "vae_decode":
    let data = try input("latent")
    let plane = geo.n * 4
    try #require(data.count == plane * 32 * 2)
    let nhwc = data.withUnsafeBytes { raw -> [UInt16] in
      let a = raw.bindMemory(to: UInt16.self)
      return a.indices.map { a[($0 % 32) * plane + $0 / 32] }
    }
    let latent = try p.gpu.tensor([1, geo.h * 2, geo.w * 2, 32], .bFloat16, bytes(nhwc))
    core = try p.decode(latent, packed: false)
    fp = try Witness(p, "vae").decode(latent)
  default:
    let i = try #require(Int(stage.suffix(2)))
    let time = try input("model_time")
    guard try input("img_ids") == bytes(geo.image), try input("txt_ids") == bytes(geo.text),
      time.count == 2
    else { throw Failure("invalid teacher positions or time") }
    let forced = try Pipeline.Prediction(
      latent: p.gpu.tensor([geo.n, 128], .bFloat16, input("hidden_states")),
      text: p.gpu.tensor([512, 7680], .bFloat16, input("encoder_hidden_states")),
      time: time.withUnsafeBytes { $0.loadUnaligned(as: UInt16.self) })
    let outputs = try p.denoise(
      forced.latent, forced.text, Schedule(geo, f.steps), forced: [i: forced], trajectory: false
    ).1
    core = try #require(outputs["teacher." + stage])
    fp = try Witness(p, "transformer").predict(p, forced)
  }
  try checkObservation(stage, core.shape, core.type, meta)
  try #require(fp.shape == core.shape && fp.type == .float32)
  func read(_ t: Tensor) throws -> [Float] {
    let a = try floats(t.data(), t.type == .float32 ? "F32" : "BF16")
    return stage == "vae_decode" ? nchw(a) : a
  }
  let dir = URL(fileURLWithPath: "build/teacher/\(name)/\(stage)")
  func dump(_ key: String) throws -> [Float] {
    let data = try Data(contentsOf: dir.appendingPathComponent(key + ".f32"))
    let record = try JSONDecoder().decode(
      [String: String].self, from: Data(contentsOf: dir.appendingPathComponent(key + ".json")))
    let manifest = try Data(contentsOf: URL(fileURLWithPath: Snapshot.manifest))
    let run = try #require(env["RESUT_TEACHER_RUN"])
    guard !run.isEmpty, data.count == fp.length,
      record == [
        "case": name, "stage": stage, "mode": key, "capture": f.reference_tensor_file_sha256,
        "snapshot": digest(manifest), "run": run, "data": digest(data),
      ]
    else { throw Failure("stale or invalid teacher dump " + key) }
    return try floats(data, "F32")
  }
  let bars = try Bars()
  func distance(_ a: [Float], _ b: [Float]) throws -> [String: Double] {
    try metrics(a, b, shape: meta.shape, axis: axis, floor: bars.floor)
  }
  let swift32 = try read(fp)
  let mlx32 = try dump("mlx32")
  let reference = try floats(ref.data(stage), "BF16")
  let rust = try dump("rust")
  let swift = try read(core)
  let candidates = ["reference": reference, "rust": rust, "swift": swift]
  let report: [String: Any] = try [
    "case": name, "stage": stage, "capture_sha256": f.reference_tensor_file_sha256,
    "swift32": candidates.mapValues { try distance($0, swift32) },
    "mlx32": candidates.mapValues { try distance($0, mlx32) },
    "swift32_vs_mlx32": distance(swift32, mlx32),
    "teacher": ["rust": distance(rust, reference), "swift": distance(swift, reference)],
    "bar": #require(bars.values["teacher_forced.flux2-klein-4b." + stage]),
  ]
  try JSONSerialization.data(withJSONObject: report, options: .sortedKeys).write(
    to: dir.appendingPathComponent("metrics.json"), options: .atomic)
}
