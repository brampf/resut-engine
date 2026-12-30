import Foundation
import MetalPerformanceShadersGraph
import Testing

import struct ResutEngine.Catalog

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
    let w = super.input(name, shape, .bFloat16)
    return super.cast(w, .float32)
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
  let snapshot = try Catalog()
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
    try w.wait()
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
  func text(_ tokens: Tokens, z: Bool = false) throws -> Tensor {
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
    for i in 0..<(z ? 35 : 27) {
      args["x"] = x
      x = try run("text", "model.layers.\(i).", args) { try $0.qwen() }[0]
      if i % 9 == 8 { taps["tap\(i/9)"] = x }
    }
    if z {
      let count = tokens.mask.prefix(while: { $0 == 1 }).count
      return try Tensor(x.buffer, [count, 2560], .float32)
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
    var x = try conv(
      latent.shape[3] == 16 ? promote(latent) : conv(promote(latent), "post_quant_conv"),
      "decoder.conv_in")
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
  let fixtures = try Fixtures.load(env["RESUT_TEACHER_MODEL"] ?? "flux2-klein-4b")
  let f = try #require(fixtures.cases[name])
  let z = f.z
  let spec = try #require(fixtures.teacher_forced[stage])
  let meta = try #require(f.stages[stage])
  let root = URL(fileURLWithPath: try #require(env["RESUT_REFERENCE"]))
  let ref = try References(root, f)
  let snapshot = try Snapshot(URL(fileURLWithPath: try #require(env["RESUT_SNAPSHOT"])))
  try #require(snapshot.z == z)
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
    let tokens = try Tokens(
      ids: ints("input_ids"),
      mask: z ? input("attention_mask").map(Int64.init) : ints("attention_mask"))
    core = try p.text(tokens)
    fp = try Witness(p, "text_encoder").text(tokens, z: z)
  case let key where key.hasPrefix("scheduler_"):
    let i = try #require(spec.step_index)
    let schedule = try Schedule(geo, f.steps, z: z)
    try #require(schedule.times.indices.contains(i))
    try #require(try input("sigmas") == bytes(schedule.sigmas))
    try #require(try input("timesteps") == bytes(schedule.times))
    try #require(try input("time") == bytes([schedule.times[i]]))
    let delta = schedule.sigmas[i + 1] - schedule.sigmas[i]
    let shape = z ? geo.sample : [geo.n, 128]
    let x = try p.gpu.tensor(shape, z ? .float32 : .bFloat16, input("sample"))
    let v = try p.gpu.tensor(shape, z ? .float32 : .bFloat16, input("velocity"))
    core = try p.gpu.tensor(shape, z ? .float32 : .bFloat16)
    _ = try p.gpu.submit {
      try p.gpu.dispatch(
        $0, z ? "euler32" : "euler", [x, v, core], [delta.bitPattern], count: core.count)
    }
    let sample = try floats(x.data(), z ? "F32" : "BF16")
    let velocity = try floats(v.data(), z ? "F32" : "BF16")
    let result = zip(sample, velocity).map { $0 + $1 * delta }
    fp = try p.gpu.tensor(shape, .float32, bytes(result))
  case "vae_decode":
    let data = try input("latent")
    let plane = geo.n * 4
    let channels = z ? 16 : 32
    try #require(data.count == plane * channels * 2)
    let nhwc = data.withUnsafeBytes { raw -> [UInt16] in
      let a = raw.bindMemory(to: UInt16.self)
      return a.indices.map { a[($0 % channels) * plane + $0 / channels] }
    }
    let latent = try p.gpu.tensor([1, geo.h * 2, geo.w * 2, channels], .bFloat16, bytes(nhwc))
    core = try p.decode(latent, packed: false)
    fp = try Witness(p, "vae").decode(latent)
  case _ where z:
    let i = try #require(Int(stage.suffix(2)))
    let time = try #require(floats(input("model_time"), "F32").first)
    let shape = try #require(f.stages["text_encoder"]?.shape)
    func predict(_ pipeline: Pipeline, wide: Bool) throws -> Tensor {
      func feed(_ key: String, _ shape: [Int]) throws -> Tensor {
        let data = try input(key)
        return try p.gpu.tensor(
          shape, wide ? .float32 : .bFloat16, wide ? bytes(floats(data, "BF16")) : data)
      }
      let forced = try Pipeline.ZInput(
        latent: feed("hidden_states", geo.frame), text: feed("encoder_hidden_states", shape),
        time: time)
      let outputs = try pipeline.denoise(
        forced.latent, forced.text, Schedule(geo, f.steps, z: true), zForced: [i: forced],
        trajectory: false
      ).1
      return try #require(outputs["teacher." + stage])
    }
    core = try predict(p, wide: false)
    let witness = Pipeline(p.model, geo)
    witness.graphFactory = { WideGraph($0) }
    witness.wideZ = true
    fp = try predict(witness, wide: true)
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
      forced.latent, forced.text, Schedule(geo, f.steps, z: z), forced: [i: forced],
      trajectory: false
    ).1
    core = try #require(outputs["teacher." + stage])
    fp = try Witness(p, "transformer").predict(p, forced)
  }
  try checkObservation(stage, core.shape, core.type, meta, z: z)
  try #require(fp.shape == core.shape && fp.type == .float32)
  func read(_ t: Tensor) throws -> [Float] {
    let a = try floats(t.data(), t.type == .float32 ? "F32" : "BF16")
    return stage == "vae_decode" ? nchw(a) : a
  }
  let build = try TeacherBuild.checked()
  let evidence = try TeacherEvidence(name, stage, f, build: build)
  let run = try #require(env["RESUT_TEACHER_RUN"])
  let data = try bytes(read(fp))
  try data.write(to: evidence.dir.appendingPathComponent("swift32.f32"), options: .atomic)
  try JSONEncoder().encode(evidence.receipt("swift32", data, run)).write(
    to: evidence.dir.appendingPathComponent("swift32.json"), options: .atomic)
  let bars = try Bars(f.pipeline)
  let result = try evidence.evaluate(
    read(core), floats(ref.data(stage), meta.dtype == "float32" ? "F32" : "BF16"), meta, bars.floor,
    run: run)
  var report = result.fields
  report["build"] = build
  report["run"] = run
  report["case"] = name
  report["stage"] = stage
  report["capture_sha256"] = f.reference_tensor_file_sha256
  report["pass"] = result.pass
  let bar = try #require(bars.values["teacher_forced." + f.pipeline + "." + stage])
  report["bar"] = bar
  try JSONSerialization.data(withJSONObject: report, options: .sortedKeys).write(
    to: evidence.dir.appendingPathComponent("metrics.json"), options: .atomic)
  #expect(result.pass)
}

@Test func teacherCriterion() throws {
  let rust = try metrics([1, 2], [2, 4], shape: [1, 2], axis: 1, floor: 1e-8, mean: true)
  #expect(rust["mean_absolute"] == 1.5)
  #expect(try teacherPass(rust, rust))
  for key in [
    "rmse", "mean_absolute", "cosine_distance", "max_absolute",
    "max_channel_relative_l2", "p99_channel_relative_l2",
  ] {
    var swift = rust
    swift[key, default: 0] += 1
    #expect(
      try teacherPass(swift, rust) == !["rmse", "mean_absolute", "cosine_distance"].contains(key))
    swift[key] = .infinity
    #expect(throws: Failure.self) { try teacherPass(swift, rust) }
    swift[key] = nil
    #expect(throws: Failure.self) { try teacherPass(rust, swift) }
  }
}

@Test func teacherEvidenceIntegrity() throws {
  let fm = FileManager.default
  let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  defer { try? fm.removeItem(at: root) }
  let f = try #require(Fixtures.load().cases["pear"])
  let meta = try #require(f.stages["scheduler_00"])
  let manifest = root.appendingPathComponent("teacher/manifest.json")
  try fm.createDirectory(
    at: manifest.deletingLastPathComponent(), withIntermediateDirectories: true)
  for path in TeacherBuild.files.values {
    let file = root.appendingPathComponent(path)
    try fm.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
    try Data(path.utf8).write(to: file)
  }
  func rebuild() throws -> TeacherEvidence {
    try JSONEncoder().encode(TeacherBuild.binaries(root)).write(to: manifest)
    return try TeacherEvidence(
      "pear", "scheduler_00", f, build: TeacherBuild.checked(root), root: root)
  }
  let e = try rebuild()
  try fm.createDirectory(at: e.dir, withIntermediateDirectories: true)
  let run = UUID().uuidString
  let swift = [Float](repeating: 1, count: e.length / 4)
  let rust = [Float](repeating: 2, count: swift.count)
  func write(_ key: String, _ values: [Float], change: String? = nil) throws {
    let data = bytes(values)
    var record = e.receipt(key, data, run)
    if let change { record[change] = UUID().uuidString }
    try data.write(to: e.dir.appendingPathComponent(key + ".f32"))
    try JSONEncoder().encode(record).write(to: e.dir.appendingPathComponent(key + ".json"))
  }
  try write("rust", rust)
  try write("mlx32", swift)
  #expect(throws: (any Error).self) { try e.load() }
  for field in ["snapshot", "capture", "fixture", "run", "data"] {
    try write("swift32", swift, change: field)
    #expect(throws: Failure.self) { try e.load() }
  }
  try write("swift32", [.nan] + swift.dropFirst())
  #expect(throws: Failure.self) { try e.load() }
  try write("swift32", Array(swift.dropLast()))
  #expect(throws: Failure.self) { try e.load() }
  try write("swift32", rust)
  #expect(try !e.evaluate(swift, rust, meta, 1e-8).pass)
  try write("swift32", swift)
  #expect(try e.evaluate(swift, rust, meta, 1e-8).pass)
  try write("mlx32", rust)
  #expect(try !e.evaluate(swift, rust, meta, 1e-8).pass)
  try write("mlx32", swift)
  let binary = try #require(TeacherBuild.files["swift"])
  try Data("new build".utf8).write(to: root.appendingPathComponent(binary))
  #expect(throws: Failure.self) { try TeacherBuild.checked(root) }
  let changed = try rebuild()
  #expect(throws: Failure.self) { try changed.load() }
}

private final class ZGraphCheck: Graph {
  override func rotate(_ x: Node, _ n: Int, _ heads: Int) -> Node {
    #expect(x.dataType == .float32)
    let y = super.rotate(x, n, heads)
    #expect(y.dataType == .bFloat16)
    return y
  }
}

@Test func zImageGraphs() throws {
  let catalog = try Catalog(.z)
  let geo = try Geometry(304, 432)
  #expect(catalog.roles.count == 7)
  #expect(!catalog.used("text_encoder/model-00003-of-00003.safetensors"))
  for wide in [false, true] {
    func graph(_ prefix: String) -> Graph {
      var shapes = [String: [Int]]()
      for file in catalog.roles.values {
        for (k, v) in file where k.hasPrefix(prefix) && catalog.active.contains(k) {
          shapes[String(k.dropFirst(prefix.count))] = v.shape
        }
      }
      let g: Graph = wide ? WideGraph(shapes) : ZGraphCheck(shapes)
      return g
    }
    let start = graph("")
    let outputs = try start.zStart(geo, 23)
    #expect(outputs.map { $0.shape?.map(\.intValue) } == [[544, 3840], [32, 3840], [1, 256]])
    #expect(outputs.allSatisfy { $0.dataType == .float32 })
    #expect(start.feeds["cap_pad_token"]?.dataType == .bFloat16)
    for (name, n) in [("context_refiner", 32), ("noise_refiner", 544), ("layers", 576)] {
      let layer = graph(name + ".0.")
      let state = try layer.zLayer(n, name != "context_refiner")
      #expect(state.first?.shape?.map(\.intValue) == [n, 3840])
      #expect(state.first?.dataType == .float32)
    }
    let final = try graph("").zLast(geo)
    #expect(final.first?.shape?.map(\.intValue) == geo.frame)
    #expect(final.first?.dataType == (wide ? .float32 : .bFloat16))
  }
}

@Test func zImageSchedule() throws {
  let fixture = try Fixtures.load("z-image-turbo")
  #expect(Set(fixture.teacher_forced.keys) == Coverage.zTeacher)
  let bars = try Bars("z-image-turbo")
  #expect(bars.values.count == 43)
  for f in fixture.cases.values {
    let geo = try Geometry(f.inputs.width, f.inputs.height)
    let schedule = try Schedule(geo, f.steps, z: true)
    #expect(schedule.sigmas.suffix(2) == [0, 0])
    for (key, row) in try f.exact(nil) { #expect(digest(row.0) == f.stages[key]?.sha256) }
    let (c, s) = zPhases(geo, 23)
    #expect(c.count == (geo.n + 32) * 64)
    #expect(c[0] == Float(cos(33.0)))
    let angle = Float(33 * pow(256.0, -1.0 / 16))
    #expect(c[1] == cosf(angle) && s[1] == sinf(angle))
    #expect(s[geo.n * 64] == Float(sin(1.0)))
  }
}

@Test func trajectoryEvidenceIntegrity() throws {
  let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: dir) }
  let folder = dir.appendingPathComponent("m/pear")
  try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
  let path = folder.appendingPathComponent("trajectory.text_encoder.rust")
  func read(_ build: String = "current") throws -> [Float] {
    try Control(model: "m", pin: "p", name: "pear", capture: "c", fixture: "f", build: build)
      .read("trajectory", "text_encoder", "rust", count: 2, root: dir)
  }
  #expect(throws: (any Error).self) { try read() }
  func write(_ values: [Float], stage: String = "trajectory.text_encoder.rust") throws {
    let data = bytes(values)
    try data.write(to: path.appendingPathExtension("bin"))
    try JSONEncoder().encode([
      "build": "current", "model": "m", "revision": "p", "case": "pear",
      "stage": stage, "capture": "c", "fixture": "f", "data": digest(data),
    ])
    .write(to: path.appendingPathExtension("json"))
  }
  try write([1, 2])
  #expect(try read() == [1, 2])
  #expect(throws: (any Error).self) { try read("new") }
  try write([1, 2], stage: "text.text_encoder.rust")
  #expect(throws: (any Error).self) { try read() }
  try write([1])
  #expect(throws: (any Error).self) { try read() }
  try write([1, .nan])
  #expect(throws: (any Error).self) { try read() }
}
