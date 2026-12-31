import Foundation
import MetalPerformanceShadersGraph
import ResutEngine
import Testing

@testable import ResutMetal
@testable import ResutModels

// Only this test builds alternative arithmetic graphs.
private final class SweepGraph: Graph {
  var options = Set<String>()
  override func input(_ name: String, _ shape: [Int], _ type: MPSDataType = .bFloat16) -> Node {
    let v = super.input(
      name, shape, name == "latent" && options.contains("solver") ? .float32 : type)
    if options.contains("textQK") && (name == "sin" || name == "cos") { return cast(v, .float32) }
    return v
  }
  override func rms(_ x: Node, _ name: String) throws -> Node {
    if options.contains("textQK"), name.hasPrefix("self_attn.") {
      return try mul(
        normalized(x, axes: [-1], center: false), cast(weight(name + ".weight"), .float32))
    }
    return try super.rms(x, name)
  }
  override func rotate(_ x: Node, _ n: Int, _ heads: Int) -> Node {
    super.rotate(options.contains("qk") ? x : cast(x), n, heads)
  }
  override func prediction(_ x: Node) -> Node {
    options.contains("final") ? x : super.prediction(x)
  }
  override func residual(_ x: Node, _ update: Node, _ gate: Node? = nil) -> Node {
    let y = super.residual(x, update, gate)
    return options.contains("text16") && shapes["input_layernorm.weight"] != nil
      ? cast(cast(y), .float32) : y
  }
  override func affine(_ x: Node, _ key: String) throws -> Node {
    let time = key.hasPrefix("t_embedder") && options.contains("time16")
    let cap = key.hasPrefix("cap_embedder") && options.contains("caption16")
    let y = try super.affine(time || cap ? cast(x) : x, key)
    return time || cap ? cast(cast(y), .float32) : y
  }
  override func attend(_ q: Node, _ k: Node, _ v: Node, _ n: Int, _ h: Int, mask: Node? = nil)
    -> Node
  {
    if options.contains(h == 30 ? "attention" : "textAttention") {
      return super.attend(
        cast(q, .float32), cast(k, .float32), cast(v, .float32), n, h,
        mask: mask.map { cast($0, .float32) })
    }
    return super.attend(q, k, v, n, h, mask: mask)
  }
  override func linear(_ x: Node, _ key: String, bias: Bool = false) throws -> Node {
    if options.contains("qkProduct") && ["attention.to_q", "attention.to_k"].contains(key) {
      return try project32(x, key)
    }
    if options.contains("textProduct") && shapes["input_layernorm.weight"] != nil {
      return try cast(project32(x, key))
    }
    return try super.linear(x, key, bias: bias)
  }
}

@Test func sweepTypes() throws {
  let catalog = try Catalog(.z)
  let geo = try Geometry(256, 256)
  func graph(_ prefix: String) -> SweepGraph {
    var shapes = [String: [Int]]()
    for file in catalog.roles.values {
      for (k, v) in file where k.hasPrefix(prefix) && catalog.active.contains(k) {
        shapes[String(k.dropFirst(prefix.count))] = v.shape
      }
    }
    let g = SweepGraph(shapes)
    g.options = [
      "solver", "attention", "qk", "qkProduct", "time16", "caption16", "final", "text16",
      "textProduct", "textAttention", "textQK",
    ]
    return g
  }
  let start = graph("")
  _ = try start.zStart(geo, 23)
  #expect(start.feeds["latent"]?.dataType == .float32)
  #expect(try graph("layers.0.").zLayer(288, true).first?.dataType == .float32)
  #expect(try graph("").zLast(geo).first?.dataType == .float32)
  _ = try graph("model.layers.0.").qwen()
}

private func correlation(_ a: [Float], _ b: [Float], _ origin: [Float]) -> Double? {
  var x = 0.0
  var y = 0.0
  var xx = 0.0
  var yy = 0.0
  var xy = 0.0
  for i in a.indices {
    let u = Double(a[i]) - Double(origin[i])
    let v = Double(b[i]) - Double(origin[i])
    x += u
    y += v
    xx += u * u
    yy += v * v
    xy += u * v
  }
  let n = Double(a.count)
  let r = (xy - x * y / n) / sqrt((xx - x * x / n) * (yy - y * y / n))
  return r.isFinite ? r : nil
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["RESUT_SWEEP"] != nil))
func zSweep() throws {
  let env = ProcessInfo.processInfo.environment
  let name = try #require(env["RESUT_TEACHER_CASE"])
  let f = try #require(Fixtures.load("z-image-turbo").cases[name])
  let ref = try References(URL(fileURLWithPath: try #require(env["RESUT_REFERENCE"])), f)
  let bars = try Bars(f.pipeline)
  let geo = try Geometry(f.inputs.width, f.inputs.height)
  let schedule = try Schedule(geo, f.steps, z: true)
  let root = URL(fileURLWithPath: "build/sw4/control/" + name)
  let mode = try #require(env["RESUT_TEACHER_STAGE"])
  let dir = root.appendingPathComponent(mode)
  let snapshot = try Snapshot(URL(fileURLWithPath: try #require(snapshotPath)))
  try #require(snapshot.z)
  let tokens = try snapshot.tokenizer().encode(f.inputs.prompt)
  let model = try ResidentModel(snapshot)
  try model.prepare("transformer").wait()
  let gpu = model.gpu
  let initial = try gpu.tensor(geo.sample, .float32, ref.data("initial_noise"))
  func read(_ t: Tensor) throws -> [Float] {
    try floats(t.data(), t.type == .float32 ? "F32" : "BF16")
  }
  let variants = try #require(env["RESUT_SWEEP"]).split(separator: ",").map(String.init)
  for variant in variants {
    try autoreleasepool {
      let flags = Set(variant.components(separatedBy: "+"))
      let p = Pipeline(model, geo)
      p.graphFactory = {
        let g = SweepGraph($0)
        g.options = flags
        return g
      }
      p.wideZ = flags.contains("final")
      let text = try p.text(tokens)
      var outputs = ["text_encoder": try read(text)]
      var sample = initial
      var solverMS = 0.0
      for i in 0..<(mode == "step" ? 1 : 8) {
        let frame =
          try flags.contains("solver")
          ? Tensor(sample.buffer, geo.frame, .float32) : gpu.tensor(geo.frame)
        if frame.type == .bFloat16 {
          solverMS += try gpuMilliseconds(
            gpu.submit { try gpu.dispatch($0, "narrow", [sample, frame], [0], count: frame.count) })
        }
        let input = Pipeline.ZInput(
          latent: frame, text: text, time: (1000 - schedule.times[i]) / 1000)
        let result = try p.denoise(sample, text, schedule, zForced: [i: input], trajectory: false)
        let key = String(format: "_%02d", i)
        let raw = try #require(result.1["teacher.denoiser" + key])
        let dst = try gpu.tensor(geo.sample, .float32)
        let d = schedule.sigmas[i + 1] - schedule.sigmas[i]
        solverMS += try gpuMilliseconds(
          gpu.submit { cb in
            try gpu.dispatch(
              cb, p.wideZ ? "euler32" : "zStep", [sample, raw, dst],
              [(p.wideZ ? -d : d).bitPattern], count: dst.count)
          })
        sample = dst
        if [0, 4, 7].contains(i) {
          outputs["denoiser" + key] = try read(raw)
          outputs["scheduler" + key] = try read(dst)
        }
      }
      if mode == "full" {
        outputs["scheduler_08"] = outputs["scheduler_07"]
        let rgb = try read(p.decode(sample, packed: true))
        outputs["vae_decode"] = nchw(rgb)
        outputs["final_image"] = pixels(rgb)
      }
      var rows = [String: Any]()
      var score = 0.0
      var worst = 0.0
      for (key, x) in outputs {
        try autoreleasepool {
          let meta = try #require(f.stages[key])
          let axis = try #require(meta.channel_axis)
          let bar = try #require(bars.values[f.pipeline + "." + name + "." + key])
          let w = try floats(ref.data(key, witness: true), "F32")
          let b = try floats(ref.data(key), meta.dtype == "float32" ? "F32" : "BF16")
          func distance(_ a: [Float], _ y: [Float]) throws -> Distances {
            try metrics(a, y, shape: meta.shape, axis: axis, floor: bars.floor, mean: true)
          }
          let swift = try distance(x, w)
          let old = try distance(x, b)
          var ratios = Distances()
          for (metric, limit) in bar {
            let ratio = try #require(old[metric]) / limit
            ratios[metric] = ratio
            worst = max(worst, ratio)
          }
          score += log(max(1e-30, try #require(swift["cosine_distance"])))
          var row: [String: Any] = try [
            "swift": swift, "bf16": distance(b, w), "bar_ratios": ratios, "vs_bf16": old,
          ]
          row["error_correlation"] = correlation(x, b, w)
          if mode == "full" {
            func control(_ kind: String) throws -> [Float] {
              let data = try Data(contentsOf: root.appendingPathComponent(kind + "/" + key))
              try #require(data.count == x.count * 4)
              return try floats(data, "F32")
            }
            let rust = try control("rust")
            let rounded = try control("rounded")
            let original = try control("original")
            row["rust"] = try distance(rust, w)
            row["local_fp32"] = try distance(original, w)
            row["rounded_fp32"] = try distance(rounded, w)
            row["weight_only"] = try distance(rounded, original)
            row["swift_arithmetic"] = try distance(x, rounded)
            row["rust_arithmetic"] = try distance(rust, rounded)
            row["bf16_arithmetic"] = try distance(b, rounded)
            row["arithmetic_correlation"] = correlation(x, b, rounded)
          }
          rows[key] = row
        }
      }
      var record = try memory(gpu.device)
      record["variant"] = variant
      record["case"] = name
      record["stages"] = rows
      record["solver_gpu_ms"] = solverMS
      #if Telemetry
        record["max_sampled_metal_bytes"] = p.maxMetal
        record["gpu_ms"] =
          solverMS + p.timings.filter { $0.key.hasSuffix("_gpu_ms") }.values.reduce(0, +)
        record["times"] = p.timings
      #endif
      record["worst_ratio"] = worst
      record["fp32_cosine_geomean"] = exp(score / Double(rows.count))
      try JSONSerialization.data(withJSONObject: record, options: .sortedKeys).write(
        to: dir.appendingPathComponent(variant + ".json"), options: .atomic)
    }
  }
}

@Test func zTrajectoryControls() throws {
  let controls = try rustTrajectory()
  let stages = Coverage.zTeacher.union(["final_image"]).subtracting(["denoiser_08"])
  let cases = try Fixtures.load("z-image-turbo").cases.keys
  #expect(Set(controls.keys) == Set(cases.flatMap { c in stages.map { c + "." + $0 } }))
  for values in controls.values {
    #expect(Set(values.keys) == Set(metricNames + ["mean_absolute"]))
    #expect(values.values.allSatisfy { $0.isFinite && $0 >= 0 })
  }
}
