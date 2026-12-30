import Foundation
import ResutMetal

func emit(_ fields: [String: Any]) throws {
  let data = try JSONSerialization.data(withJSONObject: fields, options: .sortedKeys)
  FileHandle.standardOutput.write(data + Data([10]))
}

func verify(snapshot: Snapshot, root: URL, name: String, stage: String?, variants: [Variant]? = nil)
  throws
{
  let fixtures = try Fixtures.load()
  let bars = try Bars()
  guard ["pear", "boat", "pitcher"].contains(name), let f = fixtures.cases[name] else {
    throw Failure("expected pear, boat or pitcher")
  }
  let g = try Geometry(f.inputs.width, f.inputs.height)
  let schedule = try Schedule(g, f.steps)
  let tokenizer = try Tokenizer(snapshot.root.appendingPathComponent("tokenizer/tokenizer.json"))
  let exact = try f.exact(tokenizer)
  func selected(_ group: String, _ key: String) -> Bool {
    stage == nil || stage == group || stage == key || stage == group + "." + key
  }
  var result = SweepResult()
  var failures = [String]()
  var checked = 0
  func report(_ mode: String, _ key: String, _ body: () throws -> ([String: Any], Bool)) throws {
    checked += 1
    var row: [String: Any] = ["case": name, "mode": mode, "stage": key]
    do {
      let (fields, pass) = try body()
      row.merge(fields) { _, new in new }
      row["pass"] = pass
      if !pass { failures.append(mode + "." + key) }
    } catch {
      row["pass"] = false
      row["error"] = String(describing: error)
      failures.append(mode + "." + key)
    }
    if variants == nil {
      try emit(row)
    } else if let error = row["error"] as? String {
      throw Failure(error)
    } else if mode == "exact" && row["pass"] as? Bool != true {
      throw Failure("exact mismatch: " + key)
    }
  }
  func finish() throws {
    guard checked > 0 else { throw Failure("unknown verification stage") }
    if !failures.isEmpty { throw Failure("failed: " + failures.joined(separator: ", ")) }
  }
  for key in exact.keys.sorted() where selected("exact", key) {
    try report("exact", key) {
      guard let (data, shape, type) = exact[key], let meta = f.stages[key],
        let expected = meta.sha256
      else { throw Failure("missing exact stage") }
      let hash = digest(data)
      return (
        ["value": hash, "bar": expected, "shape": shape, "dtype": type],
        hash == expected && shape == meta.shape && type == meta.dtype
      )
    }
  }
  let prefix = "flux2-klein-4b." + name + "."
  let trajectory = bars.values.keys.filter { $0.hasPrefix(prefix) }.map {
    String($0.dropFirst(prefix.count))
  }.filter { selected("trajectory", $0) }
  let teacher = fixtures.teacher_forced.keys.filter { selected("teacher", $0) }.sorted()
  if trajectory.isEmpty && teacher.isEmpty {
    try finish()
    return
  }
  let ref = try References(root, f)
  let noiseData = try ref.data("initial_noise")
  guard digest(noiseData) == f.stages["initial_noise"]?.sha256,
    name == "pitcher" || noiseData == exact["initial_noise"]?.0,
    try floats(noiseData, "BF16") == floats(ref.data("initial_noise", witness: true), "F32")
  else { throw Failure("reference noise mismatch") }
  let pipeline = try Pipeline(snapshot, g)
  pipeline.roundStageOutputs = true
  let gpu = pipeline.gpu
  let noise = try gpu.tensor([g.n, 128], .bFloat16, noiseData)
  var diagnostic = SweepResult()
  var diagnosticBars = [String: [String: Double]]()
  var targets = [String: [Float]]()
  func compare(_ mode: String, _ key: String, _ make: () throws -> [Float]) throws {
    try report(mode, key) {
      let forced = mode == "teacher"
      let group = forced ? "teacher_forced.flux2-klein-4b." + key : prefix + key
      guard let bar = bars.values[group], let meta = f.stages[key], let axis = meta.channel_axis
      else { throw Failure("missing frozen metrics") }
      let target =
        try targets[group] ?? floats(ref.data(key, witness: !forced), forced ? "BF16" : "F32")
      if variants != nil { targets[group] = target }
      let value = try metrics(make(), target, shape: meta.shape, axis: axis, floor: bars.floor)
      if variants != nil {
        try result.record(mode, key, value, bar)
        if name == "pitcher" && !forced {
          if diagnosticBars[key] == nil {
            let captured = try floats(ref.data(key), meta.dtype == "float32" ? "F32" : "BF16")
            diagnosticBars[key] = try metrics(
              captured, target, shape: meta.shape, axis: axis, floor: bars.floor
            ).mapValues { $0 * 1.25 }
          }
          guard let limits = diagnosticBars[key], limits.values.allSatisfy({ $0 > 0 }) else {
            throw Failure("undefined diagnostic baseline for " + key)
          }
          try diagnostic.record(mode, key, value, limits)
        }
      }
      let pass = value.allSatisfy { k, v in bar[k].map { v <= $0 } ?? false }
      return (["value": value, "bar": bar], pass)
    }
  }
  func input(_ key: String, _ arg: String) throws -> Data {
    guard let spec = fixtures.teacher_forced[key], spec.expected == key,
      let stage = spec.inputs[arg]
    else { throw Failure("missing teacher input \(arg)") }
    return try ref.data(stage)
  }
  func tensor(_ key: String, _ arg: String, _ shape: [Int]) throws -> Tensor {
    try gpu.tensor(shape, .bFloat16, input(key, arg))
  }
  func output(_ x: Tensor) throws -> [Float] {
    try floats(x.data(), x.type == .float32 ? "F32" : "BF16")
  }
  let tokens = tokenizer.encode(f.inputs.prompt)
  var forced = [Int: Pipeline.Prediction]()
  for key in teacher where key.hasPrefix("denoiser_") {
    guard let i = Int(key.suffix(2)), schedule.times.indices.contains(i),
      try input(key, "img_ids") == bytes(g.image), try input(key, "txt_ids") == bytes(g.text)
    else { throw Failure("wrong rotary positions") }
    let time = try input(key, "model_time")
    guard time.count == 2 else { throw Failure("invalid model time") }
    forced[i] = try Pipeline.Prediction(
      latent: tensor(key, "hidden_states", [g.n, 128]),
      text: tensor(key, "encoder_hidden_states", [512, 7680]),
      time: time.withUnsafeBytes { $0.loadUnaligned(as: UInt16.self) })
  }
  var teacherCache = [Set<Precision>: [String: Tensor]]()
  func evaluate(_ variant: Variant) throws {
    result = SweepResult()
    let solver = variant.denoiser.contains(.solver32)
    for key in teacher where key.hasPrefix("scheduler_") {
      try compare("teacher", key) {
        guard let step = fixtures.teacher_forced[key]?.step_index, step >= 0, step < f.steps,
          try input(key, "timesteps") == bytes(schedule.times),
          try input(key, "sigmas") == bytes(schedule.sigmas),
          try input(key, "time") == bytes([schedule.times[step]])
        else { throw Failure("wrong teacher schedule") }
        let x = try tensor(key, "sample", [g.n, 128])
        let v = try tensor(key, "velocity", [g.n, 128])
        let y = try gpu.tensor(x.shape, solver ? .float32 : .bFloat16)
        let sample = try solver ? gpu.tensor(x.shape, .float32) : x
        _ = try gpu.submit {
          if solver { try gpu.dispatch($0, "widenSample", [x, sample], [0], count: x.count) }
          try gpu.dispatch(
            $0, solver ? "euler32" : "euler", [sample, v, y],
            [(schedule.sigmas[step + 1] - schedule.sigmas[step]).bitPattern],
            count: y.count)
        }
        return try output(y)
      }
    }

    diagnostic = SweepResult()
    pipeline.timings = [:]
    pipeline.precision = variant.text
    var text: Tensor?
    if teacher.contains("text_encoder") {
      try compare("teacher", "text_encoder") {
        let ids = try input("text_encoder", "input_ids").withUnsafeBytes {
          Array($0.bindMemory(to: Int64.self))
        }
        let mask = try input("text_encoder", "attention_mask").withUnsafeBytes {
          Array($0.bindMemory(to: Int64.self))
        }
        let result = try pipeline.text(Tokens(ids: ids, mask: mask))
        if ids == tokens.ids && mask == tokens.mask { text = result }
        return try output(result)
      }
    }
    if !trajectory.isEmpty && text == nil { text = try pipeline.text(tokens) }
    if trajectory.contains("text_encoder"), let text {
      try compare("trajectory", "text_encoder") { try output(text) }
    }
    pipeline.precision = variant.denoiser
    let run = trajectory.contains { $0 != "text_encoder" }
    if run || !forced.isEmpty {
      guard let conditioning = text ?? forced.values.first?.text else {
        throw Failure("missing conditioning")
      }
      let teacherMode = variant.denoiser.subtracting([.solver32])
      if !forced.isEmpty && teacherCache[teacherMode] == nil {
        let (_, observations) = try pipeline.denoise(
          noise, conditioning, schedule, forced: forced, trajectory: false)
        teacherCache[teacherMode] = observations
        pipeline.timings["teacher_denoiser_gpu_ms"] = pipeline.timings.removeValue(
          forKey: "denoiser_gpu_ms")
        pipeline.timings["teacher_denoiser_wall_ms"] = pipeline.timings.removeValue(
          forKey: "denoiser_wall_ms")
      }
      let predictions = teacherCache[teacherMode] ?? [:]
      for key in teacher where key.hasPrefix("denoiser_") {
        try compare("teacher", key) {
          guard let t = predictions["teacher." + key] else { throw Failure("missing prediction") }
          return try output(t)
        }
      }
      if run {
        let (latent, outputs) = try pipeline.denoise(noise, conditioning, schedule, capture: true)
        pipeline.precision = []
        for key in trajectory.sorted()
        where key.hasPrefix("denoiser_") || key.hasPrefix("scheduler_") {
          try compare("trajectory", key) {
            guard let t = outputs[key] else { throw Failure("missing trajectory") }
            return try output(t)
          }
        }
        if trajectory.contains("vae_decode") || trajectory.contains("final_image") {
          let rgb = Result { try output(pipeline.decode(latent, packed: true)) }
          if trajectory.contains("vae_decode") {
            try compare("trajectory", "vae_decode") { try nchw(rgb.get()) }
          }
          if trajectory.contains("final_image") {
            try compare("trajectory", "final_image") { try pixels(rgb.get()) }
          }
        }
      }
    }
    pipeline.precision = []
    if teacher.contains("vae_decode") {
      let saved = pipeline.timings
      try compare("teacher", "vae_decode") {
        let d = try input("vae_decode", "latent")
        let plane = g.n * 4
        guard d.count == plane * 32 * 2 else { throw Failure("invalid VAE input") }
        let nhwc = d.withUnsafeBytes { raw -> [UInt16] in
          let a = raw.bindMemory(to: UInt16.self)
          return a.indices.map { a[($0 % 32) * plane + $0 / 32] }
        }
        let t = try gpu.tensor([1, g.h * 2, g.w * 2, 32], .bFloat16, bytes(nhwc))
        return try nchw(output(pipeline.decode(t, packed: false)))
      }
      pipeline.timings = saved
    }
  }
  if let variants {
    var errors = 0
    for v in variants {
      do {
        try autoreleasepool {
          try evaluate(v)
          guard result.trajectory.count == trajectory.count, result.teacher.count == teacher.count
          else { throw Failure("missing sweep stage") }
          var row = result.fields(v, name, pipeline.timings)
          if name == "pitcher" { row["diagnostic_1_25x_capture"] = diagnostic.summary }
          try emit(row)
        }
      } catch {
        errors += 1
        try emit([
          "case": name, "variant": v.name, "error": String(describing: error), "pass": false,
        ])
      }
    }
    if errors > 0 { throw Failure("incomplete sweep") }
  } else {
    try evaluate(Variant(name: "baseline"))
    try finish()
  }
}
