import Foundation
import MetalPerformanceShadersGraph
import ResutMetal

enum Coverage {
  static let exact: Set<String> = [
    "image_positions", "text_positions", "sigmas", "timesteps", "initial_noise", "model_time_00",
    "model_time_02", "model_time_03", "token_ids", "attention_mask",
  ]
  static let teacher: Set<String> = [
    "text_encoder", "denoiser_00", "denoiser_02", "denoiser_03", "scheduler_00", "scheduler_02",
    "scheduler_03", "vae_decode",
  ]
  static let zTeacher: Set<String> = [
    "text_encoder", "vae_decode", "denoiser_00", "denoiser_04", "denoiser_07", "denoiser_08",
    "scheduler_00", "scheduler_04", "scheduler_07", "scheduler_08",
  ]
  static let zExact: Set<String> = [
    "velocity_00", "vae_input", "sigmas", "timesteps", "token_ids", "attention_mask",
    "initial_noise", "model_time_00", "model_time_04", "model_time_07", "model_time_08",
  ]
  static let trajectory = teacher.union(["final_image"])
}

// Historical SW4b Rust control, informational only. Its inputs are the pinned G3a cases.
func rustTrajectory() throws -> [String: Distances] {
  try JSONDecoder().decode(
    [String: Distances].self,
    from: Data(
      contentsOf:
        URL(fileURLWithPath: "docs/validation/SW4-rust-trajectory.json")))
}

func checkObservation(
  _ stage: String, _ shape: [Int], _ type: MPSDataType, _ meta: Fixtures.Meta?, z: Bool = false
)
  throws
{
  if z && stage != "vae_decode" && stage != "final_image" {
    let scheduler = stage.hasPrefix("scheduler_")
    guard let meta, shape == meta.shape, type == (scheduler ? .float32 : .bFloat16),
      meta.dtype == (scheduler ? "float32" : "bfloat16")
    else { throw Failure("invalid observed " + stage) }
    return
  }
  guard let meta, type == .bFloat16 else { throw Failure("wrong observed dtype for " + stage) }
  let actual: [Int]
  if stage == "vae_decode" || stage == "final_image" {
    guard shape.count == 4, shape[0] == 1, shape[3] == 3 else { throw Failure("expected NHWC RGB") }
    actual = stage == "vae_decode" ? [1, 3, shape[1], shape[2]] : shape
  } else {
    actual = [1] + shape
  }
  // pixels() promotes the raw BF16 decoder output to FP32 NHWC.
  guard meta.shape == actual, meta.dtype == (stage == "final_image" ? "float32" : "bfloat16")
  else { throw Failure("wrong observed contract for " + stage) }
}

func emit(_ fields: [String: Any]) throws {
  let data = try JSONSerialization.data(withJSONObject: fields, options: .sortedKeys)
  FileHandle.standardOutput.write(data + Data([10]))
}

func verify(snapshot: Snapshot, root: URL, name: String, stage: String?)
  throws
{
  if snapshot.catalog.bundle.flux3 {
    guard stage == "exact" else { throw Failure("FLUX 3 supports exact verification only") }
    return try fluxExact(snapshot, root, name)
  }
  if snapshot.qwen { return try qVerify(snapshot, root, name, stage) }
  let z = snapshot.z
  let model = snapshot.catalog.bundle.pipeline
  let fixtures = try Fixtures.load(model)
  let bars = try Bars(model)
  let stages = z ? Coverage.zTeacher : Coverage.teacher
  guard ["pear", "boat", "pitcher"].contains(name), let f = fixtures.cases[name] else {
    throw Failure("expected pear, boat or pitcher")
  }
  let g = try Geometry(f.inputs.width, f.inputs.height)
  let schedule = try Schedule(g, f.steps, z: z)
  let tokenizer = try snapshot.tokenizer()
  var exact = try f.exact(tokenizer)
  func selected(_ group: String, _ key: String) -> Bool {
    stage == nil || stage == group || stage == key || stage == group + "." + key
  }
  var failures = [String]()
  var expected = Set<String>()
  for (mode, keys) in [
    ("exact", z ? Coverage.zExact : Coverage.exact), ("teacher", stages),
    ("trajectory", stages.union(["final_image"]).subtracting(["denoiser_08"])),
  ] {
    for key in keys where selected(mode, key) { expected.insert(mode + "." + key) }
  }
  guard !expected.isEmpty else { throw Failure("unknown verification stage") }
  var checked = Set<String>()
  var external: References?
  if z && expected.contains(where: { $0.hasPrefix("exact.") }) {
    let files = try References(root, f)
    external = files
    let x = try floats(files.data("scheduler_08"), "F32")
    let latent = x.map { bf(rounded(rounded($0) / 0.3611) + rounded(0.1159)) }
    let raw = try floats(files.data("denoiser_00"), "BF16")
    exact["velocity_00"] = (bytes(raw.map { -$0 }), g.sample, "float32")
    exact["vae_input"] = (bytes(latent), g.sample, "bfloat16")
    let noise = try files.data("initial_noise")
    guard try noise == files.data("initial_noise", witness: true),
      exact["initial_noise"]?.0 == nil || exact["initial_noise"]?.0 == noise
    else { throw Failure("reference noise mismatch") }
    exact["initial_noise"] = (noise, g.sample, "float32")
  }
  if exact["initial_noise"] == nil && expected.contains("exact.initial_noise") {
    let files = try References(root, f)
    let noise = try files.data("initial_noise")
    guard
      try floats(noise, z ? "F32" : "BF16")
        == floats(files.data("initial_noise", witness: true), "F32")
    else { throw Failure("reference noise mismatch") }
    exact["initial_noise"] = z ? (noise, g.sample, "float32") : (noise, [1, g.n, 128], "bfloat16")
    external = files
  }
  func report(_ mode: String, _ key: String, _ body: () throws -> ([String: Any], Bool)) throws {
    guard checked.insert(mode + "." + key).inserted else {
      throw Failure("duplicate verification result")
    }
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
    try emit(row)
  }
  func finish() throws {
    guard checked == expected else {
      throw Failure(
        "incomplete coverage: "
          + checked.symmetricDifference(expected).sorted().joined(separator: ", "))
    }
    if !failures.isEmpty { throw Failure("failed: " + failures.joined(separator: ", ")) }
  }
  for key in exact.keys.sorted() where selected("exact", key) {
    try report("exact", key) {
      guard let (data, shape, type) = exact[key], let meta = f.stages[key],
        let expected = meta.sha256
      else { throw Failure("missing exact stage") }
      if z, let external, try external.data(key) != data {
        throw Failure("external capture differs for " + key)
      }
      let hash = digest(data)
      return (
        ["value": hash, "bar": expected, "shape": shape, "dtype": type],
        hash == expected && shape == meta.shape && type == meta.dtype
      )
    }
  }
  let prefix = model + "." + name + "."
  let trajectory = bars.values.keys.filter { $0.hasPrefix(prefix) }.map {
    String($0.dropFirst(prefix.count))
  }.filter { $0 != "denoiser_08" && selected("trajectory", $0) }
  let teacher = fixtures.teacher_forced.keys.filter { selected("teacher", $0) }.sorted()
  if trajectory.isEmpty && teacher.isEmpty {
    try finish()
    return
  }
  let ref = try external ?? References(root, f)
  let noiseData = try ref.data("initial_noise")
  guard digest(noiseData) == f.stages["initial_noise"]?.sha256,
    name == "pitcher" || noiseData == exact["initial_noise"]?.0,
    try floats(noiseData, z ? "F32" : "BF16")
      == floats(ref.data("initial_noise", witness: true), "F32")
  else { throw Failure("reference noise mismatch") }
  let build = Result { try TeacherBuild.checked() }
  let control = Result {
    try Control(
      model: model, pin: snapshot.catalog.bundle.pin, name: name,
      capture: f.reference_tensor_file_sha256,
      fixture: digest(Data(contentsOf: fixtureRoot.appendingPathComponent(model + ".json"))),
      build: build.get())
  }
  let pipeline = try Pipeline(snapshot, g)
  let gpu = pipeline.gpu
  let noise = try gpu.tensor(z ? g.sample : [g.n, 128], z ? .float32 : .bFloat16, noiseData)
  func compare(_ mode: String, _ key: String, _ make: () throws -> [Float]) throws {
    try report(mode, key) {
      let forced = mode == "teacher"
      let group = forced ? "teacher_forced." + model + "." + key : prefix + key
      guard let bar = bars.values[group], let meta = f.stages[key], let axis = meta.channel_axis
      else { throw Failure("missing frozen metrics") }
      let target =
        try floats(
          ref.data(key, witness: !forced && !z),
          (forced || z) && meta.dtype == "bfloat16" ? "BF16" : "F32")
      let observed = try make()
      let value = try metrics(observed, target, shape: meta.shape, axis: axis, floor: bars.floor)
      if forced {
        // Zero bars have no finite ratio for a nonzero error.
        var ratios = [String: Any]()
        for (k, limit) in bar {
          guard let v = value[k] else { throw Failure("missing teacher metric") }
          ratios[k] = limit > 0 ? v / limit : (v == 0 ? 0 as Any : NSNull())
        }
        let legacy: [String: Any] = ["value": value, "bar": bar, "ratio": ratios]
        do {
          let result = try TeacherEvidence(name, key, f, build: build.get()).evaluate(
            observed, target, meta, bars.floor)
          return (legacy.merging(result.fields) { _, new in new }, result.pass)
        } catch {
          return (legacy.merging(["error": String(describing: error)]) { _, new in new }, false)
        }
      }
      let pass = value.allSatisfy { k, v in bar[k].map { v <= $0 } ?? false }
      var fields: [String: Any] = ["value": value, "bar": bar]
      do {
        let witness = try floats(ref.data(key, witness: true), "F32")
        func distance(_ values: [Float]) throws -> Distances {
          try metrics(values, witness, shape: meta.shape, axis: axis, floor: bars.floor, mean: true)
        }
        let swift = try distance(observed)
        let rust = try distance(control.get().read("trajectory", key, "rust", count: witness.count))
        let better = try teacherPass(swift, rust)
        fields["distance_to_fp32"] = try [
          "swift": swift, "rust": rust,
          "bf16": distance(floats(ref.data(key), meta.dtype == "float32" ? "F32" : "BF16")),
        ]
        fields["within_limits"] = pass
        fields["within_rust"] = better
        return (fields, z ? better : pass)
      } catch {
        fields["error"] = String(describing: error)
        return (fields, false)
      }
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
  func output(_ x: Tensor, _ key: String) throws -> [Float] {
    try checkObservation(key, x.shape, x.type, f.stages[key], z: z)
    return try floats(x.data(), x.type == .float32 ? "F32" : "BF16")
  }
  let tokens = tokenizer.encode(f.inputs.prompt)
  var zForced = [Int: Pipeline.ZInput]()
  var forced = [Int: Pipeline.Prediction]()
  for key in teacher where key.hasPrefix("denoiser_") {
    if z {
      guard let i = Int(key.suffix(2)), let shape = f.stages["text_encoder"]?.shape else {
        throw Failure("invalid stage")
      }
      zForced[i] = try Pipeline.ZInput(
        latent: tensor(key, "hidden_states", g.frame),
        text: tensor(key, "encoder_hidden_states", shape),
        time: floats(input(key, "model_time"), "F32")[0])
      continue
    }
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
  for key in teacher where key.hasPrefix("scheduler_") {
    try compare("teacher", key) {
      guard let step = fixtures.teacher_forced[key]?.step_index, step >= 0, step < f.steps,
        try input(key, "timesteps") == bytes(schedule.times),
        try input(key, "sigmas") == bytes(schedule.sigmas),
        try input(key, "time") == bytes([schedule.times[step]])
      else { throw Failure("wrong teacher schedule") }
      let x = try gpu.tensor(
        z ? g.sample : [g.n, 128], z ? .float32 : .bFloat16, input(key, "sample"))
      let v = try gpu.tensor(x.shape, x.type, input(key, "velocity"))
      let y = try gpu.tensor(x.shape, x.type)
      _ = try gpu.submit {
        try gpu.dispatch(
          $0, z ? "euler32" : "euler", [x, v, y],
          [(schedule.sigmas[step + 1] - schedule.sigmas[step]).bitPattern],
          count: y.count)
      }
      return try output(y, key)
    }
  }

  var text: Tensor?
  if teacher.contains("text_encoder") {
    try compare("teacher", "text_encoder") {
      let ids = try input("text_encoder", "input_ids").withUnsafeBytes {
        Array($0.bindMemory(to: Int64.self))
      }
      let mask =
        try z
        ? input("text_encoder", "attention_mask").map(Int64.init)
        : input("text_encoder", "attention_mask").withUnsafeBytes {
          Array($0.bindMemory(to: Int64.self))
        }
      let result = try pipeline.text(Tokens(ids: ids, mask: mask))
      if ids == tokens.ids && mask == tokens.mask { text = result }
      return try output(result, "text_encoder")
    }
  }
  if !trajectory.isEmpty && text == nil { text = try pipeline.text(tokens) }
  if trajectory.contains("text_encoder"), let text {
    try compare("trajectory", "text_encoder") { try output(text, "text_encoder") }
  }
  let run = trajectory.contains { $0 != "text_encoder" }
  if run || !forced.isEmpty || !zForced.isEmpty {
    guard let conditioning = text ?? forced.values.first?.text ?? zForced.values.first?.text else {
      throw Failure("missing conditioning")
    }
    let (latent, outputs) = try pipeline.denoise(
      noise, conditioning, schedule, capture: run, forced: forced, zForced: zForced, trajectory: run
    )
    for key in teacher where key.hasPrefix("denoiser_") {
      try compare("teacher", key) {
        guard let t = outputs["teacher." + key] else { throw Failure("missing prediction") }
        return try output(t, key)
      }
    }
    if run {
      for key in trajectory.sorted()
      where key.hasPrefix("denoiser_") || key.hasPrefix("scheduler_") {
        try compare("trajectory", key) {
          guard let t = outputs[key] else { throw Failure("missing trajectory") }
          return try output(t, key)
        }
      }
      if trajectory.contains("vae_decode") || trajectory.contains("final_image") {
        let rgb = Result { try pipeline.decode(latent, packed: true) }
        if trajectory.contains("vae_decode") {
          try compare("trajectory", "vae_decode") { try nchw(output(rgb.get(), "vae_decode")) }
        }
        if trajectory.contains("final_image") {
          try compare("trajectory", "final_image") { try pixels(output(rgb.get(), "final_image")) }
        }
      }
    }
  }
  if teacher.contains("vae_decode") {
    try compare("teacher", "vae_decode") {
      let d = try input("vae_decode", "latent")
      let plane = g.n * 4
      let channels = z ? 16 : 32
      guard d.count == plane * channels * 2 else { throw Failure("invalid VAE input") }
      let nhwc = d.withUnsafeBytes { raw -> [UInt16] in
        let a = raw.bindMemory(to: UInt16.self)
        return a.indices.map { a[($0 % channels) * plane + $0 / channels] }
      }
      let t = try gpu.tensor([1, g.h * 2, g.w * 2, channels], .bFloat16, bytes(nhwc))
      return try nchw(output(pipeline.decode(t, packed: false), "vae_decode"))
    }
  }
  try finish()
}
