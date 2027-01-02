import Foundation
import ResutMetal

struct StageReferences: Decodable {
  struct Recording: Decodable {
    let bytes: Int, sha256: String, rust_0_5_1: [String: Double]

    func read(_ url: URL) throws -> [Float] {
      let file = try IsolatedFile(url, expectedSize: bytes, buffered: true)
      let data = try file.read(0, bytes)
      guard digest(data) == sha256 else { throw Failure("wrong digest for " + url.lastPathComponent) }
      return try floats(data, "F32")
    }
  }

  let model: String, revision_format: Int, capture_sha256: [String: String]
  let cases: [String: [String: [String: Recording]]]

  static let metrics = ["mean_absolute", "rmse", "cosine_distance"]
  static func passes(_ actual: [String: Double], _ limits: [String: Double]) -> Bool {
    metrics.allSatisfy { key in
      guard let a = actual[key], let b = limits[key] else { return false }
      return a.isFinite && b.isFinite && a >= 0 && a <= b
    }
  }

  static func load(_ fixtures: Fixtures) throws -> Self {
    let url = fixtureRoot.appendingPathComponent("flux2-klein-4b-stages.json")
    let table = try JSONDecoder().decode(Self.self, from: uniqueJSON(Data(contentsOf: url)))
    guard table.model == "flux2-klein-4b", table.revision_format == 1,
      table.capture_sha256 == fixtures.cases.mapValues(\.reference_tensor_file_sha256),
      Set(table.cases.keys) == Set(fixtures.cases.keys), fixtures.teacher_forced.count == 8
    else { throw Failure("inconsistent isolated references") }
    for (name, stages) in table.cases {
      guard Set(stages.keys) == Set(fixtures.teacher_forced.keys) else {
        throw Failure("incomplete stages: " + name)
      }
      for (key, recordings) in stages {
        guard let meta = fixtures.cases[name]?.stages[key], fixtures.teacher_forced[key]?.expected == key,
          Set(recordings.keys) == ["mlx32", "swift32"]
        else { throw Failure("invalid isolated stage: " + key) }
        let count = try Spec(dtype: "F32", shape: meta.shape).byteCount()
        for r in recordings.values {
          guard r.bytes == count, r.sha256.utf8.count == 64, r.sha256.allSatisfy(\.isHexDigit),
            Set(r.rust_0_5_1.keys) == Set(metrics), r.rust_0_5_1.values.allSatisfy({ $0.isFinite && $0 >= 0 })
          else { throw Failure("invalid isolated reference: \(name)/\(key)") }
        }
      }
    }
    return table
  }
}

func verifyIsolated(_ snapshot: Snapshot, _ root: URL, _ name: String, _ folder: URL) throws {
  let fixtures = try Fixtures.load()
  let table = try StageReferences.load(fixtures)
  guard let f = fixtures.cases[name], let stages = table.cases[name] else { throw Failure("unknown case") }
  let ref = try References(root, f)
  let g = try Geometry(f.inputs.width, f.inputs.height)
  let pipeline = try Pipeline(snapshot, g)
  let schedule = try Schedule(g, f.steps)
  let dir = folder.appendingPathComponent(name)
  var failed = [String]()
  for key in stages.keys.sorted() {
    var row: [String: Any] = ["case": name, "mode": "isolated", "stage": key]
    var pass = true
    do {
      guard let teacher = fixtures.teacher_forced[key], let meta = f.stages[key],
        let axis = meta.channel_axis, let recordings = stages[key]
      else { throw Failure("missing stage metadata") }
      let output = try pipeline.isolated(teacher, ref, schedule)
      try checkObservation(key, output.shape, output.type, meta, bundle: snapshot.catalog.bundle)
      var values = try floats(output.data(), output.type == .float32 ? "F32" : "BF16")
      if key == "vae_decode" {
        let plane = g.width * g.height
        values = values.indices.map { values[($0 % plane) * 3 + $0 / plane] }
      }
      for (kind, recording) in recordings {
        let target = try recording.read(dir.appendingPathComponent("\(key)-\(kind).f32"))
        let d = try metrics(values, target, shape: meta.shape, axis: axis, floor: 1e-12, mean: true)
        let ok = StageReferences.passes(d, recording.rust_0_5_1)
        row[kind] = [
          "distance_to_fp32": d, "rust_0_5_1": recording.rust_0_5_1, "pass": ok,
        ] as [String: Any]
        pass = pass && ok
      }
    } catch {
      row["error"] = String(describing: error)
      pass = false
    }
    row["pass"] = pass
    try emit(row)
    if !pass { failed.append(key) }
  }
  if !failed.isEmpty { throw Failure("failed isolated stages: " + failed.joined(separator: ", ")) }
}

private extension Pipeline {
  func isolated(_ teacher: Fixtures.Teacher, _ ref: References, _ schedule: Schedule) throws -> Tensor {
    let g = geometry
    func input(_ arg: String) throws -> Data {
      guard let key = teacher.inputs[arg] else { throw Failure("missing input " + arg) }
      return try ref.data(key)
    }
    func sample(_ arg: String) throws -> Tensor {
      try gpu.tensor([g.n, 128], .float32, bytes(floats(input(arg), "BF16")))
    }
    switch teacher.expected {
    case "text_encoder":
      func integers(_ arg: String) throws -> [Int64] {
        try input(arg).withUnsafeBytes { Array($0.bindMemory(to: Int64.self)) }
      }
      return try text(Tokens(ids: integers("input_ids"), mask: integers("attention_mask")))
    case "vae_decode":
      // The recording is already unpacked and normalized, in NCHW order.
      let plane = g.n * 4
      let data = try input("latent")
      guard data.count == plane * 32 * 2 else { throw Failure("invalid VAE input") }
      let nhwc = data.withUnsafeBytes { raw in
        let a = raw.bindMemory(to: UInt16.self)
        return a.indices.map { a[($0 % 32) * plane + $0 / 32] }
      }
      let latent = try gpu.tensor([1, g.h * 2, g.w * 2, 32], .bFloat16, bytes(nhwc))
      return try decode(latent, packed: false)
    case let key where key.hasPrefix("denoiser_"):
      let time = try input("model_time")
      guard time.count == 2, try input("img_ids") == bytes(g.image),
        try input("txt_ids") == bytes(g.text) else { throw Failure("wrong time or rotary positions") }
      // The recording stores model time in [0, 1]. Scale it after widening.
      let modelTime = time.withUnsafeBytes { wide($0.loadUnaligned(as: UInt16.self)) }
      return try denoise(
        gpu.tensor([g.n, 128], .bFloat16, input("hidden_states")),
        gpu.tensor([512, 7680], .bFloat16, input("encoder_hidden_states")),
        schedule, isolatedTime: 1000 * modelTime).0
    case let key where key.hasPrefix("scheduler_"):
      guard let i = teacher.step_index, schedule.times.indices.contains(i),
        try input("timesteps") == bytes(schedule.times), try input("sigmas") == bytes(schedule.sigmas),
        try input("time") == bytes([schedule.times[i]]) else { throw Failure("wrong schedule") }
      let x = try sample("sample")
      let v = try sample("velocity")
      let y = try gpu.tensor(x.shape, .float32)
      _ = try gpu.submit { try euler($0, x, v, y, schedule, i) }
      return y
    default: throw Failure("unknown isolated stage")
    }
  }
}
