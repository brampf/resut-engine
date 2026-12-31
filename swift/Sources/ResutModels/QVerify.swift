import Foundation
import MetalPerformanceShadersGraph
import ResutMetal

struct QFixture: Decodable {
  struct Input: Decodable { let prompt: String, width, height: Int, seed: UInt64 }
  let inputs: Input, initial_noise_sha256, joint_positions_sha256: String
  let token_ids, position_ids, attention_mask: [Int64], retained: Int
  let sigmas, timesteps, model_times_bf16: [Float]
  func check(_ geo: Geometry, _ schedule: Schedule, _ tokens: Tokens) throws {
    let checks = [
      "sigmas": sigmas == schedule.sigmas, "timesteps": timesteps == schedule.times,
      "fp32_times": timesteps.map { Float(Double($0) / 1000).bitPattern }
        == schedule.times.indices.map { schedule.qTime($0).bitPattern },
      "times": model_times_bf16 == schedule.times.indices.map { wide(schedule.modelTime($0)) },
      "positions": position_ids == tokens.ids.indices.map(Int64.init),
      "token_ids": token_ids == tokens.ids, "mask": attention_mask == tokens.mask,
      "retained": try retained == tokens.retained(),
      "joint": digest(bytes(geo.joint(retained))) == joint_positions_sha256,
      "noise": digest(bytes(geo.qNoise(inputs.seed))) == initial_noise_sha256,
    ]
    let bad = checks.filter { !$0.value }.keys.sorted()
    guard bad.isEmpty else { throw Failure("Qwen exact mismatch: " + bad.joined(separator: ",")) }
  }
}
struct QFixtures: Decodable { let cases: [String: QFixture] }

// Only the isolated, all-FP32 Qwen decode has an absolute allowance.
func qDecision(
  _ swift: Distances, _ rust: Distances, model: String, part: String,
  stage: String, limits: Distances
) throws -> [String: Any] {
  let strict = try teacherPass(swift, rust)  // also validates both complete metric sets
  var result: [String: Any] = ["swift": swift, "rust": rust, "pass": strict]
  guard ["qwen-image-2.1", "qwen-image-2.1-turbo"].contains(model),
    part == "decoder", stage == "vae_decode"
  else { return result }
  guard limits["rmse"] != nil, limits["cosine_distance"] != nil,
    limits.values.allSatisfy({ $0.isFinite && $0 >= 0 })
  else { throw Failure("invalid decoder limits") }
  func ratios(_ denominator: Distances) -> [String: Any] {
    var values = [String: Any]()
    for (key, value) in swift {
      guard let d = denominator[key], d > 0 else {
        values[key] = NSNull()
        continue
      }
      values[key] = value / d
    }
    return values
  }
  result["ratio_to_rust"] = ratios(rust)
  result["fraction_of_gate_b"] = ratios(limits)
  result["gate_b_limits"] = limits
  result["pass"] = ["mean_absolute", "rmse", "cosine_distance"].allSatisfy { key in
    guard let limit = limits[key] else { return key == "mean_absolute" }
    return swift[key, default: .infinity] <= max(rust[key, default: 0], limit / 1000)
  }
  return result
}

func qVerify(_ snapshot: Snapshot, _ root: URL, _ name: String, _ stage: String?) throws {
  let bundle = snapshot.catalog.bundle
  let model = bundle.pipeline
  let turbo = bundle.steps == 8
  let cases = try JSONDecoder().decode(
    QFixtures.self,
    from: Data(contentsOf: fixtureRoot.appendingPathComponent(model + "-inputs.json")))
  guard let item = cases.cases[name] else { throw Failure("unknown Qwen case") }
  let dir = root.appendingPathComponent(model)
  let data = try Data(contentsOf: dir.appendingPathComponent("fixtures.json"))
  guard
    digest(data)
      == (turbo
        ? "951253bd0d79bf45bc3310836ee06e136aaaa78c280ae61e7ab15f6a1a7e5360"
        : "7baff73409d10b75aa8f024e18fca4d8e7017e3ddb9b2444e7e99bc6e1ef82ea"),
    let f = try JSONDecoder().decode(Fixtures.self, from: data).cases[name], f.steps == bundle.steps
  else { throw Failure("invalid Qwen fixture") }
  let ref = try References(
    dir, f,
    qManifest: turbo
      ? "92bffa2e6117df9a6538494624a3fe600516a96237c26f9f6ff96bfd057b9730"
      : "f28c2904fc50f6954dc38f8d54ccc49b024fd9c26b74d96028ec00b66ed70614")
  let g = try Geometry(item.inputs.width, item.inputs.height)
  let schedule = try Schedule(g, bundle.steps, qwen: true)
  let tokens = try snapshot.tokenizer().encode(item.inputs.prompt)
  try item.check(g, schedule, tokens)
  let t = item.retained
  var exact = [
    "token_ids": bytes(tokens.ids), "attention_mask": bytes(tokens.mask),
    "position_ids": bytes(item.position_ids), "initial_noise": bytes(g.qNoise(item.inputs.seed)),
    "joint_positions": bytes(g.joint(t)), "image_shape": bytes([Int64(1), Int64(g.h), Int64(g.w)]),
    "slot_mask": Data(repeating: 0, count: t) + Data(repeating: 1, count: g.n / 4),
    "sigmas": bytes(schedule.sigmas), "timesteps": bytes(schedule.times),
  ]
  for i in schedule.times.indices where f.stages[String(format: "model_time_%02d", i)] != nil {
    exact[String(format: "model_time_%02d", i)] = bytes([schedule.modelTime(i)])
    exact[String(format: "scheduler_time_%02d", i)] = bytes([schedule.times[i]])
  }
  for key in exact.keys.sorted() {
    guard try ref.data(key) == exact[key] else { throw Failure("wrong " + key) }
  }
  let selected = turbo ? Array(0..<8) : [0, 10, 20, 30, 39]
  let times = schedule.times.indices.map { schedule.qTime($0) }
  for i in selected {
    let key = String(format: "model_time_%02d", i)
    guard try ref.data(key, witness: true) == bytes([times[i]]) else {
      throw Failure("wrong FP32 " + key)
    }
  }
  if stage == "exact" {
    try emit([
      "case": name, "stage": "fp32_model_times", "fp32": times,
      "bf16": item.model_times_bf16, "signed_error": zip(item.model_times_bf16, times).map(-),
      "captured": selected, "pass": true,
    ])
  }
  let limits = try QLimits(dir, turbo, name)
  for key in ["text_encoder", "vae_decode", "final_image"]
    + selected.flatMap({ i in ["denoiser", "scheduler"].map { $0 + String(format: "_%02d", i) } })
  {
    _ = try limits.bars(key, "B")
    guard f.stages[key] != nil else { throw Failure("missing reference stage " + key) }
  }
  try emit(["case": name, "stage": "exact", "checks": exact.count, "pass": true])
  if stage == "exact" { return }
  var failed = [String]()
  func measure(_ key: String, _ x: [Float], _ y: [Float], mean: Bool = false) throws -> Distances {
    guard let m = f.stages[key] else { throw Failure("missing stage " + key) }
    return try metrics(
      x, y, shape: m.shape, axis: key == "vae_decode" ? 1 : m.shape.count - 1, floor: 1e-12,
      mean: mean, cosineFloor: true)
  }
  func evaluate(_ part: String, _ variant: String) throws -> [String: [Float]] {
    let p = try Pipeline(snapshot, g)
    let wide = variant == "fp32"
    p.qWide = wide
    let trajectory = part == "trajectory"
    func tensor(_ key: String, _ dims: [Int], fp: Bool = false) throws -> Tensor {
      let raw = try ref.data(key, witness: (trajectory && wide) || variant == "reference")
      if !trajectory && !fp
        && (wide || key.hasPrefix("scheduler_input_") || key.hasPrefix("velocity_"))
      {
        return try p.gpu.tensor(dims, .float32, bytes(floats(raw, "BF16")))
      }
      return try p.gpu.tensor(dims, fp || wide ? .float32 : .bFloat16, raw)
    }
    var out = [String: [Float]]()
    func save(_ key: String, _ x: Tensor) throws {
      let dims = key == "vae_decode" ? [1, 4, g.height, g.width] : [1] + x.shape
      guard dims == f.stages[key]?.shape,
        x.type
          == (wide || key != "text_encoder" ? .float32 : .bFloat16)
      else { throw Failure("unexpected stage contract " + key) }
      let raw = try floats(x.data(), x.type == .float32 ? "F32" : "BF16")
      let plane = g.width * g.height
      out[key] = key == "vae_decode" ? raw.indices.map { raw[($0 % plane) * 4 + $0 / plane] } : raw
    }
    if part == "text" {
      try save("text_encoder", p.text(tokens))
    } else if part == "decoder" {
      try save(
        "vae_decode", p.decode(tensor("vae_input", [1, 64, 1, g.h, g.w], fp: true), packed: false))
    } else {
      let dims = [g.n, 64]
      let text = try trajectory && !wide ? p.text(tokens) : tensor("text_encoder", [t, 4096])
      if trajectory { try save("text_encoder", text) }
      let initial = try tensor("initial_noise", dims)
      var forced = [Int: Pipeline.Prediction]()
      if !trajectory {
        for i in selected {
          let suffix = String(format: "%02d", i)
          guard try ref.data("conditioning_" + suffix) == ref.data("text_encoder") else {
            throw Failure("teacher conditioning changed")
          }
          forced[i] = try Pipeline.Prediction(
            latent: tensor("denoiser_input_" + suffix, dims), text: text,
            time: schedule.modelTime(i))
          let x = try tensor("scheduler_input_" + suffix, dims)
          let v = try tensor("velocity_" + suffix, dims)
          let y = try p.gpu.tensor(dims, x.type)
          try p.submit {
            try p.gpu.dispatch(
              $0, "euler32", [x, v, y],
              [(schedule.sigmas[i + 1] - schedule.sigmas[i]).bitPattern], count: y.count)
          }
          try save("scheduler_" + suffix, y)
        }
      }
      let (sample, steps) = try p.denoise(
        initial, text, schedule, capture: true, forced: forced, trajectory: trajectory)
      for i in selected {
        let suffix = String(format: "%02d", i)
        for key in trajectory ? ["denoiser_", "scheduler_"] : ["teacher_"] {
          guard let result = steps[key + suffix] else { throw Failure("missing step " + suffix) }
          try save((trajectory ? key : "denoiser_") + suffix, result)
        }
      }
      if trajectory {
        let rgba = try p.decode(sample, packed: true)
        try save("vae_decode", rgba)
        out["final_image"] = try p.imagePixels(rgba)
      }
    }
    try emit([
      "case": name, "part": part, "variant": variant, "timings": p.timings,
      "max_sampled_metal_bytes": p.maxMetal,
    ])
    return out
  }
  let build = Result { try TeacherBuild.checked() }
  func compare(_ part: String, _ variant: String, _ control: Bool) throws {
    let trajectory = part == "trajectory"
    let results = try evaluate(part, variant)
    if trajectory, let image = results["final_image"] {
      let dir = URL(fileURLWithPath: "build/sw5/" + model + "/" + name)
      try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
      let png = try RGB(g, image, qwen: true).png()
      try png.write(to: dir.appendingPathComponent(variant + ".png"), options: .atomic)
      if turbo && variant == "product" && name != "native" {
        let repeated = try evaluate(part, variant)
        guard results.count == repeated.count,
          results.allSatisfy({ key, x in repeated[key].map { bytes($0) == bytes(x) } ?? false }),
          let next = repeated["final_image"], try RGB(g, next, qwen: true).png() == png
        else { throw Failure("non-repeatable Turbo trajectory") }
      }
    }
    // Independent decoder comparison uses the FP32 capture's own latent on both engines.
    let decoder = part == "decoder"
    let witness = try control ? evaluate(part, decoder ? "reference" : "fp32") : [:]
    for key in results.keys.sorted() {
      guard let x = results[key], let meta = f.stages[key] else { throw Failure("missing output") }
      let y = try floats(
        ref.data(key, witness: trajectory), trajectory || meta.dtype == "float32" ? "F32" : "BF16")
      let d = try measure(key, x, y)
      let gate =
        trajectory ? (turbo ? (variant == "fp32" ? "A" : "C") : "base") : (turbo ? "B" : "teacher")
      var row: [String: Any] = [
        "case": name, "stage": key, "gate": gate, "variant": variant, "metrics": d,
      ]
      if gate == "C" && key == "final_image" {
        row["against_bf16"] = try measure(key, x, floats(ref.data(key), "F32"))
      }
      if turbo || trajectory {
        let bars = try limits.bars(key, gate)
        let misses = metricNames.filter { d[$0, default: .infinity] > bars[$0, default: 0] }
        row["limits"] = bars
        row["ratios"] = Dictionary(
          uniqueKeysWithValues: metricNames.map { metric -> (String, Any) in
            let limit = bars[metric, default: 0]
            let v = d[metric, default: 0]
            if limit > 0 { return (metric, v / limit) }
            return (metric, v == 0 ? 0 as Any : NSNull())
          })
        row["above"] = misses
        if gate != "C" { row["within_limits"] = misses.isEmpty }
      }
      if control || (trajectory && variant == "product") {
        do {
          let evidence = try Control(
            model: model, pin: bundle.pin, name: name,
            capture: decoder ? ref.fp32Digest : f.reference_tensor_file_sha256,
            fixture: digest(data), build: build.get())
          let rust = try evidence.read(part, key, "rust", count: x.count)
          var references: [String: [Float]]
          var candidate = x
          if trajectory || decoder {
            references = ["distance_to_fp32": try floats(ref.data(key, witness: true), "F32")]
            if decoder {
              guard let output = witness[key] else { throw Failure("missing decoder output") }
              candidate = output
            }
          } else {
            guard let truth = witness[key] else { throw Failure("missing FP32 evaluation") }
            let mlx = try evidence.read(part, key, "mlx32", count: x.count)
            references = ["swift32": truth, "mlx32": mlx]
            row["witness_agreement"] = try measure(key, truth, mlx, mean: true)
          }
          var ok = true
          for (engine, reference) in references {
            let a = try measure(key, candidate, reference, mean: true)
            let b = try measure(key, rust, reference, mean: true)
            let decision = try qDecision(
              a, b, model: model, part: part, stage: key,
              limits: decoder ? limits.bars(key, "B") : [:])
            row[engine] = decision
            ok = ok && decision["pass"] as? Bool == true
          }
          row[trajectory ? "within_rust" : "teacher_pass"] = ok
          if !ok { failed.append(key) }
        } catch {
          row["error"] = String(describing: error)
          failed.append(key)
        }
      }
      try emit(row)
    }
  }
  let mode = stage ?? "all"
  switch mode {
  case "text", "denoiser", "decoder": try compare(mode, "product", true)
  case "all", "teacher", "trajectory":
    if mode != "trajectory" {
      for part in ["text", "denoiser", "decoder"] { try compare(part, "product", true) }
    }
    if mode != "teacher" {
      if turbo && mode == "all" { try compare("trajectory", "fp32", false) }
      try compare("trajectory", "product", false)
    }
  case "B" where turbo:
    for part in ["text", "denoiser", "decoder"] { try compare(part, "product", false) }
  case "A" where turbo: try compare("trajectory", "fp32", false)
  case "C" where turbo: try compare("trajectory", "product", false)
  default: throw Failure("unknown Qwen stage")
  }
  guard failed.isEmpty else { throw Failure("failed Qwen stages " + failed.joined(separator: ",")) }
}

// Gate A and isolated FP32 witnesses widen only the current graph's feeds.
final class QWitness: Graph {
  override func input(_ name: String, _ shape: [Int], _ type: MPSDataType = .bFloat16) -> Node {
    super.input(name, shape, .float32)
  }
  override func weight(_ name: String) throws -> Node {
    guard let dims = shapes[name] else { throw Failure("missing weight " + name) }
    return super.cast(super.input(name, dims, .bFloat16), .float32)
  }
  override func cast(_ a: Node, _ dst: MPSDataType = .bFloat16) -> Node { super.cast(a, .float32) }
}

struct QLimits {
  var rows = [String: Distances]()
  var caps = Distances()
  let turbo: Bool, name: String
  init(_ dir: URL, _ turbo: Bool, _ name: String) throws {
    self.turbo = turbo
    self.name = name
    if turbo {
      struct Stage: Decodable { let witness: Distances }
      struct Case: Decodable { let metrics: [String: Stage] }
      struct Measurements: Decodable { let cases: [String: Case] }
      let bytes = try Data(contentsOf: dir.appendingPathComponent("measurements.json"))
      guard digest(bytes) == "325fafd73586a36756296214a68ac19bc6d12d2132ed890bad6efbc598071bc4",
        let m = try JSONDecoder().decode(Measurements.self, from: bytes).cases[name]
      else { throw Failure("wrong T2 measurements") }
      rows = m.metrics.mapValues(\.witness)
    }
    let file = try String(
      contentsOfFile: "docs/validation/tolerances-qwen" + (turbo ? "-turbo" : "") + ".toml",
      encoding: .utf8)
    guard
      digest(Data(file.utf8))
        == (turbo
          ? "c204931b0e0815aa8db48b67181070c734b0c6732e2620130dd52477a35fc13b"
          : "913b1f0faa02fb4f1e5d947304868a96b759cd77e64537b6f5d8140c07219dd9")
    else { throw Failure("unrecognized Qwen limits") }
    var group = ""
    for line in file.split(separator: "\n") {
      if line.first == "[" {
        group = String(line.dropFirst().dropLast())
        continue
      }
      let p = line.components(separatedBy: " = ")
      guard p.count == 2, metricNames.contains(p[0]), let v = Double(p[1]), v.isFinite, v >= 0
      else { continue }
      if group == "isolated_exception.ceilings" { caps[p[0]] = v }
      let prefix = "\"qwen-image-2.1\"." + name + "."
      if group.hasPrefix(prefix) {
        rows[String(group.dropFirst(prefix.count)), default: [:]][p[0]] = v
      }
    }
    guard rows.count == (turbo ? 19 : 13), !turbo || caps.count == 4 else {
      throw Failure("incomplete Qwen limits")
    }
  }
  func bars(_ key: String, _ gate: String) throws -> Distances {
    guard var d = rows[key], Set(d.keys) == Set(metricNames) else {
      throw Failure("missing limits " + key)
    }
    if turbo {
      d = d.mapValues { $0 * (gate == "A" ? 0.05 : 1.25) }
      if gate == "B" && name == "native" && key == "denoiser_01" {
        d.merge(caps, uniquingKeysWith: max)
      }
    } else if name == "pitcher" && key == "denoiser_00" {
      d["cosine_distance"] = 7.50093744664726e-05
    }
    return d
  }
}
