import Foundation
import MetalPerformanceShadersGraph
import ResutMetal
import struct ResutContracts.BundleSpec

enum Coverage {
  static func steps(_ bundle: BundleSpec) -> [Int] {
    if bundle.flux3 { return [0, 4, 8, 12, 15] }
    if bundle.qwen { return bundle.steps == 8 ? Array(0..<8) : [0, 10, 20, 30, 39] }
    return bundle == .z ? [0, 4, 7, 8] : [0, 2, 3]
  }

  static func distances(_ bundle: BundleSpec) -> Set<String> {
    var keys: Set<String> = ["text_encoder", "vae_decode", "final_image"]
    for i in steps(bundle) {
      keys.insert(String(format: "scheduler_%02d", i))
      keys.insert(String(format: "denoiser_%02d", i))
    }
    return keys
  }

  static let exact: Set<String> = [
    "image_positions", "text_positions", "sigmas", "timesteps", "initial_noise", "model_time_00",
    "model_time_02", "model_time_03", "token_ids", "attention_mask",
  ]
  static let zExact: Set<String> = [
    "velocity_00", "vae_input", "sigmas", "timesteps", "token_ids", "attention_mask",
    "initial_noise", "model_time_00", "model_time_04", "model_time_07", "model_time_08",
  ]
}

func checkObservation(
  _ stage: String, _ shape: [Int], _ type: MPSDataType, _ meta: Fixtures.Meta?,
  bundle: BundleSpec = .klein
) throws {
  if bundle.qwen || bundle.flux3 {
    guard meta?.shape == [1] + shape,
      type == (stage == "text_encoder" ? bundle.conditioningType : .float32)
    else { throw Failure("invalid observed " + stage) }
    return
  }
  if bundle == .z && stage != "vae_decode" && stage != "final_image" {
    let scheduler = stage.hasPrefix("scheduler_")
    guard let meta, shape == meta.shape, type == (scheduler ? .float32 : .bFloat16),
      meta.dtype == (scheduler ? "float32" : "bfloat16")
    else { throw Failure("invalid observed " + stage) }
    return
  }
  // Klein records BF16 steps but the Engine keeps both velocity and sample in FP32.
  let step = stage.hasPrefix("denoiser_") || stage.hasPrefix("scheduler_")
  guard let meta, type == (step ? .float32 : .bFloat16) else {
    throw Failure("wrong observed dtype for " + stage)
  }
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

func verify(snapshot: Snapshot, root: URL, name: String, stage: String) throws {
  let bundle = snapshot.catalog.bundle
  let single = stage == "stages"
  let ref = try References.load(bundle, root, name)
  let steps = Coverage.steps(bundle)
  if bundle.flux3 {
    try fluxExact(snapshot, ref, name, report: !single)
  } else if snapshot.qwen {
    try qExact(snapshot, ref, name, steps, report: !single)
  } else {
    try exactInputs(snapshot, ref, name, report: !single)
  }
  if stage != "exact" { try compareReference(snapshot, ref, name, steps, single: single) }
}

private func exactInputs(_ snapshot: Snapshot, _ ref: References, _ name: String, report: Bool) throws {
  let f = ref.fixture
  let g = try Geometry(f.inputs.width, f.inputs.height)
  let z = snapshot.z
  var exact = try f.exact(snapshot.tokenizer())
  let noise = try ref.data("initial_noise")
  guard try floats(noise, z ? "F32" : "BF16")
    == floats(ref.data("initial_noise", witness: true), "F32")
  else { throw Failure("reference noise mismatch") }
  if exact["initial_noise"] == nil {
    exact["initial_noise"] = z ? (noise, g.sample, "float32") : (noise, [1, g.n, 128], "bfloat16")
  }
  if z {
    let x = try floats(ref.data("scheduler_08"), "F32")
    let latent = x.map { bf(rounded(rounded($0) / 0.3611) + rounded(0.1159)) }
    let raw = try floats(ref.data("denoiser_00"), "BF16")
    exact["velocity_00"] = (bytes(raw.map { -$0 }), g.sample, "float32")
    exact["vae_input"] = (bytes(latent), g.sample, "bfloat16")
  }
  guard Set(exact.keys) == (z ? Coverage.zExact : Coverage.exact) else {
    throw Failure("incomplete exact inputs")
  }
  for key in exact.keys.sorted() {
    guard let (data, shape, type) = exact[key], let meta = f.stages[key],
      let expected = meta.sha256, shape == meta.shape, type == meta.dtype,
      try ref.data(key) == data, digest(data) == expected
    else { throw Failure("exact mismatch: " + key) }
    if report { try emit(["case": name, "mode": "exact", "stage": key, "value": expected, "pass": true]) }
  }
}

// Both modes measure against FP32. Only a full replay has a comparable 16-bit run.
private func compareReference(
  _ snapshot: Snapshot, _ ref: References, _ name: String, _ steps: [Int], single: Bool
) throws {
  let f = ref.fixture
  let g = try Geometry(f.inputs.width, f.inputs.height)
  let bundle = snapshot.catalog.bundle
  let q = snapshot.qwen, z = snapshot.z, flux = bundle.flux3
  let bars = try bundle == .klein && !single && ref.varietyData == nil ? Bars() : nil
  let p = try Pipeline(snapshot, g)
  let tokens = try snapshot.tokenizer().encode(f.inputs.prompt, flux3: flux)
  var stages = [StageAccuracy]()
  var expected = Coverage.distances(bundle)
  if z { expected.remove("denoiser_08") }
  if single { expected.remove("final_image") }
  var measured = Set<String>()
  func measure(_ key: String, _ values: [Float], _ shape: [Int]) throws {
    guard expected.contains(key), let meta = f.stages[key], meta.shape == shape,
      meta.witness_dtype == "float32" else {
      throw Failure("wrong reference shape or type: " + key)
    }
    let target = try ref.values(key, witness: true)
    guard let axis = meta.channel_axis else { throw Failure("missing channel axis: " + key) }
    func distance(_ input: [Float]) throws -> [String: Double] {
      try metrics(input, target, shape: shape, axis: axis, floor: bars?.floor ?? 1e-12,
        mean: true, cosineFloor: q || flux)
    }
    let d = try distance(values)
    if single {
      guard measured.insert(key).inserted else { throw Failure("duplicate stage: " + key) }
      try emit(["case": name, "mode": "stages", "stage": key, "distance_to_fp32": d, "pass": true])
      return
    }
    guard let engine = d["rmse"], let reference = try distance(ref.values(key))["rmse"]
    else { throw Failure("missing RMSE: " + key) }
    var row: [String: Any] = [
      "case": name, "mode": "reference", "stage": key, "distance_to_fp32": d,
      "reference_rmse": reference,
    ]
    var withinLimits = true
    if let bars {
      guard let limits = bars.values[bundle.pipeline + "." + name + "." + key] else {
        throw Failure("missing limits: " + key)
      }
      withinLimits = limits.allSatisfy { d[$0.key, default: .infinity] <= $0.value }
      row["bar"] = limits
    }
    let result = StageAccuracy(key, engine: engine, reference: reference, withinLimits: withinLimits)
    stages.append(result)
    row["accuracy_bits"] = result.bits
    row["pass"] = result.pass
    try emit(row)
  }
  func observe(_ key: String, _ x: Tensor) throws {
    try checkObservation(key, x.shape, x.type, f.stages[key], bundle: bundle)
    try measure(key, floats(x.data(), x.type == .float32 ? "F32" : "BF16"), z ? x.shape : [1] + x.shape)
  }
  func conditioning(_ text: Tensor) throws -> Tensor {
    try observe("text_encoder", text)
    guard single else { return text }
    return try p.witnessTensor(ref.values("text_encoder", witness: true), text.shape, text.type)
  }
  let latent: Tensor
  if flux {
    let input = try FluxInput(tokens.ids)
    let text = try conditioning(p.fluxText(input))
    let witness = try single ? p.witnessInputs(ref, steps, FluxSchedule().sigmas) : nil
    let initial = try p.gpu.tensor([g.n, 128], .float32, ref.data("initial_noise", witness: true))
    latent = try p.fluxRun(
      input, text, initial, FluxMode(pixels: g.width * g.height), witness: witness,
      observe: { i, v, x in
        if steps.contains(i) {
          try observe(String(format: "denoiser_%02d", i), v)
          try observe(String(format: "scheduler_%02d", i), x)
        }
      })
  } else {
    let text = try conditioning(p.text(tokens))
    let noise = try p.gpu.tensor(z ? g.sample : [g.n, q ? 64 : 128], z ? .float32 : .bFloat16,
      ref.data("initial_noise"))
    let schedule = try Schedule(g, f.steps, z: z, qwen: q)
    let witness = try single ? p.witnessInputs(ref, steps, schedule.sigmas) : nil
    let (result, outputs) = try p.denoise(noise, text, schedule, capture: true, witness: witness)
    latent = result
    for i in steps {
      for prefix in ["denoiser", "scheduler"] where prefix == "scheduler" || i < schedule.evaluations {
        let key = prefix + String(format: "_%02d", i)
        guard let x = outputs[key] else { throw Failure("missing " + key) }
        try observe(key, x)
      }
    }
  }
  let last = String(format: "scheduler_%02d", f.steps - 1)
  let source = try single
    ? p.witnessTensor(ref.values(last, witness: true), latent.shape, latent.type) : latent
  let decoded = try p.decode(source)
  let c = q ? 4 : 3
  guard decoded.shape == [1, g.height, g.width, c],
    decoded.type == (q || flux ? .float32 : .bFloat16) else { throw Failure("invalid decode") }
  let raw = try floats(decoded.data(), q || flux ? "F32" : "BF16")
  let plane = g.width * g.height
  try measure("vae_decode", raw.indices.map { raw[($0 % plane) * c + $0 / plane] }, [1, c, g.height, g.width])
  if single {
    guard measured == expected else {
      throw Failure("missing stages: " + expected.subtracting(measured).sorted().joined(separator: ", "))
    }
    try emit(["case": name, "mode": "stages_summary", "count": measured.count, "failed": [String](), "pass": true])
    return
  }
  try measure("final_image", flux ? pixels(raw) : p.imagePixels(decoded), [1, g.height, g.width, 3])
  let summary = try AccuracySummary(stages, expected: expected)
  try emit(summary.row(name))
  if !summary.pass { throw Failure("outside limits: " + summary.failed.joined(separator: ", ")) }
}
