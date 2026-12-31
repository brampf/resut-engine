import Foundation
import ResutMetal

let fluxSteps = [0, 4, 8, 12, 15]

func fluxStages(_ part: String) throws -> Set<String> {
  let pairs = fluxSteps.flatMap { i in
    ["denoiser", "scheduler"].map { $0 + String(format: "_%02d", i) }
  }
  switch part {
  case "text": return ["text_encoder"]
  case "decoder": return ["vae_decode"]
  case "denoiser": return Set(pairs)
  case "trajectory": return Set(pairs + ["text_encoder", "vae_decode", "final_image"])
  default: throw Failure("invalid FLUX 3 stage")
  }
}

func fluxVerify(_ snapshot: Snapshot, _ root: URL, _ name: String, _ stage: String?) throws {
  let ref = try fluxReferences(root, name)
  let f = ref.fixture
  let b = snapshot.catalog.bundle
  let input = try FluxInput(snapshot.tokenizer().encode(f.inputs.prompt, flux3: true).ids)
  let g = try Geometry(f.inputs.width, f.inputs.height)
  let requested = ProcessInfo.processInfo.environment["RESUT_FLUX_PRODUCTS"]
  let mode = try FluxMode.developer(g.width * g.height, requested)
  let suffix = requested?.isEmpty == false ? "-" + mode.rawValue : ""
  let build = try TeacherBuild.checked()
  let control = Control(
    model: b.pipeline, pin: b.pin, name: name, capture: ref.fp32Digest,
    fixture: fluxFixtureHash, build: build)
  let evidenceRoot = URL(fileURLWithPath: "build/sw6")
  let dir = evidenceRoot.appendingPathComponent(b.pipeline + "/" + name)
  func capture(_ key: String) throws -> Data { try ref.data(key, witness: true) }
  func evaluate(_ part: String, _ variant: FluxMode) throws -> ([String: [Float]], String) {
    let p = try Pipeline(snapshot, g)
    var results = [String: [Float]]()
    let shape = [g.n, 128]
    func tensor(_ key: String) throws -> Tensor { try p.gpu.tensor(shape, .float32, capture(key)) }
    func save(_ key: String, _ x: Tensor) throws {
      let dims = key == "vae_decode" ? [1, 3, g.height, g.width] : [1] + x.shape
      guard x.type == .float32, dims == f.stages[key]?.shape, results[key] == nil,
        key != "vae_decode" || x.shape == [1, g.height, g.width, 3]
      else { throw Failure("invalid " + key) }
      let raw = try floats(x.data(), "F32")
      results[key] = key == "vae_decode" ? nchw(raw) : raw
    }
    let full = part == "trajectory"
    var latent: Tensor?
    if part == "text" || full {
      let caption = try p.fluxText(input)
      try save("text_encoder", caption)
      if full {
        latent = try p.fluxRun(input, caption, tensor("initial_noise"), variant, observe: { i, v, x in
          if fluxSteps.contains(i) {
            try save(String(format: "denoiser_%02d", i), v)
            try save(String(format: "scheduler_%02d", i), x)
          }
        })
      }
    }
    if part == "denoiser" {
      let first = try capture("denoiser_input_encoder_hidden_states_00")
      let caption = try p.gpu.tensor([input.ids.count, 20480], .float32, first)
      var cases = [Int: (Tensor, Float, Float)]()
      let s = FluxSchedule()
      for i in fluxSteps {
        let suffix = String(format: "_%02d", i)
        guard try capture("denoiser_input_encoder_hidden_states" + suffix) == first else {
          throw Failure("changed caption")
        }
        cases[i] = try (tensor("denoiser_input_hidden_states" + suffix), s.model[i], s.model[i + 1])
        let dst = try p.gpu.tensor(shape, .float32)
        let x = try tensor("scheduler_input" + suffix)
        let v = try tensor("velocity" + suffix)
        _ = try p.gpu.submit {
          try p.gpu.dispatch(
            $0, "euler32", [x, v, dst], [(s.sigmas[i + 1] - s.sigmas[i]).bitPattern], count: v.count
          )
        }
        try save("scheduler" + suffix, dst)
      }
      guard let initial = cases[0]?.0 else { throw Failure("missing step 0") }
      _ = try p.fluxRun(input, caption, initial, variant, isolated: cases, observe: { i, v, _ in
        try save(String(format: "denoiser_%02d", i), v)
      })
    }
    if part == "decoder" || full {
      let source =
        try latent ?? p.gpu.tensor([1, 32, 2 * g.h, 2 * g.w], .float32, capture("vae_input"))
      let decoded = try p.decode(source, packed: full)
      try save("vae_decode", decoded)
      if full {
        let raw = try floats(decoded.data(), "F32")
        results["final_image"] = pixels(raw)
        try RGB(flux3: g, raw).png().write(
          to: dir.appendingPathComponent("product" + suffix + ".png"), options: .atomic)
      }
    }
    guard try Set(results.keys) == fluxStages(part) else { throw Failure("partial " + part) }
    let products = part == "denoiser" || full
    let path = products ? variant.effective(p.fluxCalibration) : "fp32"
    var report: [String: Any] = [
      "case": name, "part": part, "variant": path, "timings": p.reportTimings(fluxProducts: products),
    ]
    #if Telemetry
      report["metal_bytes"] = p.maxMetal
    #endif
    try emit(report)
    return (results, path)
  }
  var failures = [String]()
  for part in stage.map({ [$0] }) ?? ["text", "decoder", "denoiser", "trajectory"] {
    let keys = try fluxStages(part)
    let teacher = part == "text" || part == "denoiser"
    let (results, path) = try evaluate(part, mode)
    let swift32 = try teacher ? evaluate(part, .reference).0 : [:]
    for key in keys.sorted() {
      guard let x = results[key], let meta = f.stages[key], let axis = meta.channel_axis else {
        throw Failure("missing " + key)
      }
      func distance(_ values: [Float], _ truth: [Float]) throws -> Distances {
        try metrics(
          values, truth, shape: meta.shape, axis: axis, floor: 1e-12, mean: true, cosineFloor: true)
      }
      let rust = try control.read(part, key, "rust", count: x.count, root: evidenceRoot)
      let exact = try control.read(part, key, "mlx32", count: x.count, root: evidenceRoot)
      let n1 = try floats(capture(key), "F32")
      var row: [String: Any] = [
        "case": name, "stage": key, "part": part, "variant": path,
        "mlx32_vs_capture": try distance(exact, n1),
      ]
      var ok = true
      var witnesses = ["capture": n1]
      if teacher {
        guard let truth = swift32[key] else { throw Failure("missing Swift32") }
        witnesses["swift32"] = truth
        witnesses["mlx32"] = exact
      }
      for (label, truth) in witnesses {
        let a = try distance(x, truth)
        let r = try distance(rust, truth)
        let pass = try teacherPass(a, r)
        let binding = !teacher || label != "capture"
        if binding && !pass { ok = false }
        row[label] = ["swift": a, "rust": r, "pass": pass, "binding": binding] as [String: Any]
      }
      row["pass"] = ok
      if !ok { failures.append(part + "/" + key) }
      try emit(row)
    }
  }
  if !failures.isEmpty { throw Failure("outside Rust: " + failures.joined(separator: ", ")) }
}
