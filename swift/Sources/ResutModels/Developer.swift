import Foundation
import ResutMetal

import struct ResutContracts.BundleSpec
import struct ResutContracts.EffectiveSettings
import struct ResutContracts.GenerationRequest
import enum ResutContracts.Wire

extension Pipeline {
  // Arithmetic is evidence even in builds without stage instrumentation.
  func reportTimings(fluxProducts: Bool) -> [String: Double] {
    #if Telemetry
      var report = timings
    #else
      var report = [String: Double]()
    #endif
    if fluxProducts {
      report["flux_operand_gain"] = Double(fluxCalibration?.gain ?? 1)
      report["flux_strict_fallback"] = fluxCalibration == .fallback ? 1 : 0
    }
    return report
  }
}

func totalGPU(_ timings: [String: Double]) -> Double? {
  let stages = ["text_encoder_gpu_ms", "denoiser_gpu_ms", "vae_decode_gpu_ms"]
  let values = stages.compactMap { timings[$0] }
  return values.count == stages.count ? values.reduce(0, +) : nil
}

typealias Request = GenerationRequest
extension GenerationRequest {
  static func read(_ url: URL) throws -> Self {
    do { return try read(url.path) } catch { throw Failure(String(describing: error)) }
  }
  static func parse(_ data: Data) throws -> Self {
    do { return try Wire.decode(Self.self, data) } catch {
      throw Failure(String(describing: error))
    }
  }
  func validate() throws -> (Geometry, UInt64, Int) {
    guard let b = BundleSpec.all.first(where: { $0.model == model }),
      let value = UInt64(seed, radix: 16)
    else { throw Failure("unknown request") }
    let settings: EffectiveSettings
    do { settings = try EffectiveSettings.reference(self, b) } catch {
      throw Failure(String(describing: error))
    }
    return try (Geometry(width, height), value, settings.steps)
  }
}

func generate(_ requestURL: URL, _ root: URL, _ out: URL, _ jobs: Int, _ receipts: URL) throws {
  let cold = milliseconds()
  let request = try Request.read(requestURL)
  let (geo, seed, steps) = try request.validate()
  let bundle = BundleSpec.all.first { $0.model == request.model }
  let snapshot = try Snapshot(
    root, receipts: receipts, bundle: bundle)
  let flux = snapshot.catalog.bundle.flux3
  let mode = try flux ? FluxMode.developer(geo.width * geo.height) : .strict
  let schedule = try flux ? nil : Schedule(geo, steps, z: snapshot.z, qwen: snapshot.qwen)
  let p = try Pipeline(snapshot, geo)
  if snapshot.qwen, let raw = ProcessInfo.processInfo.environment["RESUT_MEMORY_BUDGET_BYTES"] {
    guard let bytes = Int(raw), bytes > 0, bytes <= ProcessInfo.processInfo.physicalMemory else {
      throw Failure("invalid RESUT_MEMORY_BUDGET_BYTES")
    }
    p.model.budget = bytes
  }
  if !flux { try p.prepare("text_encoder") }
  if !snapshot.stagedMapping { try p.prepare("transformer") }
  let parseStart = milliseconds()
  let tokenizer = try snapshot.tokenizer()
  let setup = milliseconds() - parseStart
  let rng = try flux ? nil : Noise()
  for i in 0..<jobs {
    var fields = try autoreleasepool {
      let start = i == 0 ? cold : milliseconds()
      #if Telemetry
        if i > 0 { p.timings = [:] }
        p.maxMetal = 0
      #endif
      var inputsMS: Double
      var noiseHash = ""
      let latent: Tensor
      if flux {
        let input = try FluxInput(tokenizer.encode(request.prompt, flux3: true).ids)
        let noise = geo.qNoise(seed, flux3: true)
        noiseHash = digest(bytes(noise))
        let initial = try p.gpu.tensor([geo.n, 128], .float32, bytes(noise.map(wide)))
        inputsMS = milliseconds() - start
        let caption = try p.fluxText(input)
        latent = try p.fluxRun(input, caption, initial, mode)
      } else {
        guard let rng, let schedule else { throw Failure("missing inputs") }
        let tokens = tokenizer.encode(request.prompt)
        var noise: Tensor?
        inputsMS = milliseconds() - start
        let conditioning = try p.text(tokens, generating: true, checkpoint: {}) {
          let begin = milliseconds()
          let tensor = try p.initial(rng, seed)
          noiseHash = digest(tensor.data())
          noise = tensor
          inputsMS += milliseconds() - begin
        }
        guard let initial = noise else { throw Failure("missing noise") }
        (latent, _) = try p.denoise(
          initial, conditioning, schedule,
          whileRunning: { try p.prepare("vae") })
      }
      let decoded = try p.decode(latent, packed: true)
      let pngStart = milliseconds()
      let rgb =
        try flux
        ? RGB(flux3: geo, floats(decoded.data(), "F32"))
        : RGB(geo, p.imagePixels(decoded), qwen: p.qwen)
      let png = try rgb.png()
      try png.write(to: out, options: .atomic)
      let pngHash = digest(png)
      let pixelHash = digest(rgb.data)
      var fields = try memory(p.gpu.device)
      if flux { fields["products"] = mode.effective(p.fluxCalibration) }
      fields["png_wall_ms"] = milliseconds() - pngStart
      fields["png_gpu_ms"] = 0
      fields["inputs_gpu_ms"] = 0
      fields["initial_noise_sha256"] = noiseHash
      fields["job"] = i + 1
      fields["png_sha256"] = pngHash
      fields["pixel_sha256"] = pixelHash
      fields["file_backed_bytes"] = p.mappedBytes
      #if Telemetry
        fields["max_sampled_metal_bytes"] = p.maxMetal
      #endif
      if i == 0 { fields["tokenizer_setup_ms"] = setup }
      fields["inputs_wall_ms"] = inputsMS
      let report = p.reportTimings(fluxProducts: flux)
      for (key, value) in report { fields[key] = value }
      fields["total_gpu_ms"] = totalGPU(report) ?? NSNull()
      fields["total_wall_ms"] = milliseconds() - start
      return fields
    }
    let idle = try memory(p.gpu.device)
    fields["idle_footprint_bytes"] = idle["phys_footprint_bytes"]
    fields["idle_owned_bytes"] = max(0, p.gpu.device.currentAllocatedSize - p.mappedBytes)
    #if Telemetry
      fields["idle_explicit_bytes"] = p.gpu.explicitBytes
    #endif
    try emit(fields)
  }
}

public func developer(_ args: [String]) throws {
  if args.count == 2, args[0] == "noise-check" {
    let source = try Data(contentsOf: URL(fileURLWithPath: args[1]))
    let values = try Noise().words(seed: 42, count: 32768).map(normal32)
    let target = try floats(source, "F32")
    guard source.count == values.count * 4 else { throw Failure("invalid noise length") }
    try emit([
      "swift": digest(bytes(values)), "rust": digest(source),
      "different": zip(values, target).filter { $0 != $1 }.count,
      "max_absolute": zip(values, target).map { abs($0 - $1) }.max() ?? 0,
    ])
    guard source == bytes(values) else { throw Failure("FP32 noise differs") }
    return
  }
  if args == ["teacher-manifest"] { return try emit(TeacherBuild.binaries()) }
  if args.first == "teacher-check", args.count == 1 || args.count == 3 {
    let build = try TeacherBuild.checked()
    let model =
      ProcessInfo.processInfo.environment["RESUT_TEACHER_MODEL"] ?? BundleSpec.klein.pipeline
    guard BundleSpec.all.contains(where: { $0.pipeline == model }) else {
      throw Failure("unknown teacher model")
    }
    let fixtures = try Fixtures.load(model)
    for name in args.count == 1 ? ["pear", "boat", "pitcher"] : [args[1]] {
      guard let f = fixtures.cases[name] else { throw Failure("unknown teacher case") }
      for stage in args.count == 1
        ? (f.z ? Coverage.zTeacher : Coverage.teacher).sorted() : [args[2]]
      {
        try TeacherEvidence(name, stage, f, build: build).checkReport()
      }
    }
    return
  }
  let usage =
    "resut-dev generate --request FILE --snapshot DIR [--receipts DIR] --out FILE --jobs N | verify --snapshot DIR [--model PIPELINE] [--receipts DIR] --reference DIR --case pear|boat|pitcher|repairs|native [--stage exact|teacher|trajectory|A|B|C|sweep|NAME] | compare A.png B.png"
  func url(_ path: String) -> URL { URL(fileURLWithPath: path) }
  if args.count == 3, args[0] == "compare" {
    try emit(RGB(url(args[1])).compare(RGB(url(args[2]))))
    return
  }
  guard let command = args.first, args.count % 2 == 1 else { throw Failure(usage) }
  var flags = [String: String]()
  for i in stride(from: 1, to: args.count, by: 2) {
    guard flags.updateValue(args[i + 1], forKey: args[i]) == nil else { throw Failure(usage) }
  }
  guard let root = flags["--snapshot"] else { throw Failure(usage) }
  let receipts = url(flags.removeValue(forKey: "--receipts") ?? "build/swift-receipts")
  switch command {
  case "generate":
    guard flags.count == 4, let request = flags["--request"],
      let out = flags["--out"],
      let jobs = Int(flags["--jobs"] ?? ""), jobs > 0
    else { throw Failure(usage) }
    try generate(url(request), url(root), url(out), jobs, receipts)
  case "verify":
    var bundle: BundleSpec?
    if let name = flags.removeValue(forKey: "--model") {
      bundle = BundleSpec.all.first { $0.pipeline == name || $0.model == name }
      guard bundle != nil else { throw Failure("unknown model") }
    }
    guard let ref = flags["--reference"], let name = flags["--case"],
      flags.count == (flags["--stage"] == nil ? 3 : 4)
    else { throw Failure(usage) }
    try verify(
      snapshot: Snapshot(url(root), receipts: receipts, bundle: bundle), root: url(ref), name: name,
      stage: flags["--stage"])
  default: throw Failure(usage)
  }
}
