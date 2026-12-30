import Foundation
import ResutMetal

struct Request: Decodable {
  static let limit = 64 * 1024
  static func read(_ url: URL) throws -> Request {
    let file = try FileHandle(forReadingFrom: url)
    defer { try? file.close() }
    var data = Data()
    while data.count <= limit, let chunk = try file.read(upToCount: limit + 1 - data.count),
      !chunk.isEmpty
    {
      data.append(chunk)
    }
    return try parse(data)
  }
  static func parse(_ data: Data) throws -> Request {
    guard data.count <= limit else { throw Failure("request exceeds 65536 bytes") }
    let keys: Set<String> = [
      "request_revision", "task", "model", "revision", "prompt", "width", "height", "seed",
      "profile", "parameters",
    ]
    let params: Set<String> = ["steps", "guidance", "precision", "scheduler", "optimizations"]
    guard let obj = try JSONSerialization.jsonObject(with: uniqueJSON(data)) as? [String: Any],
      Set(obj.keys) == keys, let options = obj["parameters"] as? [String: Any],
      Set(options.keys).isSubset(of: params),
      options["optimizations"] == nil
        || (options["optimizations"] as? [String: Any])?.isEmpty == true
    else { throw Failure("unknown or unsupported request fields") }
    return try JSONDecoder().decode(Self.self, from: data)
  }
  struct Parameters: Decodable {
    let steps: Int?, precision: String?, scheduler: String?, guidance: Double?
  }
  private enum CodingKeys: String, CodingKey {
    case model, revision, prompt, width, height, seed, task, profile, parameters
    case requestRevision = "request_revision"
  }
  let model: String, revision: String, prompt: String, width: Int, height: Int, seed: String
  let requestRevision: Int, task: String, profile: String, parameters: Parameters?
  func validate() throws -> (Geometry, UInt64, Int) {
    guard requestRevision == 1, profile == "reference", !prompt.utf8.contains(0),
      prompt.unicodeScalars.count <= 16384,
      (256...2560).contains(width), (256...2560).contains(height), width * height <= 2048 * 2048,
      (1...50).contains(parameters?.steps ?? 4)
    else { throw Failure("unsupported FLUX.2 Klein reference settings") }
    guard model == "black-forest-labs/FLUX.2-klein-4B",
      revision == "e7b7dc27f91deacad38e78976d1f2b499d76a294", task == "text_to_image",
      seed.utf8.count == 16,
      seed.utf8.allSatisfy({ (48...57).contains($0) || (97...102).contains($0) }),
      let value = UInt64(seed, radix: 16),
      parameters?.precision ?? "bf16" == "bf16",
      parameters?.scheduler ?? "flux2_euler" == "flux2_euler", parameters?.guidance ?? 1 == 1
    else { throw Failure("expected pinned FLUX.2 Klein BF16 request and 16-digit hex seed") }
    return try (Geometry(width, height), value, parameters?.steps ?? 4)
  }
}

func generate(_ requestURL: URL, _ root: URL, _ out: URL, _ jobs: Int, _ receipts: URL) throws {
  let cold = milliseconds()
  let request = try Request.read(requestURL)
  let (geo, seed, steps) = try request.validate()
  let schedule = try Schedule(geo, steps)
  let snapshot = try Snapshot(root, receipts: receipts)
  let p = try Pipeline(snapshot, geo)
  try p.prepare("text_encoder")
  try p.prepare("transformer")
  let parseStart = milliseconds()
  let tokenizer = try snapshot.tokenizer()
  p.timings["tokenizer_setup_ms"] = milliseconds() - parseStart
  let rng = try Noise()
  for i in 0..<jobs {
    try autoreleasepool {
      let start = i == 0 ? cold : milliseconds()
      if i > 0 { p.timings = [:] }
      p.maxMetal = 0
      let tokens = tokenizer.encode(request.prompt)
      var noise: Tensor?
      var noiseHash = ""
      p.timings["inputs_wall_ms"] = milliseconds() - start
      let conditioning = try p.text(tokens) {
        _ = try p.rotary(text: false)
        let begin = milliseconds()
        let data = bytes(rng.samples(seed: seed, count: geo.n * 128))
        noiseHash = digest(data)
        noise = try p.gpu.tensor([geo.n, 128], .bFloat16, data)
        p.timings["inputs_wall_ms", default: 0] += milliseconds() - begin
      }
      guard let initial = noise else { throw Failure("missing noise") }
      let (latent, _) = try p.denoise(
        initial, conditioning, schedule, whileRunning: { try p.prepare("vae") })
      let decoded = try p.decode(latent, packed: true)
      let pngStart = milliseconds()
      let rgb = try RGB(geo, pixels(floats(decoded.data(), "BF16")))
      let png = try rgb.png()
      try png.write(to: out, options: .atomic)
      let pngHash = digest(png)
      let pixelHash = digest(rgb.data)
      var fields = try memory(p.gpu.device)
      fields["png_wall_ms"] = milliseconds() - pngStart
      fields["png_gpu_ms"] = 0
      fields["inputs_gpu_ms"] = 0
      fields["initial_noise_sha256"] = noiseHash
      fields["job"] = i + 1
      fields["png_sha256"] = pngHash
      fields["pixel_sha256"] = pixelHash
      fields["file_backed_bytes"] = p.mappedBytes
      fields["max_sampled_metal_bytes"] = p.maxMetal
      for (key, value) in p.timings { fields[key] = value }
      fields["total_gpu_ms"] = p.timings.filter { $0.key.hasSuffix("_gpu_ms") }.values.reduce(0, +)
      fields["total_wall_ms"] = milliseconds() - start
      try emit(fields)
    }
  }
}

public func developer(_ args: [String]) throws {
  if args == ["teacher-manifest"] { return try emit(TeacherBuild.binaries()) }
  if args.first == "teacher-check", args.count == 1 || args.count == 3 {
    let build = try TeacherBuild.checked()
    let fixtures = try Fixtures.load()
    for name in args.count == 1 ? ["pear", "boat", "pitcher"] : [args[1]] {
      guard let f = fixtures.cases[name] else { throw Failure("unknown teacher case") }
      for stage in args.count == 1 ? Coverage.teacher.sorted() : [args[2]] {
        try TeacherEvidence(name, stage, f, build: build).checkReport()
      }
    }
    return
  }
  let usage =
    "resut-dev generate --request FILE --snapshot DIR [--receipts DIR] --out FILE --jobs N | verify --snapshot DIR [--receipts DIR] --reference DIR --case pear|boat|pitcher [--stage exact|teacher|trajectory|NAME] | compare A.png B.png"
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
    guard let ref = flags["--reference"], let name = flags["--case"],
      flags.count == (flags["--stage"] == nil ? 3 : 4)
    else { throw Failure(usage) }
    try verify(
      snapshot: Snapshot(url(root), receipts: receipts), root: url(ref), name: name,
      stage: flags["--stage"])
  default: throw Failure(usage)
  }
}
