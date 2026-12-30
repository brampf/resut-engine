import Foundation
import ResutMetal

struct Request: Decodable {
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
    guard requestRevision == 1, profile == "reference", prompt.unicodeScalars.count <= 16384,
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

func generate(_ requestURL: URL, _ root: URL, _ out: URL, _ jobs: Int, _ variant: Variant) throws {
  let cold = milliseconds()
  let request = try JSONDecoder().decode(Request.self, from: Data(contentsOf: requestURL))
  let (geo, seed, steps) = try request.validate()
  let schedule = try Schedule(geo, steps)
  let snapshot = try Snapshot(root)
  let p = try Pipeline(snapshot, geo)
  p.roundStageOutputs = true
  let tokenizer = try Tokenizer(root.appendingPathComponent("tokenizer/tokenizer.json"))
  let rng = try Noise()
  let tokens = tokenizer.encode(request.prompt)
  var noise: Tensor?
  for i in 0..<jobs {
    try autoreleasepool {
      let start = i == 0 ? cold : milliseconds()
      p.timings = [:]
      p.maxMetal = 0
      p.timings["inputs_wall_ms"] = milliseconds() - start
      p.precision = variant.text
      let conditioning = try p.text(tokens) {
        try p.prepare("transformer")
        _ = try p.rotary(text: false)
        if noise == nil {
          noise = try p.gpu.tensor(
            [geo.n, 128], .bFloat16, bytes(rng.samples(seed: seed, count: geo.n * 128)))
        }
      }
      guard let initial = noise else { throw Failure("missing noise") }
      p.precision = variant.denoiser
      let (latent, _) = try p.denoise(initial, conditioning, schedule) { try p.prepare("vae") }
      p.precision = []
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
      fields["variant"] = variant.name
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
  let usage =
    "resut-dev generate --request FILE --snapshot DIR --out FILE --jobs N [--variant NAME] | verify --snapshot DIR --reference DIR --case pear|boat|pitcher [--stage exact|teacher|trajectory|NAME] | probe --snapshot DIR --reference DIR --case pear|boat --stage text_encoder|denoiser_03 [--blocks DIR] | sweep --snapshot DIR --reference DIR --case pear|boat|pitcher --variants LIST | precision [--small|--size N] | compare A.png B.png"
  func url(_ path: String) -> URL { URL(fileURLWithPath: path) }
  if args == ["precision", "--small"] {
    try precisionCheck(small: true)
    return
  }
  if args == ["precision"] {
    try precisionCheck()
    return
  }
  if args.count == 3, args[0] == "precision", args[1] == "--size", let n = Int(args[2]) {
    try precisionCheck(size: n)
    return
  }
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
  switch command {
  case "generate":
    let variants = try Variant.parse(flags["--variant"] ?? "baseline")
    guard variants.count == 1, let variant = variants.first,
      flags.count == (flags["--variant"] == nil ? 4 : 5), let request = flags["--request"],
      let out = flags["--out"],
      let jobs = Int(flags["--jobs"] ?? ""), jobs > 0
    else { throw Failure(usage) }
    try generate(url(request), url(root), url(out), jobs, variant)
  case "sweep":
    guard flags.count == 4, let ref = flags["--reference"], let name = flags["--case"],
      let list = flags["--variants"]
    else { throw Failure(usage) }
    try verify(
      snapshot: Snapshot(url(root)), root: url(ref), name: name, stage: nil,
      variants: Variant.parse(list))
  case "probe":
    guard let ref = flags["--reference"], let name = flags["--case"], let stage = flags["--stage"],
      flags.count == (flags["--blocks"] == nil ? 4 : 5)
    else { throw Failure(usage) }
    try probe(
      snapshot: Snapshot(url(root)), root: url(ref), name: name, stage: stage,
      blocks: flags["--blocks"].map(url))
  case "verify":
    guard let ref = flags["--reference"], let name = flags["--case"],
      flags.count == (flags["--stage"] == nil ? 3 : 4)
    else { throw Failure(usage) }
    try verify(snapshot: Snapshot(url(root)), root: url(ref), name: name, stage: flags["--stage"])
  default: throw Failure(usage)
  }
}
