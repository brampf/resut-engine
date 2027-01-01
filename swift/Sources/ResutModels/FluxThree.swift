import Foundation
import ResutEngine
import ResutMetal

import struct ResutContracts.StructuredError

extension ImageGenerator {
  package static func fluxCounter(_ data: Data) throws -> @Sendable (String) throws -> Int {
    let tokenizer = try Tokenizer(data: data)
    return { try FluxInput(tokenizer.encode($0, flux3: true).ids).ids.count * (512 << 10) }
  }
}

struct FluxInput {
  let ids, mask, positions: [Int64]
  init(_ tokens: [Int64]) throws {
    let n = tokens.count
    guard n <= 8192 else {
      throw StructuredError(
        .invalid_input, "rendered prompt has \(n) tokens, maximum is 8192", field: "/prompt")
    }
    let count = min(8192, (n + 79) / 80 * 80)
    ids = tokens + Array(repeating: 151643, count: count - n)
    mask = (0..<count).map { $0 < n ? 1 : 0 }
    positions = (0..<count).map { $0 < n ? Int64($0) : 1 }
  }
  var text: [Float] { ids.indices.flatMap { [0, 0, 0, Float($0)] } }
}

struct FluxSchedule {
  let sigmas, times, model: [Float]
  init() {
    sigmas = (0...16).map { i in
      let u = Float(16 - i) / 16
      return (6.93 * u) / (1 + 5.93 * u)
    }
    times = sigmas.dropLast().map { $0 * 1000 }
    model = times.map { $0 / 1000 } + [0]
  }
}

extension Geometry {
  var fluxImage: [Float] { (0..<n).flatMap { [0, Float($0 / w) * 0.5, Float($0 % w) * 0.5, 0] } }
  func fluxUnpack(_ sample: [Float], _ stats: SafeFile, primary: Bool) throws -> [Float] {
    try fluxUnpack(
      sample, mean: floats(stats.read("bn.running_mean"), "F32"),
      variance: floats(stats.read("bn.running_var"), "F32"), primary: primary)
  }
  func fluxUnpack(_ sample: [Float], mean raw: [Float], variance: [Float], primary: Bool) throws
    -> [Float]
  {
    func cast(_ x: Float) -> Float { primary ? rounded(x) : x }
    let mean = raw.map(cast)
    let scale = variance.map { cast(sqrt($0 + 0.0001)) }
    guard sample.count == n * 128, mean.count == 128, scale.count == 128 else {
      throw Failure("invalid latent shape")
    }
    var out = [Float](repeating: 0, count: sample.count)
    for (i, x) in sample.enumerated() {
      let f = i % 128
      let p = i / 128
      let y = (f / 4 * h + p / w) * 2 + (f / 2) % 2
      out[y * 2 * w + 2 * (p % w) + f % 2] = cast(cast(x * scale[f]) + mean[f])
    }
    return out
  }
}

struct FluxFixtures: Decodable {
  struct Case: Decodable {
    let inputs: QFixture.Input
    let token_ids, attention_mask, position_ids: [Int64]
    let initial_noise_sha256, image_positions_sha256, text_positions_sha256: String
  }
  let cases: [String: Case], sigmas, timesteps, model_times_bf16: [Float]
  static func load(_ data: Data? = nil) throws -> Self {
    try JSONDecoder().decode(
      Self.self,
      from: data ?? Data(contentsOf: fixtureRoot.appendingPathComponent("flux3-image-klein-inputs.json")))
  }
}

let fluxFixtureHash = "af58d09f8d47de5330a256db8295f374ff8a0b084d5dd1fcfca4c804f69572c6"

func fluxReferences(_ root: URL, _ name: String) throws -> References {
  let dir = root.appendingPathComponent("flux3-image-klein")
  let data = try Data(contentsOf: dir.appendingPathComponent("fixtures.json"))
  guard digest(data) == fluxFixtureHash,
    let f = try JSONDecoder().decode(Fixtures.self, from: data).cases[name], f.steps == 16
  else {
    throw Failure("invalid N1 fixture")
  }
  return try References(
    dir, f, qManifest: "fc907a78d6a5598c79c85a32e7924bea24280ab891ecbadab0b719097055bc9b")
}

func fluxExact(_ snapshot: Snapshot, _ ref: References, _ name: String, report: Bool) throws {
  let inputs = try FluxFixtures.load(ref.varietyData)
  guard let f = inputs.cases[name] else { throw Failure("unknown FLUX 3 case") }
  let g = try Geometry(f.inputs.width, f.inputs.height)
  let tokenizer = try snapshot.tokenizer()
  let t = try FluxInput(tokenizer.encode(f.inputs.prompt, flux3: true).ids)
  let s = FluxSchedule()
  let noise = g.qNoise(f.inputs.seed, flux3: true)
  guard tokenizer.pad == 151643, t.ids == f.token_ids, t.mask == f.attention_mask,
    t.positions == f.position_ids, s.sigmas == inputs.sigmas, s.times == inputs.timesteps,
    s.model.map(rounded) == inputs.model_times_bf16,
    digest(bytes(noise)) == f.initial_noise_sha256,
    digest(bytes(g.fluxImage)) == f.image_positions_sha256,
    digest(bytes(t.text)) == f.text_positions_sha256,
    let stats = try snapshot.files("vae", allocate: HostWeights.init).first
  else { throw Failure("wrong FLUX 3 inputs") }
  var checks = 0
  for witness in [false, true] {
    func check(_ key: String, _ data: Data) throws {
      guard try ref.data(key, witness: witness) == data else {
        throw Failure("N1 mismatch: " + key)
      }
      checks += 1
    }
    try check("token_ids", bytes(t.ids))
    try check("attention_mask", bytes(t.mask))
    try check("position_ids", bytes(t.positions))
    try check("initial_noise", witness ? bytes(noise.map(wide)) : bytes(noise))
    try check("text_positions", bytes(t.text))
    try check("image_positions", bytes(g.fluxImage))
    try check("sigmas", bytes(s.sigmas))
    try check("timesteps", bytes(s.times))
    for i in [0, 4, 8, 12, 15] {
      let suffix = String(format: "_%02d", i)
      try check("scheduler_time" + suffix, bytes([s.times[i]]))
      for (key, j) in [("model_time", i), ("target_time", i + 1)] {
        try check(key + suffix, witness ? bytes([s.model[j]]) : bytes([bf(s.model[j])]))
      }
      try check("denoiser_input_img_ids" + suffix, bytes(g.fluxImage))
      try check("denoiser_input_txt_ids" + suffix, bytes(t.text))
    }
    let last = try floats(ref.data("scheduler_15", witness: witness), witness ? "F32" : "BF16")
    try check("vae_input", bytes(g.fluxUnpack(last, stats, primary: !witness)))
  }
  if report { try emit(["case": name, "stage": "exact", "checks": checks, "pass": true]) }
}

extension RGB {
  init(flux3 g: Geometry, _ raw: [Float]) throws {
    try self.init(g, pixels(raw), qwen: true)
  }
}
