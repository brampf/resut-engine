import Foundation
import ResutMetal

// R1 observed the pear text pass and denoiser step 00. Only the former
// has the same inputs as one of the two teacher calls under investigation.
struct LayerIndex: Decodable {
  struct Layer: Decodable { let expected: Output }
  struct Output: Decodable { let tensor: String, sha256: String, shape: [Int] }
  let artifact: String, blocks: [String: Layer]
  static func load() throws -> LayerIndex {
    struct Index: Decodable {
      struct Model: Decodable { let components: Components }
      struct Components: Decodable { let textEncoder: LayerIndex }
      let models: [String: Model]
    }
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let index = try decoder.decode(
      Index.self,
      from: Data(contentsOf: URL(fileURLWithPath: "tests/fixtures/r1/block-inputs.json")))
    guard let component = index.models["flux2-klein-4b"]?.components.textEncoder else {
      throw Failure("missing R1 text index")
    }
    return component
  }
}
func layerTargets(_ root: URL) throws -> [Int: [Float]] {
  let component = try LayerIndex.load()
  let file = try SafeFile(root.appendingPathComponent(component.artifact))
  var targets = [Int: [Float]]()
  for i in [0, 8, 17, 26] {
    guard let expected = component.blocks["qwen-layer-\(i)"]?.expected,
      expected.shape == [1, 512, 2560],
      file.entries[expected.tensor]?.spec == Spec(dtype: "BF16", shape: expected.shape)
    else { throw Failure("invalid R1 layer \(i)") }
    let data = try file.read(expected.tensor)
    guard digest(data) == expected.sha256 else { throw Failure("R1 checksum mismatch") }
    targets[i] = try floats(data, "BF16")
  }
  return targets
}

// Positions are invariant across Euler steps. Replay only the captured rotary
// factors, never step 00 hidden states or modulation for the step 03 teacher.
func capturedRotary(_ root: URL, _ gpu: Runtime) throws -> (Tensor, Tensor) {
  let file = try SafeFile(root.appendingPathComponent("flux2-klein-4b/transformer.safetensors"))
  func factor(_ i: Int, _ sha: String) throws -> Tensor {
    let key = "dual-stream-0.kw.image_rotary_emb.\(i)"
    let data = try file.read(key)
    guard file.entries[key]?.spec == Spec(dtype: "F32", shape: [768, 128]), digest(data) == sha
    else { throw Failure("invalid R1 rotary capture") }
    let full = try floats(data, "F32")
    let half = try stride(from: 0, to: full.count, by: 2).map { j in
      guard full[j] == full[j + 1] else { throw Failure("unpaired R1 rotary factors") }
      return full[j]
    }
    return try gpu.tensor([768, 64, 1], .float32, bytes(half))
  }
  return try (
    factor(0, "aeefca8eb44315df57c786344febe562dd3789e1f52643f5b8a7d11a4922d6cc"),
    factor(1, "2ff2e205ea215d1b84138503e0ef3d7f75b494445a191c1816b777ef504624c6")
  )
}

func probe(snapshot: Snapshot, root: URL, name: String, stage: String, blocks: URL?) throws {
  let fixtures = try Fixtures.load()
  let bars = try Bars()
  let text = stage == "text_encoder"
  guard ["pear", "boat"].contains(name), text || stage == "denoiser_03",
    blocks == nil || name == "pear",
    let f = fixtures.cases[name], let spec = fixtures.teacher_forced[stage],
    let meta = f.stages[stage], let axis = meta.channel_axis,
    let bar = bars.values["teacher_forced.flux2-klein-4b." + stage]
  else {
    throw Failure(
      "expected pear|boat and text_encoder|denoiser_03. --blocks requires pear")
  }
  let ref = try References(root, f)
  let target = try floats(ref.data(stage), "BF16")
  let layers = try text ? blocks.map(layerTargets) ?? [:] : [:]
  let geo = try Geometry(f.inputs.width, f.inputs.height)
  let schedule = try Schedule(geo, f.steps)
  let p = try Pipeline(snapshot, geo)
  func input(_ key: String) throws -> Data {
    guard let id = spec.inputs[key] else { throw Failure("missing teacher input \(key)") }
    return try ref.data(id)
  }
  let run: () throws -> Tensor
  if text {
    func ints(_ key: String) throws -> [Int64] {
      try input(key).withUnsafeBytes { Array($0.bindMemory(to: Int64.self)) }
    }
    let tokens = try Tokens(ids: ints("input_ids"), mask: ints("attention_mask"))
    run = { try p.text(tokens, captureFirst: !layers.isEmpty) }
  } else {
    let rotary = try blocks.map { try capturedRotary($0, p.gpu) }
    let time = try input("model_time")
    guard time.count == 2, try input("img_ids") == bytes(geo.image),
      try input("txt_ids") == bytes(geo.text)
    else { throw Failure("wrong teacher positions or time") }
    let forced = try Pipeline.Prediction(
      latent: p.gpu.tensor([geo.n, 128], .bFloat16, input("hidden_states")),
      text: p.gpu.tensor([512, 7680], .bFloat16, input("encoder_hidden_states")),
      time: time.withUnsafeBytes { $0.loadUnaligned(as: UInt16.self) })
    run = {
      let (_, values) = try p.denoise(
        forced.latent, forced.text, schedule, forced: [3: forced], trajectory: false,
        capturedPhases: p.precision.contains(.capturedPhases) ? rotary : nil)
      guard let result = values["teacher." + stage] else {
        throw Failure("missing teacher prediction")
      }
      return result
    }
  }
  var completed = 0
  for variant in Precision.allCases {
    if variant == .solver32 || (text && [.mod32, .small32].contains(variant)) { continue }
    if !text && [.rope32, .oldQwen].contains(variant) { continue }
    if variant == .capturedPhases && (text || blocks == nil) { continue }
    try autoreleasepool {
      p.blocks.removeAll()
      p.precision = [variant]
      p.timings = [:]
      var row: [String: Any] = [
        "case": name, "stage": stage, "mode": "teacher", "variant": variant.rawValue, "bar": bar,
      ]
      do {
        let type = variant == .all32 || (text && variant == .residual32) ? "F32" : "BF16"
        let data = try run().data()
        row["dtype"] = type
        row["sha256"] = digest(data)
        let output = try floats(data, type)
        let values = try metrics(output, target, shape: meta.shape, axis: axis, floor: bars.floor)
        row["value"] = values
        row["pass"] = values.allSatisfy { k, v in bar[k].map { v <= $0 } ?? false }
        row.merge(p.timings) { _, v in v }
        if !layers.isEmpty {
          guard let first = p.firstLayer else { throw Failure("missing layer 0") }
          let firstValues = try floats(first.data(), type)
          var diagnostics = [String: [String: Double]]()
          for (i, expected) in layers {
            let actual =
              i == 0
              ? firstValues
              : expected.indices.map { output[($0 / 2560) * 7680 + (i / 9) * 2560 + $0 % 2560] }
            diagnostics[String(i)] = try metrics(
              actual, expected, shape: [512, 2560], axis: 1, floor: bars.floor)
          }
          row["r1_layers"] = diagnostics
        }
        completed += 1
      } catch {
        row["error"] = String(describing: error)
        row["pass"] = false
      }
      try emit(row)
    }
  }
  if completed == 0 { throw Failure("no probe variant ran") }
}
