import Foundation
import Testing
import struct ResutContracts.BundleSpec
@testable import ResutModels

// One element per tensor keeps both captures small enough for ordinary CPU tests.
private struct TinyVariety {
  let root: URL, bundle: BundleSpec
  var fixture: URL { root.appendingPathComponent("variety/\(bundle.pipeline).json") }
  var row = [String: Any]()
  var stages = [String: [String: Any]]()
  var environment = [String: String]()
  let teachers: [String: [String: [String: String]]]

  init(_ root: URL, _ bundle: BundleSpec) throws {
    self.root = root
    self.bundle = bundle
    environment = ["model_id": bundle.model, "revision": bundle.pin, "assets_sha256": try Variety.assets(bundle)]
    let model = bundle.pipeline
    let distances = Coverage.distances(bundle)
    var checks = Dictionary(uniqueKeysWithValues: distances.subtracting(["final_image"]).map {
      ($0, ["inputs": [String: String]()])
    })
    let inputs = ["attention_mask", "token_ids", "sigmas", "timesteps"]
    checks["text_encoder"] = ["inputs": Dictionary(uniqueKeysWithValues: inputs.map { ($0, $0) })]
    teachers = checks
    var names = distances.union(inputs).union(["initial_noise"])
    if bundle == .klein || bundle.flux3 { names.formUnion(["image_positions", "text_positions"]) }
    row = [
      "inputs": ["width": 768, "height": 512, "seed": 11, "prompt": "test"] as [String: Any],
      "steps": bundle.steps, "reserved": false, "token_count": 1,
    ]
    try FileManager.default.createDirectory(at: fixture.deletingLastPathComponent(), withIntermediateDirectories: true)
    for witness in [false, true] {
      var header = [String: Any](), body = Data()
      for key in names.sorted() {
        let type: String, dtype: String, value: Data
        if key == "attention_mask" && bundle == .z {
          (type, dtype, value) = ("BOOL", "bool", Data([1]))
        } else if key == "attention_mask" || key == "token_ids" {
          (type, dtype, value) = ("I64", "int64", bytes([Int64(1)]))
        } else if !witness && (key == "text_encoder" || key == "initial_noise" && bundle != .z) {
          (type, dtype, value) = ("BF16", "bfloat16", bytes([bf(1)]))
        } else {
          (type, dtype, value) = ("F32", "float32", bytes([Float(1)]))
        }
        header[key] = ["dtype": type, "shape": [1], "data_offsets": [body.count, body.count + value.count]] as [String: Any]
        body += value
        var meta = stages[key] ?? ["shape": [1], "channel_axis": 0]
        meta[witness ? "witness_dtype" : "dtype"] = dtype
        meta[witness ? "witness_sha256" : "sha256"] = digest(value)
        stages[key] = meta
      }
      let json = try JSONSerialization.data(withJSONObject: header)
      let file = bytes([UInt64(json.count)]) + json + body
      let path = model + (witness ? "/fp32/" : "/bf16/") + "sign/tensors.safetensors"
      let url = root.appendingPathComponent(path)
      try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
      try file.write(to: url)
      let field = witness ? "witness_tensor_file" : "reference_tensor_file"
      row[field] = path
      row[field + "_sha256"] = digest(file)
    }
  }

  func load() throws -> References {
    var item = row
    item["stages"] = stages
    let table: [String: Any] = [
      "revision_format": 1, "model": bundle.pipeline, "environment": environment,
      "cases": ["sign": item], "teacher_forced": teachers,
      "distance_stages": Array(Coverage.distances(bundle)),
    ]
    try JSONSerialization.data(withJSONObject: table).write(to: fixture)
    return try References.load(bundle, root, "sign", fixtures: root)
  }
}

@Test func varietyRecordings() throws {
  let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: root) }
  for bundle in BundleSpec.all {
    let source = try TinyVariety(root, bundle)
    let ref = try source.load()
    #expect(ref.fixture.z == (bundle == .z))
    #expect(try ref.values("text_encoder") == [1])
    #expect(try ref.values("text_encoder", witness: true) == [1])
    #expect(ref.varietyData != nil)
  }
}

@Test func varietyRejectsChanges() throws {
  let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: root) }
  let source = try TinyVariety(root, .klein)
  _ = try source.load()
  func reject(_ change: (inout TinyVariety) -> Void) {
    var copy = source
    change(&copy)
    #expect(throws: (any Error).self) { try copy.load() }
  }
  for key in ["revision", "model_id", "assets_sha256"] { reject { $0.environment[key] = "wrong" } }
  for key in ["reference_tensor_file", "witness_tensor_file"] {
    reject { $0.row[key] = "../other" }
    reject { $0.row[key + "_sha256"] = "wrong" }
  }
  reject { $0.row["steps"] = 9 }
  reject { $0.row["reserved"] = true }
  reject { $0.row["token_count"] = 2 }
  reject { $0.stages["text_encoder"] = nil }
  reject { $0.stages["final_image"]?["shape"] = [2] }
  for key in ["dtype", "witness_dtype", "sha256", "witness_sha256"] {
    reject { $0.stages["final_image"]?[key] = nil }
    reject { $0.stages["final_image"]?[key] = "bfloat16" }
  }
  for pass in ["bf16", "fp32"] {
    let file = root.appendingPathComponent("flux2-klein-4b/\(pass)/sign/tensors.safetensors")
    var data = try Data(contentsOf: file)
    data[data.count - 1] ^= 1
    try data.write(to: file)
    #expect(throws: (any Error).self) { try source.load() }
    try FileManager.default.removeItem(at: file)
    #expect(throws: (any Error).self) { try source.load() }
    data[data.count - 1] ^= 1
    try data.write(to: file)
  }
}

@Test func varietyRequiresReleaseOption() throws {
  for name in ["night", "market"] {
    do {
      try developer(["verify", "--case", name, "--stage", "exact", "--snapshot", "absent", "--reference", "absent"])
      Issue.record("reserved case accepted")
    } catch {
      #expect(String(describing: error).contains("--reserved"))
    }
  }
}
