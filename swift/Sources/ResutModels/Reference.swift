import Foundation
import ResutMetal
import struct ResutEngine.Tokenizer

let fixtureRoot = URL(fileURLWithPath: "tests/fixtures/reference", isDirectory: true)
struct Fixtures: Decodable {
  struct Meta: Decodable {
    let dtype: String, shape: [Int], sha256: String?, file: String?, channel_axis: Int?,
      witness_dtype: String?
  }
  struct Case: Decodable {
    struct Inputs: Decodable { let prompt: String, width: Int, height: Int }
    let inputs: Inputs, steps: Int, reference_tensor_file: String,
      reference_tensor_file_sha256: String, stages: [String: Meta]
    var z: Bool { reference_tensor_file.hasPrefix("z-image-turbo/") }
    func exact(_ tokenizer: Tokenizer?) throws -> [String: (Data, [Int], String)] {
      let geo = try Geometry(inputs.width, inputs.height)
      let s = try Schedule(geo, steps, z: z)
      var result: [String: (Data, [Int], String)] = [
        "image_positions": (bytes(geo.image), [1, geo.n, 4], "int64"),
        "text_positions": (bytes(geo.text), [1, 512, 4], "int64"),
        "sigmas": (bytes(s.sigmas), [steps + 1], "float32"),
        "timesteps": (bytes(s.times), [steps], "float32"),
      ]
      if z {
        result.removeValue(forKey: "image_positions")
        result.removeValue(forKey: "text_positions")
        for i in [0, 4, 7, 8] where i < steps {
          result[String(format: "model_time_%02d", i)] = (
            bytes([(1000 - s.times[i]) / 1000]), [1], "float32"
          )
        }
      }
      for i in [0, 2, 3] where !z && i < steps {
        result[String(format: "model_time_%02d", i)] = (bytes([s.modelTime(i)]), [1], "bfloat16")
      }
      if let path = stages["initial_noise"]?.file {
        let data = try Data(contentsOf: fixtureRoot.appendingPathComponent(path))
        guard data.count == geo.n * 256,
          try floats(data, z ? "F32" : "BF16").count == geo.n * (z ? 64 : 128)
        else {
          throw Failure("invalid fixture noise")
        }
        result["initial_noise"] =
          z ? (data, geo.sample, "float32") : (data, [1, geo.n, 128], "bfloat16")
      }
      if let tokenizer {
        let t = tokenizer.encode(inputs.prompt)
        result["token_ids"] = (bytes(t.ids), [1, 512], "int64")
        result["attention_mask"] =
          z
          ? (bytes(t.mask.map(UInt8.init)), [1, 512], "bool") : (bytes(t.mask), [1, 512], "int64")
      }
      return result
    }
  }
  struct Teacher: Decodable { let expected: String, inputs: [String: String], step_index: Int? }
  let cases: [String: Case], teacher_forced: [String: Teacher]
  static func load(_ model: String = "flux2-klein-4b") throws -> Fixtures {
    try JSONDecoder().decode(
      Self.self,
      from: uniqueJSON(Data(contentsOf: fixtureRoot.appendingPathComponent(model + ".json"))))
  }
}

func floats(_ data: Data, _ dtype: String) throws -> [Float] {
  let result: [Float]
  switch dtype {
  case "F32": result = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
  case "BF16": result = data.withUnsafeBytes { $0.bindMemory(to: UInt16.self).map(wide) }
  default: throw Failure("expected float tensor")
  }
  guard result.allSatisfy(\.isFinite) else { throw Failure("nonfinite tensor") }
  return result
}

struct References {
  struct Manifest: Decodable {
    struct File: Decodable { let bytes: Int, sha256: String }
    let files: [String: File]
  }
  let bf16: SafeFile, fp32: SafeFile, fixture: Fixtures.Case
  init(_ root: URL, _ fixture: Fixtures.Case, qManifest: String? = nil) throws {
    self.fixture = fixture
    let data = try Data(contentsOf: root.appendingPathComponent("manifest.json"))
    let m: Manifest
    if let qManifest {
      guard digest(data) == qManifest else { throw Failure("invalid Qwen manifest") }
      m = Manifest(
        files: try JSONDecoder().decode([String: Manifest.File].self, from: uniqueJSON(data)))
    } else {
      guard
        [
          "7996601d271a67878815cf21d20ccc17ab1d14c7ef2cba6c1d338c466c8b6aba",
          "2f35b67b566b322ca77f7de223eabfa32f5a5b91fe4adbae117e205bc2481264",
        ].contains(digest(data))
      else { throw Failure("unapproved G3a manifest") }
      m = try JSONDecoder().decode(Manifest.self, from: uniqueJSON(data))
    }
    func load(_ path: String) throws -> SafeFile {
      let url = root.appendingPathComponent(path)
      guard let file = m.files[path] else { throw Failure("unknown reference") }
      let isolated = try IsolatedFile(url, expectedSize: file.bytes)
      guard try isolated.hash() == file.sha256 else {
        throw Failure("wrong reference file \(path)")
      }
      return try SafeFile(isolated)
    }
    let path =
      qManifest == nil
      ? fixture.reference_tensor_file
      : fixture.reference_tensor_file.split(separator: "/").dropFirst().joined(separator: "/")
    guard m.files[path]?.sha256 == fixture.reference_tensor_file_sha256 else {
      throw Failure("reference digest mismatch")
    }
    bf16 = try load(path)
    let witness = path.replacingOccurrences(of: "bf16/", with: "fp32/")
    guard witness != path else { throw Failure("invalid witness path") }
    fp32 = try load(witness)
  }
  private func read(_ name: String, witness: Bool) throws -> (Data, String) {
    let file = witness ? fp32 : bf16
    guard let meta = fixture.stages[name], let entry = file.entries[name],
      let type = ["bfloat16": "BF16", "float32": "F32", "int64": "I64", "bool": "BOOL"][
        witness ? meta.witness_dtype ?? "" : meta.dtype],
      entry.spec == Spec(dtype: type, shape: meta.shape)
    else { throw Failure("wrong reference metadata for \(name)") }
    let d = try file.read(name)
    if !witness, let hash = meta.sha256, hash != digest(d) {
      throw Failure("bad stage digest \(name)")
    }
    return (d, type)
  }
  func data(_ name: String, witness: Bool = false) throws -> Data {
    let (d, type) = try read(name, witness: witness)
    if type != "I64" && type != "BOOL" { _ = try floats(d, type) }
    return d
  }
  func values(_ name: String, witness: Bool = false) throws -> [Float] {
    let (d, type) = try read(name, witness: witness)
    return try floats(d, type)
  }
}

let metricNames = [
  "max_absolute", "rmse", "cosine_distance", "max_channel_relative_l2", "p99_channel_relative_l2",
]
struct Bars {
  var values = [String: [String: Double]]()
  let floor: Double
  init(_ model: String = "flux2-klein-4b") throws {
    let text = try String(contentsOfFile: "docs/validation/tolerances.toml", encoding: .utf8)
    var group = ""
    var frozen = Set<String>()
    var schema = ""
    var norm: Double?
    for line in text.split(separator: "\n") {
      let s = line.prefix(while: { $0 != "#" }).trimmingCharacters(in: .whitespaces)
      if s.isEmpty { continue }
      if s.first == "[" {
        group = String(s.dropFirst().dropLast())
        continue
      }
      let p = s.split(separator: "=", maxSplits: 1).map { $0.trimmingCharacters(in: .whitespaces) }
      guard p.count == 2 else { continue }
      if p[0] == "status" && p[1] == "\"frozen\"" { frozen.insert(group) }
      if group.isEmpty {
        if p[0] == "schema_version" { schema = p[1] }
        if p[0] == "channel_norm_floor" { norm = Double(p[1]) }
      }
      if (group.hasPrefix(model + ".") || group.hasPrefix("teacher_forced." + model + "."))
        && metricNames.contains(p[0])
      {
        guard let value = Double(p[1]), value.isFinite, value >= 0,
          values[group, default: [:]].updateValue(value, forKey: p[0]) == nil
        else { throw Failure("bad bar \(group)") }
      }
    }
    guard schema == "8", frozen.contains(""), let norm, norm > 0,
      values.count == (model == "z-image-turbo" ? 43 : 35),
      values.allSatisfy({ key, v in
        v.count == 5 && (!key.hasPrefix("teacher_forced.") || frozen.contains(key))
      })
    else { throw Failure("unrecognized frozen bars") }
    floor = norm
  }
}

func metrics(
  _ a: [Float], _ b: [Float], shape: [Int], axis: Int, floor: Double, mean: Bool = false,
  cosineFloor: Bool = false
)
  throws -> [String:
  Double]
{
  guard shape.indices.contains(axis), a.count == b.count, a.count == shape.reduce(1, *), !a.isEmpty
  else { throw Failure("metric shape mismatch") }
  let stride = shape.dropFirst(axis + 1).reduce(1, *)
  let channels = shape[axis]
  var e = Array(repeating: 0.0, count: channels)
  var n = e
  var absolute = 0.0
  var peak = 0.0
  var xy = 0.0
  var xx = 0.0
  var yy = 0.0
  var total = 0.0
  for i in a.indices {
    let x = Double(a[i])
    let y = Double(b[i])
    let d = abs(x - y)
    let j = i / stride % channels
    absolute += d
    peak = max(peak, d)
    xy += x * y
    xx += x * x
    yy += y * y
    total += d * d
    e[j] += d * d
    n[j] += y * y
  }
  guard total.isFinite, total == 0 || cosineFloor || (xx > 0 && yy > 0) else {
    throw Failure("nonfinite or undefined cosine")
  }
  let cosine =
    total == 0 ? 0 : min(2, max(0, 1 - xy / max(cosineFloor ? floor : 0, sqrt(xx) * sqrt(yy))))
  let relative = e.indices.map { sqrt(e[$0]) / max(floor, sqrt(n[$0])) }.sorted()
  let p = Double(channels - 1) * 0.99
  let l = Int(p)
  let h = Int(p.rounded(.up))
  let q = relative[l] + (p - Double(l)) * (relative[h] - relative[l])
  var result = Dictionary(
    uniqueKeysWithValues: zip(
      metricNames, [peak, sqrt(total / Double(a.count)), cosine, relative[channels - 1], q]))
  if mean { result["mean_absolute"] = absolute / Double(a.count) }
  return result
}
