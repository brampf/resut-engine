import Foundation
import ResutMetal

typealias Distances = [String: Double]

// Keep the three decision metrics separate from the reported diagnostics.
func teacherPass(_ swift: Distances, _ rust: Distances) throws -> Bool {
  let keys = Set(metricNames + ["mean_absolute"])
  for row in [swift, rust] {
    guard Set(row.keys) == keys, row.values.allSatisfy({ $0.isFinite && $0 >= 0 })
    else { throw Failure("incomplete or invalid teacher metrics") }
  }
  return ["mean_absolute", "rmse", "cosine_distance"].allSatisfy {
    swift[$0, default: .infinity] <= rust[$0, default: -.infinity]
  }
}

struct TeacherEvidence {
  let dir: URL
  let identity: [String: String]
  let length: Int

  init(
    _ name: String, _ stage: String, _ f: Fixtures.Case,
    root: URL = URL(fileURLWithPath: "build/teacher")
  ) throws {
    guard Coverage.teacher.contains(stage), let meta = f.stages[stage] else {
      throw Failure("unknown teacher evidence")
    }
    length = try Spec(dtype: "F32", shape: meta.shape).byteCount()
    dir = root.appendingPathComponent(name).appendingPathComponent(stage)
    identity = try [
      "case": name, "stage": stage, "capture": f.reference_tensor_file_sha256,
      "snapshot": digest(Data(contentsOf: URL(fileURLWithPath: Snapshot.manifest))),
      "fixture": digest(
        Data(contentsOf: fixtureRoot.appendingPathComponent("flux2-klein-4b.json"))),
    ]
  }

  func receipt(_ mode: String, _ data: Data, _ run: String) -> [String: String] {
    identity.merging(["mode": mode, "run": run, "data": digest(data)]) { _, new in new }
  }

  // Recompute both sides from the tensors. Never trust a saved pass flag or
  // a table of distances from an earlier Swift executable.
  func load(_ expectedRun: String? = nil) throws -> (
    rust: [Float], mlx32: [Float], swift32: [Float]
  ) {
    var run = expectedRun
    func dump(_ mode: String) throws -> [Float] {
      let data = try Data(contentsOf: dir.appendingPathComponent(mode + ".f32"))
      let json = try Data(contentsOf: dir.appendingPathComponent(mode + ".json"))
      let record = try JSONDecoder().decode([String: String].self, from: uniqueJSON(json))
      if run == nil { run = record["run"] }
      guard let run, UUID(uuidString: run) != nil, data.count == length,
        record == receipt(mode, data, run)
      else { throw Failure("stale or invalid teacher dump " + mode) }
      return try floats(data, "F32")
    }
    return try (dump("rust"), dump("mlx32"), dump("swift32"))
  }

  func evaluate(
    _ swift: [Float], _ reference: [Float], _ meta: Fixtures.Meta, _ floor: Double,
    run: String? = nil
  ) throws -> (fields: [String: Any], pass: Bool) {
    guard let axis = meta.channel_axis else { throw Failure("missing teacher channel axis") }
    let data = try load(run)
    func distance(_ a: [Float], _ b: [Float]) throws -> Distances {
      try metrics(a, b, shape: meta.shape, axis: axis, floor: floor, mean: true)
    }
    let candidates = ["reference": reference, "rust": data.rust, "swift": swift]
    var fields: [String: Any] = ["swift32_vs_mlx32": try distance(data.swift32, data.mlx32)]
    var pass = true
    for (name, witness) in [("swift32", data.swift32), ("mlx32", data.mlx32)] {
      let rows = try candidates.mapValues { try distance($0, witness) }
      let ok = try teacherPass(rows["swift"] ?? [:], rows["rust"] ?? [:])
      fields[name] = rows
      pass = pass && ok
    }
    fields["teacher"] = try [
      "rust": distance(data.rust, reference), "swift": distance(swift, reference),
    ]
    return (fields, pass)
  }
}
