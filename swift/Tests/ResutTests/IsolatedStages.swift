import Foundation
import Testing

@testable import ResutModels

@Test func isolatedReferences() throws {
  let fixtures = try Fixtures.load()
  let table = try StageReferences.load(fixtures)
  #expect(Set(table.cases.keys) == ["pear", "boat", "pitcher"])
  for (name, stages) in table.cases {
    let f = try #require(fixtures.cases[name])
    #expect(table.capture_sha256[name] == f.reference_tensor_file_sha256)
    #expect(Set(stages.keys) == Coverage.teacher)
    for (key, recordings) in stages {
      let teacher = try #require(fixtures.teacher_forced[key])
      let meta = try #require(f.stages[key])
      #expect(Set(recordings.keys) == ["mlx32", "swift32"])
      for r in recordings.values {
        #expect(r.bytes == 4 * meta.shape.reduce(1, *))
        #expect(Set(r.rust_0_5_1.keys) == ["mean_absolute", "rmse", "cosine_distance"])
        #expect(r.rust_0_5_1.values.allSatisfy { $0.isFinite && $0 >= 0 })
      }
      if key.hasPrefix("scheduler_") {
        #expect(teacher.step_index == Int(key.suffix(2)))
      }
      for input in teacher.inputs.values { #expect(f.stages[input]?.sha256 != nil) }
    }
  }
}

@Test func isolatedLimits() {
  let limits = ["mean_absolute": 0.1, "rmse": 0.2, "cosine_distance": 0.03]
  var actual = limits
  actual["max_absolute"] = 100
  #expect(StageReferences.passes(actual, limits))
  for (key, value) in limits {
    var changed = limits
    changed[key] = value.nextUp
    #expect(!StageReferences.passes(changed, limits))
    #expect(StageReferences.passes(limits, changed))
    for bad: Double? in [nil, .nan, .infinity, -.infinity, -1] {
      changed[key] = bad
      #expect(!StageReferences.passes(changed, limits))
      #expect(!StageReferences.passes(limits, changed))
    }
  }
}

@Test func isolatedRecording() throws {
  let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: file) }
  let data = bytes([Float(1), -2])
  let r = StageReferences.Recording(bytes: data.count, sha256: digest(data), rust_0_5_1: [:])
  #expect(throws: (any Error).self) { try r.read(file) }
  try data.write(to: file)
  #expect(try r.read(file) == [1, -2])
  try bytes([Float(1), 2]).write(to: file)
  #expect(throws: (any Error).self) { try r.read(file) }
  try (data + Data([0])).write(to: file)
  #expect(throws: (any Error).self) { try r.read(file) }
  let invalid = bytes([Float.nan, 0])
  try invalid.write(to: file)
  let bad = StageReferences.Recording(bytes: invalid.count, sha256: digest(invalid), rust_0_5_1: [:])
  #expect(throws: (any Error).self) { try bad.read(file) }
}
