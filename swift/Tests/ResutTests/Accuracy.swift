import Foundation
import Testing

@testable import ResutModels

@Test func accuracyVerdict() {
  for (engine, reference, pass, bits): (Double, Double, Bool, Double?) in [
    (1, 1, true, 0), (1, 4, true, 2), (2, 1, false, -1),
    (0, 0, true, nil), (0, 1, true, nil), (1, 0, false, nil),
  ] {
    let result = StageAccuracy("test", engine: engine, reference: reference)
    #expect(result.pass == pass)
    #expect(result.bits == bits)
  }
  #expect(!StageAccuracy("test", engine: 1.0.nextUp, reference: 1).pass)
  #expect(!StageAccuracy("test", engine: 1, reference: 2, withinLimits: false).pass)
  for bad: Double in [.nan, .infinity, -.infinity, -1] {
    for result in [
      StageAccuracy("test", engine: bad, reference: 1),
      StageAccuracy("test", engine: 0, reference: bad),
    ] {
      #expect(!result.pass)
      #expect(result.bits == nil)
    }
  }
}

@Test func accuracyReplay() throws {
  let first = StageAccuracy("text_encoder", engine: 1, reference: 2)
  let middle = StageAccuracy("scheduler_00", engine: 4, reference: 1)
  let final = StageAccuracy("final_image", engine: 1, reference: 8)
  let expected: Set<String> = ["text_encoder", "scheduler_00", "final_image"]
  let summary = try AccuracySummary([first, middle, final], expected: expected)
  #expect(!summary.pass)
  #expect(summary.failed == ["scheduler_00"])
  let row = summary.row("pear")
  #expect(row["weakest_stage"] as? String == "scheduler_00")
  #expect(row["weakest_bits"] as? Double == -2)
  #expect(row["accuracy_bits"] as? Double == 3)
  for incomplete in [[first, final], [first, middle], [first, first, final], [first, middle, final, final]] {
    #expect(throws: (any Error).self) { try AccuracySummary(incomplete, expected: expected) }
  }
}

@Test func accuracyWithoutFiniteBits() throws {
  let exact = StageAccuracy("final_image", engine: 0, reference: 0)
  let expected: Set<String> = ["vae_decode", "final_image"]
  for reference: Double in [0, 2] {
    let decoder = StageAccuracy("vae_decode", engine: 1, reference: reference)
    let summary = try AccuracySummary([exact, decoder], expected: expected)
    #expect(summary.pass == (reference > 0))
    let row = summary.row("boat")
    #expect(JSONSerialization.isValidJSONObject(row))
    #expect(row["accuracy_bits"] == nil)
    #expect(row["weakest_stage"] as? String == "vae_decode")
    #expect((row["weakest_bits"] == nil) == (reference == 0))
  }
}
