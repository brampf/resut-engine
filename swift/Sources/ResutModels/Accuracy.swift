import Foundation
import ResutMetal

struct StageAccuracy {
  let stage: String
  let pass: Bool
  let bits: Double?
  fileprivate var rank: Double { bits ?? (pass ? .infinity : -.infinity) }

  init(_ stage: String, engine: Double, reference: Double, withinLimits: Bool = true) {
    self.stage = stage
    let valid = engine.isFinite && reference.isFinite && engine >= 0 && reference >= 0
    pass = valid && engine <= reference && withinLimits
    guard valid, engine > 0, reference > 0 else {
      bits = nil
      return
    }
    let ratio = reference / engine
    bits = ratio.isFinite && ratio > 0 ? log2(ratio) : log2(reference) - log2(engine)
  }
}

struct AccuracySummary {
  let final: StageAccuracy
  let weakest: StageAccuracy
  let failed: [String]
  var pass: Bool { failed.isEmpty }

  init(_ stages: [StageAccuracy], expected: Set<String>) throws {
    guard stages.count == expected.count, Set(stages.map(\.stage)) == expected,
      let final = stages.first(where: { $0.stage == "final_image" }),
      let weakest = stages.min(by: { $0.rank < $1.rank })
    else { throw Failure("incomplete reference replay") }
    self.final = final
    self.weakest = weakest
    failed = stages.filter { !$0.pass }.map(\.stage)
  }

  func row(_ name: String) -> [String: Any] {
    var fields: [String: Any] = [
      "case": name, "mode": "accuracy", "pass": pass, "failed": failed,
      "weakest_stage": weakest.stage,
    ]
    fields["accuracy_bits"] = final.bits
    fields["weakest_bits"] = weakest.bits
    return fields
  }
}
