import Foundation
import Testing
import struct ResutContracts.BundleSpec
@testable import ResutModels

@Test func recoverWitnessSamples() throws {
  for z in [false, true] {
    let v: [Float] = [2, -4]
    let step = try WitnessStep(next: [1, 3], velocity: v, delta: -0.5, z: z, recorded: nil)
    #expect(step.sample == [2, 1])
    #expect(step.prediction == (z ? [-2, 4] : v))
    #expect(step.recoveryError == nil)
    let equal = try WitnessStep(next: [1, 3], velocity: v, delta: 0, z: z, recorded: [1, 3])
    #expect(equal.sample == [1, 3])
    #expect(equal.recoveryError == 0)
  }
  // Prefer the actual predecessor when rounding discarded a low bit.
  let x = Float(1).nextUp
  let step = try WitnessStep(next: [2], velocity: [-2], delta: -0.5, z: false, recorded: [x])
  #expect(step.sample == [x])
  #expect(step.recoveryError == x.ulp)
  for v: [Float] in [[], [2], [.infinity], [.nan]] {
    #expect(throws: (any Error).self) {
      try WitnessStep(next: [2], velocity: v, delta: -0.5, z: false, recorded: [x])
    }
  }
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["RESUT_REFERENCE"] != nil
  && ProcessInfo.processInfo.environment["RESUT_GPU_TESTS"] != "1"))
func recordedWitnessRecovery() throws {
  let path = try #require(ProcessInfo.processInfo.environment["RESUT_REFERENCE"])
  for bundle in BundleSpec.all {
    let model = bundle.pipeline
    let root = URL(fileURLWithPath: path).appendingPathComponent(model).resolvingSymlinksInPath()
    let names: [String]
    if bundle.qwen {
      names = try Array(JSONDecoder().decode(QFixtures.self,
        from: Data(contentsOf: fixtureRoot.appendingPathComponent(model + "-inputs.json"))).cases.keys)
    } else if bundle.flux3 {
      names = try Array(FluxFixtures.load().cases.keys)
    } else {
      names = try Array(Fixtures.load(model).cases.keys)
    }
    var largest: Float = 0
    var expected = 0
    var checks = 0, predecessors = 0
    var predecessorMax: Float = 0
    for name in names.sorted() {
      let ref = try References.load(bundle, root, name)
      let f = ref.fixture
      let g = try Geometry(f.inputs.width, f.inputs.height)
      let sigmas = try bundle.flux3 ? FluxSchedule().sigmas
        : Schedule(g, f.steps, z: f.z, qwen: bundle.qwen).sigmas
      #expect(try ref.values("sigmas", witness: true) == sigmas)
      for i in 0..<f.steps where f.stages[String(format: "scheduler_%02d", i)] != nil {
        expected += 1
        let step = try ref.witnessStep(i, sigmas: sigmas)
        let key = bundle.qwen ? "denoiser_input" : "denoiser_input_hidden_states"
        let input = try ref.values(key + String(format: "_%02d", i), witness: true)
        try #require(step.sample == input, "Wrong denoiser sample at step \(i)")
        if let error = step.recoveryError {
          if i > 0 && f.stages[String(format: "scheduler_%02d", i - 1)] != nil {
            predecessors += 1
            predecessorMax = max(predecessorMax, error)
          }
          largest = max(largest, error)
          checks += 1
        }
      }
    }
    #expect(!names.isEmpty && checks == expected && checks >= names.count)
    print("\(model) checked \(predecessors) previous scheduler outputs, max \(predecessorMax)")
    print("\(model) checked \(checks) recorded states, max absolute recovery error \(largest)")
  }
}
