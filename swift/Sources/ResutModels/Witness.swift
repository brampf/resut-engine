import Foundation
import MetalPerformanceShadersGraph
import ResutMetal

// Both stages start at sample. The scheduler consumes the witness prediction,
// never the output of the denoiser being measured.
struct StepInputs {
  let sample, prediction: Tensor
}

struct WitnessStep {
  let sample, prediction: [Float]
  let recoveryError: Float?

  init(next: [Float], velocity: [Float], delta: Float, z: Bool, recorded: [Float]?) throws {
    guard !next.isEmpty, next.count == velocity.count, recorded == nil || recorded?.count == next.count,
      delta.isFinite
    else { throw Failure("invalid witness step") }
    // velocity is already signed. zStep takes the raw BF16 prediction and negates it.
    prediction = z ? velocity.map { -$0 } : velocity
    var recovered = next
    var largest: Float = 0
    for j in next.indices {
      let term = delta * velocity[j]
      let x = next[j] - term
      guard x.isFinite else { throw Failure("invalid recovered sample") }
      recovered[j] = x
      if let recorded {
        // The forward addition and its inverse each round once in FP32.
        let error = abs(x - recorded[j])
        guard error <= (next[j].ulp + x.ulp) / 2 else {
          throw Failure("witness recovery exceeds FP32 rounding")
        }
        largest = max(largest, error)
      }
    }
    sample = recorded ?? recovered
    recoveryError = recorded == nil ? nil : largest
  }
}

extension References {
  func witnessStep(_ i: Int, sigmas: [Float]) throws -> WitnessStep {
    guard i >= 0, i < sigmas.count - 1 else { throw Failure("invalid witness index") }
    let previous = i == 0 ? "initial_noise" : String(format: "scheduler_%02d", i - 1)
    let suffix = String(format: "_%02d", i)
    // Current recordings also include the exact pre-update sample at sparse steps.
    // Prefer it to an inverse with a possible rounding error.
    let input = "scheduler_input" + suffix
    let recorded = try fixture.stages[input] == nil ? nil : values(input, witness: true)
    let prior = try i == 0 || fixture.stages[previous] != nil ? values(previous, witness: true) : nil
    if let recorded, let prior, recorded != prior {
      throw Failure("inconsistent witness sample at step \(i)")
    }
    let step = try WitnessStep(
      next: values("scheduler" + suffix, witness: true),
      velocity: values("velocity" + suffix, witness: true),
      delta: sigmas[i + 1] - sigmas[i], z: fixture.z,
      recorded: prior ?? recorded)
    guard try step.prediction == values("denoiser" + suffix, witness: true) else {
      throw Failure("wrong witness velocity sign at step \(i)")
    }
    return step
  }
}

extension Pipeline {
  func witnessTensor(_ values: [Float], _ shape: [Int], _ type: MPSDataType) throws -> Tensor {
    let data = type == .float32 ? bytes(values) : bytes(values.map(bf))
    return try gpu.tensor(shape, type, data)
  }

  func witnessInputs(_ ref: References, _ steps: [Int], _ sigmas: [Float]) throws -> [Int: StepInputs] {
    guard try ref.values("sigmas", witness: true) == sigmas else { throw Failure("wrong witness schedule") }
    let klein = model.snapshot.catalog.bundle == .klein
    let shape = z ? geometry.sample : [geometry.n, qwen ? 64 : 128]
    var inputs = [Int: StepInputs]()
    for i in steps {
      let step = try ref.witnessStep(i, sigmas: sigmas)
      inputs[i] = try StepInputs(
        sample: witnessTensor(step.sample, shape, klein ? .bFloat16 : .float32),
        prediction: witnessTensor(step.prediction, z ? geometry.frame : shape,
          klein || z ? .bFloat16 : .float32))
    }
    return inputs
  }
}
