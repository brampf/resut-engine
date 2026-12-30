import Foundation
import ResutEngine
import ResutMetal

import struct ResutContracts.EffectiveSettings
import struct ResutContracts.Event

package final class KleinGenerator: Generator {
  private var model: KleinModel?
  private var tokenizer: Tokenizer?
  private var pipeline: Pipeline?
  private let snapshot: Snapshot
  package init(_ files: ModelFiles) { snapshot = Snapshot(files) }
  package func load(checkpoint: () throws -> Void) throws {
    try checkpoint()
    let model = try KleinModel(snapshot)
    for key in ["text_encoder", "transformer"] {
      try model.prepare(key)
      try checkpoint()
    }
    tokenizer = try snapshot.tokenizer()
    self.model = model
  }
  package func generate(
    _ prompt: String, _ settings: EffectiveSettings, trace: Trace?,
    checkpoint: (Event?) throws -> Void
  ) throws
    -> Data
  {
    guard let model, let tokenizer else { throw Failure("missing Klein model") }
    let geo = try Geometry(settings.width, settings.height)
    let steps = settings.steps
    guard let seed = UInt64(settings.seed, radix: 16) else { throw Failure("invalid seed") }
    if pipeline?.geometry.width != geo.width || pipeline?.geometry.height != geo.height {
      pipeline = Pipeline(model, geo)
    }
    guard let p = pipeline else { throw Failure("missing Klein pipeline") }
    p.timings = [:]
    #if Telemetry
      var started = milliseconds()
      func boundary(_ name: String, _ key: String? = nil) {
        trace?.stage(
          name, milliseconds() - started, deviceMS: key.flatMap { p.timings[$0 + "_gpu_ms"] })
      }
    #endif
    #if Diagnostics
      func sample(_ stage: String, _ tensor: Tensor, step: Int? = nil) {
        guard let trace, trace.diagnostics else { return }
        let bf16 = tensor.type == .bFloat16
        let values = (0..<min(256, tensor.count)).map { i in
          bf16
            ? Float(
              bitPattern: UInt32(tensor.pointer.load(fromByteOffset: i * 2, as: UInt16.self)) << 16)
            : tensor.pointer.load(fromByteOffset: i * 4, as: Float.self)
        }
        trace.tensor(
          stage, tensor.shape, bf16, values, step: step, last: step == nil || step == steps)
      }
    #endif
    let tokens = tokenizer.encode(prompt)
    let schedule = try Schedule(geo, steps)
    try checkpoint(nil)
    var noise: Tensor?
    let text = try p.text(tokens) {
      _ = try p.rotary(text: false)
      noise = try p.gpu.tensor(
        [geo.n, 128], .bFloat16, bytes(Noise().samples(seed: seed, count: geo.n * 128)))
    }
    try checkpoint(nil)
    #if Telemetry
      boundary("text_encoder", "text_encoder")
    #endif
    #if Diagnostics
      sample("text_encoder", text)
      if trace?.diagnostics == true {
        p.observeStep = { i, v, x in
          sample("denoiser", v, step: i + 1)
          sample("denoising", x, step: i + 1)
        }
      }
      defer { p.observeStep = nil }
    #endif
    guard let noise else { throw Failure("missing initial noise") }
    var completed = 0
    try checkpoint(Event("denoiser", 0, steps))
    #if Telemetry
      started = milliseconds()
    #endif
    let (latent, _) = try p.denoise(
      noise, text, schedule, checkpoint: { try checkpoint(nil) },
      completed: { deviceMS in
        completed += 1
        #if Telemetry
          trace?.stage(
            String(format: "denoising_step_%02d", completed), milliseconds() - started,
            deviceMS: deviceMS)
        #endif
        try checkpoint(Event("denoiser", completed, steps))
        #if Telemetry
          started = milliseconds()
        #endif
      }, whileRunning: { try p.prepare("vae") })
    try checkpoint(nil)
    let decoded = try p.decode(latent, packed: true)
    #if Telemetry
      boundary("vae", "vae_decode")
      trace?.allocated(p.gpu.device.currentAllocatedSize)
    #endif
    #if Diagnostics
      sample("vae", decoded)
    #endif
    try checkpoint(Event("png"))
    #if Telemetry
      started = milliseconds()
      defer { boundary("png") }
    #endif
    return try RGB(geo, pixels(floats(decoded.data(), "BF16"))).png()
  }
}
