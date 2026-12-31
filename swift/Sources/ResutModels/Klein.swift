import Foundation
import ResutEngine
import ResutMetal

import struct ResutContracts.EffectiveSettings
import struct ResutContracts.Event

package final class ImageGenerator: Generator {
  package var bothBound: Bool { snapshot.qwen && model?.bothBound == true }
  package private(set) var loading = false
  private var model: ResidentModel?
  private var tokenizer: Tokenizer?
  private var pipeline: Pipeline?
  private var captionRows = 0
  private var calibration: FluxCalibration?
  package func resolve(_ settings: inout EffectiveSettings) throws {
    guard settings.optimizations[EffectiveSettings.accelerated] == true, let model else { return }
    if calibration == nil {
      let arena = FluxArena(model.gpu)
      calibration = try arena.calibrate()
    }
    if calibration == .fallback { settings.optimizations.removeValue(forKey: EffectiveSettings.accelerated) }
  }
  private let snapshot: Snapshot
  package init(_ files: ModelFiles) { snapshot = Snapshot(files) }
  package func setBindings(_ policy: BindingPolicy) {
    guard snapshot.qwen, let model else { return }
    model.bindingPolicy = policy
    if policy == .idle {
      pipeline?.dropGraphs()
      model.releaseBindings()
    }
  }
  package func load(checkpoint: () throws -> Void) throws {
    try checkpoint()
    let model = try ResidentModel(snapshot)
    for key in snapshot.stagedMapping ? ["text_encoder"] : ["text_encoder", "transformer"] {
      try model.prepare(key)
      try checkpoint()
    }
    tokenizer = try snapshot.tokenizer()
    loading = snapshot.stagedMapping || (snapshot.z && !snapshot.converted)
    self.model = model
  }
  package func generate(
    _ prompt: String, _ settings: EffectiveSettings, trace: Trace?,
    checkpoint: (Event?) throws -> Void
  ) throws
    -> Data
  {
    #if Telemetry
      var started = milliseconds()
    #endif
    guard let model, let tokenizer else { throw Failure("missing image model") }
    let geo = try Geometry(settings.width, settings.height)
    let flux = snapshot.catalog.bundle.flux3
    let schedule = try flux ? nil : Schedule(geo, settings.steps, z: snapshot.z, qwen: snapshot.qwen)
    let steps = schedule?.evaluations ?? settings.steps
    guard let seed = UInt64(settings.seed, radix: 16) else { throw Failure("invalid seed") }
    let tokens = tokenizer.encode(prompt, flux3: flux)
    let input = try flux ? FluxInput(tokens.ids) : nil
    let rows = input?.ids.count ?? (
      snapshot.qwen
      ? tokens.ids.count : snapshot.z ? tokens.mask.prefix(while: { $0 == 1 }).count : 512)
    if pipeline?.geometry.width != geo.width || pipeline?.geometry.height != geo.height
      || rows != captionRows
    {
      captionRows = rows
      pipeline = Pipeline(model, geo)
    }
    guard let p = pipeline else { throw Failure("missing image pipeline") }
    defer { p.qScratch = nil }  // cancellation between denoising and decode
    #if Telemetry
      p.timings = [:]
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
    try checkpoint(nil)
    var noise: Tensor?
    let text: Tensor
    if let input {
      noise = try p.gpu.tensor([geo.n, 128], .float32, bytes(geo.qNoise(seed, flux3: true).map(wide)))
      text = try p.fluxText(input) { try checkpoint(nil) }
    } else {
      text = try p.text(tokens, generating: true, checkpoint: { try checkpoint(nil) }) {
        noise = try p.initial(Noise(), seed)
      }
    }
    if loading {
      try model.prepare("transformer").wait()
      loading = false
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
    func step(_ deviceMS: Double?) throws {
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
    }
    let latent: Tensor
    if let input {
      let mode = FluxMode(pixels: geo.width * geo.height)
      #if Telemetry
        let outcome = mode == .corrected ? calibration : nil
        trace?.fluxProducts(outcome?.gain ?? 1, fallback: outcome == .fallback)
      #endif
      latent = try p.fluxRun(
        input, text, noise, mode, calibration: calibration, checkpoint: { try checkpoint(nil) }
      ) { i, v, x in
        #if Diagnostics
          p.observeStep?(i, v, x)
        #endif
        #if Profiling
          try step(p.lastDeviceMS)
        #else
          try step(nil)
        #endif
      }
    } else {
      guard let schedule else { throw Failure("missing schedule") }
      (latent, _) = try p.denoise(
        noise, text, schedule, checkpoint: { try checkpoint(nil) },
        completed: step, whileRunning: { try p.prepare("vae") })
    }
    try checkpoint(nil)
    let decoded = try p.decode(latent, packed: true) { try checkpoint(nil) }
    #if Telemetry
      boundary("vae", "vae_decode")
      trace?.allocated(p.gpu.device.currentAllocatedSize)
    #endif
    #if Diagnostics
      sample("vae", decoded)
    #endif
    #if Telemetry
      started = milliseconds()
    #endif
    let rgb = try flux
      ? RGB(flux3: geo, floats(decoded.data(), "F32"))
      : RGB(geo, p.imagePixels(decoded), qwen: p.qwen)
    #if Telemetry
      boundary("pixels")
    #endif
    try checkpoint(Event("png"))
    #if Telemetry
      started = milliseconds()
      defer { boundary("png") }
    #endif
    return try rgb.png()
  }
}
