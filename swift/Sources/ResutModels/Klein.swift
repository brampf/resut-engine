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
    _ prompt: String, _ settings: EffectiveSettings, checkpoint: (Event?) throws -> Void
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
    guard let noise else { throw Failure("missing initial noise") }
    var completed = 0
    try checkpoint(Event("denoiser", 0, steps))
    let (latent, _) = try p.denoise(
      noise, text, schedule, checkpoint: { try checkpoint(nil) },
      completed: {
        completed += 1
        try checkpoint(Event("denoiser", completed, steps))
      }, whileRunning: { try p.prepare("vae") })
    try checkpoint(nil)
    let decoded = try p.decode(latent, packed: true)
    try checkpoint(Event("png"))
    return try RGB(geo, pixels(floats(decoded.data(), "BF16"))).png()
  }
}
