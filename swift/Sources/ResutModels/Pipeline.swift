import Foundation
import MetalPerformanceShadersGraph
import ResutMetal

func phases(_ positions: [Int64], half: Int, base: Float) -> ([Float], [Float]) {
  let freq = (0..<half).map { powf(base, -Float($0) / Float(half)) }
  var c = [Float]()
  var s = [Float]()
  for p in positions {
    for f in freq {
      let a = Float(p) * f
      c.append(cosf(a))
      s.append(sinf(a))
    }
  }
  return (c, s)
}
func timeFeatures(_ model: UInt16) -> Data {
  let time = rounded(wide(model) * 1000)
  let a = (0..<128).map { time * powf(10000, -Float($0) / 128) }
  return bytes((a.map { cosf($0) } + a.map { sinf($0) }).map(bf))
}

// A session belongs to one geometry. Compiled graphs retain placeholders only.
// No weight views or intermediate tensors survive a stage through this cache.
final class Pipeline {
  let gpu: Runtime, snapshot: Snapshot, geometry: Geometry
  var blocks = [String: Block]()
  var timings = [String: Double]()
  var maxMapped = 0, maxMetal = 0
  init(_ snapshot: Snapshot, _ geometry: Geometry) throws {
    gpu = try Runtime()
    self.snapshot = snapshot
    self.geometry = geometry
  }
  func stage<T>(_ name: String, _ component: String, _ run: (Weights) throws -> T) throws -> T {
    let start = milliseconds()
    return try autoreleasepool {
      let weights = try Weights(gpu, snapshot, component)
      maxMapped = max(maxMapped, weights.mapped)
      let value = try run(weights)
      maxMetal = max(maxMetal, gpu.device.currentAllocatedSize)
      timings[name + "_wall_ms", default: 0] += milliseconds() - start
      return value
    }
  }
  func submit(_ name: String, _ body: (MPSCommandBuffer) throws -> Void) throws {
    timings[name + "_gpu_ms", default: 0] += try gpu.submit(body)
  }
  func block(_ id: String, _ w: Weights, _ prefix: String, _ build: (Graph) throws -> [Node]) throws
    -> Block
  {
    if let b = blocks[id] { return b }
    var shapes = [String: [Int]]()
    for (key, t) in w.tensors where key.hasPrefix(prefix) {
      shapes[String(key.dropFirst(prefix.count))] = t.shape
    }
    let graph = Graph(shapes)
    let targets = try build(graph)
    let b = try Block(gpu, graph.g, graph.feeds, targets)
    blocks[id] = b
    return b
  }
  func text(_ tokens: Tokens) throws -> Tensor {
    guard tokens.ids.count == 512, tokens.mask.count == 512,
      tokens.ids.allSatisfy({ (0..<151936).contains($0) }), tokens.mask.first == 1,
      tokens.mask.allSatisfy({ $0 == 0 || $0 == 1 })
    else { throw Failure("invalid conditioning") }
    return try stage("text_encoder", "text_encoder") { w in
      let layer = try block("qwen", w, "model.layers.0.") { try $0.qwen() }
      let join = try block("taps", w, "") { g in
        [g.cat((0..<3).map { g.input("tap\($0)", [512, 2560]) }, 1)]
      }
      let (c, s) = phases((0..<512).map(Int64.init), half: 64, base: 1e6)
      let mask: [UInt16] = (0..<512 * 512).map {
        $0 % 512 <= $0 / 512 && tokens.mask[$0 % 512] == 1 ? 0 : 0xff80
      }
      var args = try [
        "mask": gpu.tensor([1, 1, 512, 512], .bFloat16, bytes(mask)),
        "cos": gpu.tensor([512, 64], .bFloat16, bytes(c.map(bf))),
        "sin": gpu.tensor([512, 64], .bFloat16, bytes(s.map(bf))),
      ]
      let ids = try gpu.tensor([512], .uInt32, bytes(tokens.ids.map(UInt32.init)))
      let output = try gpu.tensor([512, 7680])
      let pair = try (0..<2).map { _ in try gpu.tensor([512, 2560]) }
      try submit("text_encoder") { cb in
        try gpu.dispatch(
          cb, "embedding", [w.get("model.embed_tokens.weight"), ids, pair[0]], [2560],
          count: 512 * 2560)
        var state = pair[0]
        var taps = [String: Tensor]()
        for i in 0..<27 {
          args["x"] = state
          let tap = (i + 1) % 9 == 0
          let dst = try tap ? gpu.tensor([512, 2560]) : pair[(i + 1) % 2]
          try layer.encode(cb, args, [dst]) { try w.get("model.layers.\(i)." + $0) }
          state = dst
          if tap { taps["tap\(i/9)"] = state }
        }
        try join.encode(cb, taps, [output], weight: w.get)
      }
      return output
    }
  }
  struct Prediction {
    let latent: Tensor, text: Tensor, time: UInt16
  }
  func denoise(
    _ noise: Tensor, _ conditioning: Tensor, _ schedule: Schedule, capture: Bool = false,
    forced: [Int: Prediction] = [:], trajectory: Bool = true
  ) throws -> (Tensor, [String: Tensor]) {
    try stage("denoiser", "transformer") { w in
      let geo = geometry
      let n = geo.n + 512
      let start = try block("start", w, "") { try $0.start(geo.n) }
      let dual = try block("dual", w, "transformer_blocks.0.") { try $0.dual(n) }
      let joint = try block("joint", w, "single_transformer_blocks.0.attn.") { try $0.joint(n) }
      let last = try block("last", w, "") { try $0.last(geo.n) }
      let (c, s) = phases(geo.text + geo.image, half: 16, base: 2000)
      let mods = try gpu.tensor([17, 3072])
      var args = try [
        "mods": mods, "cos": gpu.tensor([n, 64, 1], .float32, bytes(c)),
        "sin": gpu.tensor([n, 64, 1], .float32, bytes(s)),
      ]
      let states = try [gpu.tensor([n, 3072]), gpu.tensor([n, 3072])]
      let velocity = try gpu.tensor([geo.n, 128])
      let samples = try [gpu.tensor([geo.n, 128]), gpu.tensor([geo.n, 128])]
      var current = noise
      var observed = [String: Tensor]()
      try submit("denoiser") { cb in
        func predict(_ p: Prediction, _ dst: Tensor) throws {
          let t = try gpu.tensor([1, 256], .bFloat16, timeFeatures(p.time))
          try start.encode(
            cb, ["time": t, "text": p.text, "latent": p.latent], [states[0], mods], weight: w.get)
          for i in 0..<25 {
            args["x"] = states[i % 2]
            let prefix =
              i < 5 ? "transformer_blocks.\(i)." : "single_transformer_blocks.\(i-5).attn."
            try (i < 5 ? dual : joint).encode(cb, args, [states[(i + 1) % 2]]) {
              try w.get(prefix + $0)
            }
          }
          try last.encode(cb, ["x": states[1], "mods": mods], [dst], weight: w.get)
        }
        for i in schedule.times.indices {
          let key = String(format: "%02d", i)
          if let input = forced[i] {
            let result = try gpu.tensor([geo.n, 128])
            try predict(input, result)
            observed["teacher.denoiser_" + key] = result
          }
          if !trajectory { continue }
          let v = try capture ? gpu.tensor([geo.n, 128]) : velocity
          try predict(
            Prediction(latent: current, text: conditioning, time: schedule.modelTime(i)), v)
          let dst = try capture ? gpu.tensor([geo.n, 128]) : samples[i % 2]
          try gpu.dispatch(
            cb, "euler", [current, v, dst],
            [(schedule.sigmas[i + 1] - schedule.sigmas[i]).bitPattern], count: dst.count)
          if capture {
            observed["denoiser_" + key] = v
            observed["scheduler_" + key] = dst
          }
          current = dst
        }
      }
      return (current, observed)
    }
  }
}
