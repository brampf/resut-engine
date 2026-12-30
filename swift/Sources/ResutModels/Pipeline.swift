import Foundation
import MetalPerformanceShadersGraph
import ResutMetal

func phases(
  _ positions: [Int64], half: Int, base: Float, highPrecision: Bool = false,
  reciprocal: Bool = false
) -> (
  [Float], [Float]
) {
  if highPrecision {
    let freq = (0..<half).map { pow(Double(base), -Double($0) / Double(half)) }
    let angles = positions.flatMap { p in freq.map { Double(p) * $0 } }
    return (angles.map { Float(cos($0)) }, angles.map { Float(sin($0)) })
  }
  // R1 Qwen phases match a rounded positive power followed by division.
  let freq = (0..<half).map { i in
    let exponent = Float(i) / Float(half)
    return reciprocal ? 1 / powf(base, exponent) : powf(base, -exponent)
  }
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
func timeFeatures(_ model: UInt16, full: Bool = false) -> Data {
  let time = full ? wide(model) * 1000 : rounded(wide(model) * 1000)
  let a = (0..<128).map { time * powf(10000, -Float($0) / 128) }
  let values = a.map { cosf($0) } + a.map { sinf($0) }
  return full ? bytes(values) : bytes(values.map(bf))
}

// A session belongs to one geometry. Compiled graphs retain placeholders only.
// Precision changes are diagnostic only. Never reuse an executable across variants.
final class Pipeline {
  let gpu: Runtime, snapshot: Snapshot, geometry: Geometry
  var precision = Set<Precision>()
  var roundStageOutputs = false
  var firstLayer: Tensor?
  private var phaseCache = [String: (Tensor, Tensor)]()
  private var weights = [String: Weights]()
  var blocks = [String: Block]()
  var timings = [String: Double]()
  private(set) var mappedBytes = 0
  var maxMetal = 0
  init(_ snapshot: Snapshot, _ geometry: Geometry) throws {
    gpu = try Runtime()
    self.snapshot = snapshot
    self.geometry = geometry
  }
  @discardableResult
  func prepare(_ component: String) throws -> Weights {
    if let w = weights[component] { return w }
    let w = try Weights(gpu, snapshot, component)
    weights[component] = w
    mappedBytes += w.mapped
    return w
  }
  func rotary(text: Bool) throws -> (Tensor, Tensor) {
    let type: MPSDataType = text ? precision.rotary : .float32
    let high = precision.contains(.phases64)
    let reciprocal = text && !precision.contains(.oldQwen)
    let key = "\(text)-\(type.rawValue)-\(high)-\(reciprocal)"
    if let cached = phaseCache[key] { return cached }
    let positions = text ? (0..<512).map(Int64.init) : geometry.text + geometry.image
    let (c, s) = phases(
      positions, half: text ? 64 : 16, base: text ? 1e6 : 2000, highPrecision: high,
      reciprocal: reciprocal)
    func tensor(_ a: [Float]) throws -> Tensor {
      try gpu.tensor(
        text ? [512, 64] : [geometry.n + 512, 64, 1], type,
        type == .float32 ? bytes(a) : bytes(a.map(bf)))
    }
    let pair = try (tensor(c), tensor(s))
    phaseCache[key] = pair
    return pair
  }
  func stage<T>(_ name: String, _ component: String, _ run: (Weights) throws -> T) throws -> T {
    let start = milliseconds()
    return try autoreleasepool {
      let w = try prepare(component)
      let value = try run(w)
      maxMetal = max(maxMetal, gpu.device.currentAllocatedSize)
      timings[name + "_wall_ms", default: 0] += milliseconds() - start
      return value
    }
  }
  func submit(
    _ name: String, whileRunning: () throws -> Void = {}, _ body: (MPSCommandBuffer) throws -> Void
  ) throws {
    let elapsed = try gpu.submit(whileRunning: whileRunning, body)
    timings[name + "_gpu_ms", default: 0] += elapsed
  }
  func block(_ id: String, _ w: Weights, _ prefix: String, _ build: (Graph) throws -> [Node]) throws
    -> Block
  {
    let id = id + ":" + precision.map(\.rawValue).sorted().joined(separator: "+")
    if let b = blocks[id] { return b }
    var shapes = [String: [Int]]()
    for (key, t) in w.tensors where key.hasPrefix(prefix) {
      shapes[String(key.dropFirst(prefix.count))] = t.shape
    }
    let graph = Graph(shapes, precision)
    let targets = try build(graph)
    let b = try Block(gpu, graph.g, graph.feeds, targets)
    blocks[id] = b
    return b
  }
  func text(_ tokens: Tokens, captureFirst: Bool = false, whileRunning: () throws -> Void = {})
    throws -> Tensor
  {
    guard tokens.ids.count == 512, tokens.mask.count == 512,
      tokens.ids.allSatisfy({ (0..<151936).contains($0) }), tokens.mask.first == 1,
      tokens.mask.allSatisfy({ $0 == 0 || $0 == 1 })
    else { throw Failure("invalid conditioning") }
    return try stage("text_encoder", "text_encoder") { w in
      let type = precision.stream
      let layer = try textLayer(w)
      let outputType: MPSDataType = roundStageOutputs ? .bFloat16 : type
      let join = try block("taps", w, "") { g in
        [g.cast(g.cat((0..<3).map { g.input("tap\($0)", [512, 2560], type) }, 1), outputType)]
      }
      let (c, s) = try rotary(text: true)
      let mask: [UInt16] = (0..<512 * 512).map {
        $0 % 512 <= $0 / 512 && tokens.mask[$0 % 512] == 1
          ? 0 : 0xff80
      }
      var args = try [
        "mask": gpu.tensor([1, 1, 512, 512], .bFloat16, bytes(mask)),
        "cos": c, "sin": s,
      ]
      let ids = try gpu.tensor([512], .uInt32, bytes(tokens.ids.map(UInt32.init)))
      let output = try gpu.tensor([512, 7680], outputType)
      let pair = try (0..<2).map { _ in try gpu.tensor([512, 2560], type) }
      try submit("text_encoder", whileRunning: whileRunning) { cb in
        try gpu.dispatch(
          cb, type == .float32 ? "embedding32" : "embedding",
          [w.get("model.embed_tokens.weight"), ids, pair[0]], [2560],
          count: 512 * 2560)
        var state = pair[0]
        var taps = [String: Tensor]()
        for i in 0..<27 {
          args["x"] = state
          let tap = (i + 1) % 9 == 0
          let dst =
            try tap || (captureFirst && i == 0) ? gpu.tensor([512, 2560], type) : pair[(i + 1) % 2]
          try layer(cb, args, dst, "model.layers.\(i).")
          if i == 0 && captureFirst { firstLayer = dst }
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
    forced: [Int: Prediction] = [:], trajectory: Bool = true,
    capturedPhases: (Tensor, Tensor)? = nil, whileRunning: () throws -> Void = {}
  ) throws -> (Tensor, [String: Tensor]) {
    try stage("denoiser", "transformer") { w in
      let type = precision.state
      let geo = geometry
      let n = geo.n + 512
      let solver = trajectory && precision.contains(.solver32)
      let sampleType: MPSDataType = solver ? .float32 : .bFloat16
      let start = try block(solver ? "startFP" : "start", w, "") {
        try $0.start(geo.n, fpLatent: solver)
      }
      let dual = try block("dual", w, "transformer_blocks.0.") { try $0.dual(n) }
      let joint = try jointLayer(w, n)
      let outputType: MPSDataType = roundStageOutputs ? .bFloat16 : type
      let last = try block("last", w, "") { g in try g.last(geo.n).map { g.cast($0, outputType) } }
      let (c, s) = try capturedPhases ?? rotary(text: false)
      let mods = try gpu.tensor([17, 3072], precision.mods)
      var args = ["mods": mods, "cos": c, "sin": s]
      let states = try [
        gpu.tensor([n, 3072], precision.stream), gpu.tensor([n, 3072], precision.stream),
      ]
      let velocity = try gpu.tensor([geo.n, 128])
      let samples = try [
        gpu.tensor([geo.n, 128], sampleType), gpu.tensor([geo.n, 128], sampleType),
      ]
      var current = noise
      var observed = [String: Tensor]()
      try submit("denoiser", whileRunning: whileRunning) { cb in
        if solver {
          current = try gpu.tensor(noise.shape, .float32)
          try gpu.dispatch(cb, "widenSample", [noise, current], [0], count: noise.count)
        }
        func predict(_ p: Prediction, _ dst: Tensor) throws {
          let t = try gpu.tensor([1, 256], type, timeFeatures(p.time, full: type == .float32))
          try start.encode(
            cb, ["time": t, "text": p.text, "latent": p.latent], [states[0], mods], weight: w.get)
          for i in 0..<25 {
            args["x"] = states[i % 2]
            let prefix =
              i < 5 ? "transformer_blocks.\(i)." : "single_transformer_blocks.\(i-5).attn."
            let output = states[(i + 1) % 2]
            if i < 5 {
              try dual.encode(cb, args, [output]) { try w.get(prefix + $0) }
            } else {
              try joint(cb, args, output, prefix)
            }
          }
          try last.encode(cb, ["x": states[1], "mods": mods], [dst], weight: w.get)
        }
        for i in schedule.times.indices {
          let key = String(format: "%02d", i)
          if let input = forced[i] {
            let result = try gpu.tensor([geo.n, 128], outputType)
            try predict(input, result)
            observed["teacher.denoiser_" + key] = result
          }
          if !trajectory { continue }
          let v = try capture ? gpu.tensor([geo.n, 128]) : velocity
          try predict(
            Prediction(latent: current, text: conditioning, time: schedule.modelTime(i)), v)
          let dst = try capture ? gpu.tensor([geo.n, 128], sampleType) : samples[i % 2]
          try gpu.dispatch(
            cb, solver ? "euler32" : "euler", [current, v, dst],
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
