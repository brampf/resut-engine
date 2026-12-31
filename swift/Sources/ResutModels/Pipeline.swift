import Foundation
import MetalPerformanceShadersGraph
import ResutMetal

import enum ResutEngine.BindingPolicy
import struct ResutEngine.QwenMemory
import struct ResutEngine.QwenWeights
import func ResutEngine.memoryPressure

func phases(
  _ positions: [Int64], half: Int, base: Float,
  reciprocal: Bool = false
) -> (
  [Float], [Float]
) {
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
func timeFeatures(_ model: UInt16) -> Data {
  let time = rounded(wide(model) * 1000)
  let a = (0..<128).map { time * powf(10000, -Float($0) / 128) }
  let values = a.map { cosf($0) } + a.map { sinf($0) }
  return bytes(values.map(bf))
}

// Serial ownership. Changing geometry drops the old graph and phase cache,
// while the device and validated weights survive.
final class ResidentModel {
  let gpu: Runtime, snapshot: Snapshot
  let readAhead: ReadAhead
  var bindingPolicy: BindingPolicy?
  var budget = Int(ProcessInfo.processInfo.physicalMemory / 4 * 3)
  private var weights = [String: Weights]()
  var bothBound: Bool {
    ["text_encoder", "transformer"].allSatisfy { weights[$0]?.tensors.isEmpty == false }
  }
  var mappedBytes: Int { weights.values.reduce(0) { $0 + $1.mapped } }
  func releaseBindings(except active: String? = nil) {
    for key in Array(weights.keys) where key != active && key != "vae" {
      weights[key]?.releaseBindings()
      // The buffered fallback owns its pages. Discard and reauthenticate on next use.
      if snapshot.stagedMapping && weights[key]?.tensors.isEmpty == false { weights[key] = nil }
    }
  }
  deinit { for w in weights.values { try? w.wait() } }
  init(_ snapshot: Snapshot) throws {
    self.snapshot = snapshot
    readAhead = ReadAhead(foreground: snapshot.qwen)
    gpu = try Runtime()
    if snapshot.stagedMapping { gpu.useTransientHeaps() }
  }
  @discardableResult
  func prepare(_ component: String) throws -> Weights {
    if var w = weights[component] {
      if w.mapped == 0 {
        try w.bind(gpu)
        weights[component] = w
      }
      return w
    }
    let w = try Weights(gpu, snapshot, component, readAhead)
    weights[component] = w
    return w
  }
}

func gpuMilliseconds(_ intervals: [ClosedRange<Double>]) -> Double {
  var end = 0.0
  var total = 0.0
  for r in intervals.sorted(by: { $0.lowerBound < $1.lowerBound }) {
    total += max(0, r.upperBound - max(end, r.lowerBound))
    end = max(end, r.upperBound)
  }
  return total * 1000
}

final class Pipeline {
  #if Telemetry
    private var currentStage = ""
    private var timestampsAvailable = true
    private var intervals = [ClosedRange<Double>]()
  #endif
  #if Profiling
    private(set) var lastDeviceMS: Double?
  #endif
  let model: ResidentModel
  var qwen: Bool { model.snapshot.qwen }
  var z: Bool { model.snapshot.z }
  var graphFactory: ([String: [Int]]) -> Graph = { Graph($0) }
  private var staged = false
  var qWide = false  // FP32 text encoder and verification graphs.
  var wideZ = false
  var gpu: Runtime { model.gpu }
  var mappedBytes: Int { model.mappedBytes }
  let geometry: Geometry
  private var phaseCache = [Bool: (Tensor, Tensor)]()
  private var blocks = [String: Block]()
  // Serial handoff after the last Euler submission drains. The returned
  // latent never aliases the state pair in this buffer.
  var qScratch: MTLBuffer?
  func dropGraphs() { blocks.removeAll() }
  var fluxCalibration: FluxCalibration?
  #if Telemetry
    var timings = [String: Double]()
    var maxMetal = 0
  #endif
  init(_ model: ResidentModel, _ geometry: Geometry) {
    self.model = model
    self.geometry = geometry
    staged = model.snapshot.catalog.bundle.flux3
  }
  convenience init(_ snapshot: Snapshot, _ geometry: Geometry) throws {
    try self.init(ResidentModel(snapshot), geometry)
  }
  @discardableResult
  func prepare(_ component: String) throws -> Weights {
    #if Telemetry
      let begin = milliseconds()
      defer {
        if qwen && component == "text_encoder" {
          timings["text_encoder_bind_ms", default: 0] += milliseconds() - begin
        }
        if component == "transformer" {
          timings["denoiser_weights_ms", default: 0] += milliseconds() - begin
        }
      }
    #endif
    return try model.prepare(component)
  }
  func rotary(text: Bool, n: Int = 512) throws -> (Tensor, Tensor) {
    let type: MPSDataType = text && !qWide ? .bFloat16 : .float32
    if let cached = phaseCache[text] { return cached }
    let positions = text ? (0..<n).map(Int64.init) : geometry.text + geometry.image
    let (c, s) = phases(
      positions, half: text ? 64 : 16, base: text ? (qwen ? 5e6 : 1e6) : 2000,
      reciprocal: text)
    func tensor(_ a: [Float]) throws -> Tensor {
      try gpu.tensor(
        text ? [n, 64] : [geometry.n + 512, 64, 1], type,
        type == .float32 ? bytes(a) : bytes(a.map(bf)))
    }
    let pair = try (tensor(c), tensor(s))
    phaseCache[text] = pair
    return pair
  }
  func stage<T>(_ name: String, _ component: String, _ run: (Weights) throws -> T) throws -> T {
    #if Telemetry
      let start = milliseconds()
      currentStage = name
      gpu.sampledBytes = gpu.device.currentAllocatedSize
      let requests = gpu.heapRequests
      var peakMapped = mappedBytes
      let usage = processUsage()
      timestampsAvailable = true
      intervals.removeAll(keepingCapacity: true)
      defer {
        gpu.sample()
        maxMetal = max(maxMetal, gpu.sampledBytes)
        timings[name + "_owned_bytes"] = Double(max(0, gpu.sampledBytes - peakMapped))
        timings[name + "_heap_requests"] = Double(gpu.heapRequests - requests)
        timings[name + "_explicit_after_bytes"] = Double(gpu.explicitBytes)
        timings[name + "_owned_after_bytes"] = Double(
          max(0, gpu.device.currentAllocatedSize - mappedBytes))
        let wall = milliseconds() - start
        timings[name + "_wall_ms", default: 0] += wall
        if let usage, let end = processUsage() {
          timings[name + "_pageins", default: 0] += Double(end.ri_pageins - usage.ri_pageins)
          timings[name + "_disk_read_bytes", default: 0] += Double(
            end.ri_diskio_bytesread - usage.ri_diskio_bytesread)
        }
        if timestampsAvailable && !intervals.isEmpty {
          timings[name + "_gpu_ms", default: 0] += min(wall, gpuMilliseconds(intervals))
        } else {
          timings[name + "_gpu_ms"] = nil
        }
      }
    #endif
    do {
      try Task.checkCancellation()
      let result = try autoreleasepool {
        let w = try prepare(component)
        try w.wait()
        let value = try run(w)
        #if Telemetry
          peakMapped = mappedBytes
          gpu.sample()
        #endif
        return value
      }
      if model.snapshot.stagedMapping {
        #if Telemetry
          timings[name + "_owned_before_trim_bytes"] = Double(
            max(0, gpu.device.currentAllocatedSize - mappedBytes))
        #endif
        // Keep cheap compiled shapes only when they leave no large workspace live.
        let pressure = memoryPressure() != nil
        if staged || pressure
          || gpu.device.currentAllocatedSize - mappedBytes - (qScratch?.length ?? 0) > 1536 << 20
        {
          blocks.removeAll()
        }
        if pressure || staged { model.releaseBindings() }
      }
      return result
    } catch {
      qScratch = nil
      if model.snapshot.stagedMapping {
        blocks.removeAll()
        model.releaseBindings()
      }
      model.readAhead.cancel()
      throw error
    }
  }
  func finishReadAhead(_ stage: String) {
    #if Telemetry
      let start = milliseconds()
    #endif
    model.readAhead.finish()
    #if Telemetry
      timings[stage + "_read_ahead_wait_ms"] = milliseconds() - start
    #endif
  }
  func submit(
    whileRunning: () throws -> Void = {}, _ body: (Submission) throws -> Void
  ) throws {
    try groups(1, checkpoint: {}, whileRunning: whileRunning) { cb, _ in try body(cb) }
  }
  func groups(
    _ count: Int, checkpoint: () throws -> Void, whileRunning: () throws -> Void = {},
    _ encode: (Submission, Int) throws -> Void
  ) throws {
    let spans = try gpu.groups(count, checkpoint: checkpoint, whileRunning: whileRunning, encode)
    #if Telemetry
      if model.snapshot.stagedMapping {
        if currentStage == "text_encoder" {
          for (key, value) in gpu.scheduling { timings["text_encoder_" + key] = value }
          timings["text_encoder_read_ahead_ms"] = model.readAhead.takeTextHints()
        }
        timings[currentStage + "_enqueue_ms", default: 0] += gpu.lastSubmit.encode
        timings[currentStage + "_overlap_ms", default: 0] += gpu.lastSubmit.overlap
        timings[currentStage + "_wait_ms", default: 0] += gpu.lastSubmit.wait
      }
    #endif
    #if Profiling
      lastDeviceMS = spans.isEmpty ? nil : gpuMilliseconds(spans)
    #endif
    #if Telemetry
      if spans.isEmpty { timestampsAvailable = false }
      intervals += spans
    #endif
  }
  func block(_ id: String, _ w: Weights, _ prefix: String, _ build: (Graph) throws -> [Node]) throws
    -> Block
  {
    if let b = blocks[id] { return b }
    var shapes = [String: [Int]]()
    for (key, t) in w.tensors where key.hasPrefix(prefix) {
      let name = String(key.dropFirst(prefix.count))
      shapes[name] = t.shape
    }
    let graph =
      qWide && w.tensors["decoder.conv_in.weight"] == nil ? QWitness(shapes) : graphFactory(shapes)
    graph.decoder32 = model.snapshot.stagedMapping && w.tensors["decoder.conv_in.weight"] != nil
    let targets = try build(graph)
    let b = try Block(gpu, graph.g, graph.feeds, targets)
    blocks[id] = b
    return b
  }
  func text(_ tokens: Tokens, generating: Bool = false, checkpoint: () throws -> Void = {}, whileRunning: () throws -> Void = {})
    throws -> Tensor
  {
    let savedWide = qWide
    if model.snapshot.catalog.bundle.fp32Text { qWide = true }
    defer { qWide = savedWide }
    let n = qwen ? tokens.ids.count : 512
    let width = qwen ? 4096 : 2560
    let prefix = qwen ? "model.language_model." : "model."
    if qwen {
      let retained = try tokens.retained()
      if let policy = model.bindingPolicy {
        staged = policy != .both
      } else {
        staged = QwenWeights(model.snapshot.catalog).needsStaging(
          QwenMemory(geometry.width, geometry.height), tokens: retained,
          budget: model.budget
        )
      }
      if staged { model.releaseBindings(except: "text_encoder") }
      #if Telemetry
        timings["staged_residency"] = staged ? 1 : 0
      #endif
    }
    guard tokens.ids.count == n, tokens.mask.count == n,
      tokens.ids.allSatisfy({ (0..<151936).contains($0) }), tokens.mask.first == 1,
      tokens.mask.allSatisfy({ $0 == 0 || $0 == 1 }),
      !tokens.mask.drop(while: { $0 == 1 }).contains(1)
    else { throw Failure("invalid conditioning") }
    return try stage("text_encoder", "text_encoder") { w in
      let type: MPSDataType = .float32
      let layer = try block("qwen", w, prefix + "layers.0.") { try $0.qwen(n, width) }
      let rows = qwen ? n - 14 : z ? tokens.mask.reduce(0) { $0 + Int($1) } : n
      let join = try block("taps" + String(rows), w, "") { g in
        if qwen { return [g.qConditioning(n)] }
        if z {
          return [g.cast(g.slice(g.input("last", [n, width], type), 0, 0, rows))]
        }
        return [
          g.cast(g.cat((0..<3).map { g.input("tap\($0)", [n, width], type) }, 1), .bFloat16)
        ]
      }
      let (c, s) = try rotary(text: true, n: n)
      let mask: [UInt16] = (0..<n * n).map {
        $0 % n <= $0 / n && tokens.mask[$0 % n] == 1
          ? 0 : 0xff80
      }
      var args = try [
        "mask": gpu.tensor(
          [1, 1, n, n], qWide ? .float32 : .bFloat16, qWide ? bytes(mask.map(wide)) : bytes(mask)),
        "cos": c, "sin": s,
      ]
      let ids = try gpu.tensor([n], .uInt32, bytes(tokens.ids.map(UInt32.init)))
      let output = try gpu.tensor([rows, z || qwen ? width : 7680], qWide ? .float32 : .bFloat16)
      let pair = try (0..<2).map { _ in try gpu.tensor([n, width], type) }
      if qwen {
        finishReadAhead("text_encoder")
        // MPS may submit and block inside encode, before whileRunning fires.
        if generating && !staged { try prepare("transformer") }
      }
      var state = pair[0]
      var taps = [String: Tensor]()
      let count = qwen ? 36 : z ? 35 : 27
      func encode(_ cb: Submission, _ range: Range<Int>) throws {
        if range.lowerBound == 0 {
          try gpu.dispatch(
            cb, "embedding32",
            [w.get(prefix + "embed_tokens.weight"), ids, pair[0]], [UInt32(width)],
            count: n * width)
        }
        for i in range {
          args["x"] = state
          let tap = !qwen && !z && (i + 1) % 9 == 0
          let dst =
            try tap ? gpu.tensor([n, width], type) : pair[(i + 1) % 2]
          try layer.encode(cb, args, [dst]) { try w.get(prefix + "layers.\(i)." + $0) }
          state = dst
          if tap { taps["tap\(i/9)"] = state }
        }
        if range.upperBound == count {
          try join.encode(cb, z || qwen ? ["last": state] : taps, [output], weight: w.get)
        }
      }
      if qwen {
        try groups(count, checkpoint: checkpoint, whileRunning: whileRunning) { cb, i in
          try encode(cb, i..<(i + 1))
        }
      } else {
        try submit(whileRunning: whileRunning) { try encode($0, 0..<count) }
      }
      return output
    }
  }
  #if Diagnostics
    var observeStep: ((Int, Tensor, Tensor) -> Void)?
  #endif
  struct Prediction {
    let latent: Tensor, text: Tensor, time: UInt16
  }
  func initial(_ rng: Noise, _ seed: UInt64) throws -> Tensor {
    if qwen { return try gpu.tensor([geometry.n, 64], .bFloat16, bytes(geometry.qNoise(seed))) }
    if z {
      let values = rng.words(seed: seed, count: geometry.n * 64).map(normal32)
      return try gpu.tensor(geometry.sample, .float32, bytes(values))
    }
    _ = try rotary(text: false)
    return try gpu.tensor(
      [geometry.n, 128], .bFloat16, bytes(rng.samples(seed: seed, count: geometry.n * 128)))
  }
  func denoise(
    _ noise: Tensor, _ conditioning: Tensor, _ schedule: Schedule, capture: Bool = false,
    forced: [Int: Prediction] = [:], zForced: [Int: ZInput] = [:], trajectory: Bool = true,
    checkpoint: () throws -> Void = { try Task.checkCancellation() },
    completed: (Double?) throws -> Void = { _ in },
    whileRunning: () throws -> Void = {}
  ) throws -> (Tensor, [String: Tensor]) {
    if qwen {
      return try qDenoise(
        noise, conditioning, schedule, capture, forced, trajectory, checkpoint, completed,
        whileRunning)
    }
    if z {
      return try zDenoise(
        noise, conditioning, schedule, capture: capture, forced: zForced, trajectory: trajectory,
        checkpoint: checkpoint, completed: completed, whileRunning: whileRunning)
    }
    return try stage("denoiser", "transformer") { w in
      let geo = geometry
      let n = geo.n + 512
      #if Telemetry
        let prepareStart = milliseconds()
      #endif
      let start = try block("start", w, "") { try $0.start(geo.n) }
      let dual = try block("dual", w, "transformer_blocks.0.") { try $0.dual(n) }
      let joint = try block("joint", w, "single_transformer_blocks.0.attn.") { try $0.joint(n) }
      let last = try block("last", w, "") { try $0.last(geo.n) }
      #if Telemetry
        timings["denoiser_graph_prepare_ms", default: 0] += milliseconds() - prepareStart
      #endif
      let (c, s) = try rotary(text: false)
      let mods = try gpu.tensor([17, 3072], .float32)
      var args = ["mods": mods, "cos": c, "sin": s]
      let states = try [
        gpu.tensor([n, 3072], .float32), gpu.tensor([n, 3072], .float32),
      ]
      let velocity = try gpu.tensor([geo.n, 128])
      let samples = try [
        gpu.tensor([geo.n, 128]), gpu.tensor([geo.n, 128]),
      ]
      var current = noise
      var observed = [String: Tensor]()
      var pending: Submission?
      #if Telemetry
        var previousEnd: Double?
      #endif
      @discardableResult func drain(_ cb: Submission) throws -> Double? {
        #if !Telemetry
          _ = try cb.drain()
        #else
          let spans = try cb.drain()
          if spans.isEmpty { timestampsAvailable = false }
          intervals += spans
          if let previousEnd, let first = spans.map(\.lowerBound).min() {
            timings["denoiser_gap_ms", default: 0] += max(0, first - previousEnd) * 1000
          }
          previousEnd = max(previousEnd ?? 0, spans.map(\.upperBound).max() ?? 0)
        #endif
        #if Profiling
          return spans.isEmpty ? nil : gpuMilliseconds(spans)
        #else
          return nil
        #endif
      }
      func evaluate(_ p: Prediction, _ dst: Tensor, update: (Submission) throws -> Void = { _ in })
        throws
      {
        try checkpoint()
        #if Telemetry
          let begin = milliseconds()
        #endif
        let next = try gpu.enqueue { cb in
          let t = try gpu.tensor([1, 256], .bFloat16, timeFeatures(p.time))
          try start.encode(
            cb, ["time": t, "text": p.text, "latent": p.latent], [states[0], mods], weight: w.get)
          for i in 0..<25 {
            args["x"] = states[i % 2]
            let prefix =
              i < 5 ? "transformer_blocks.\(i)." : "single_transformer_blocks.\(i-5).attn."
            let output = states[(i + 1) % 2]
            try (i < 5 ? dual : joint).encode(cb, args, [output]) { try w.get(prefix + $0) }
          }
          try last.encode(cb, ["x": states[1], "mods": mods], [dst], weight: w.get)
          try update(cb)
        }
        #if Telemetry
          let elapsed = milliseconds() - begin
          timings["denoiser_command_buffer_ms", default: 0] += next.acquisitionMS
          timings["denoiser_feeds_ms", default: 0] += next.feedsMS
          timings["denoiser_mpsgraph_encode_ms", default: 0] += next.graphMS
          timings["denoiser_other_encode_ms", default: 0] +=
            elapsed - next.acquisitionMS - next.feedsMS - next.graphMS
        #endif
        // At most one successor queues behind a running evaluation. The
        // single tracked queue orders reuse of states, mods and samples.
        let prior = pending
        pending = next
        if let prior {
          try completed(drain(prior))
        }
      }
      do {
        for i in schedule.times.indices {
          let key = String(format: "%02d", i)
          if let input = forced[i] {
            let result = try gpu.tensor([geo.n, 128], .bFloat16)
            try evaluate(input, result)
            observed["teacher.denoiser_" + key] = result
          }
          if !trajectory { continue }
          let v = try capture ? gpu.tensor([geo.n, 128]) : velocity
          let dst = try capture ? gpu.tensor([geo.n, 128]) : samples[i % 2]
          try evaluate(
            Prediction(latent: current, text: conditioning, time: schedule.modelTime(i)), v
          ) { cb in
            try gpu.dispatch(
              cb, "euler", [current, v, dst],
              [(schedule.sigmas[i + 1] - schedule.sigmas[i]).bitPattern], count: dst.count)
          }
          #if Diagnostics
            // The next submission overwrites velocity. Drain only for opt-in sampling.
            if let observeStep, let submitted = pending {
              pending = nil
              let deviceMS = try drain(submitted)
              observeStep(i, v, dst)
              try completed(deviceMS)
            }
          #endif
          if capture {
            observed["denoiser_" + key] = v
            observed["scheduler_" + key] = dst
          }
          current = dst
        }
        try whileRunning()
      } catch {
        if let pending { try drain(pending) }
        throw error
      }
      if let pending {
        try completed(drain(pending))
      }
      try checkpoint()
      return (current, observed)
    }
  }
}
