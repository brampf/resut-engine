import MetalPerformanceShadersGraph

func numbers(_ dims: [Int]) -> [NSNumber] { dims.map { NSNumber(value: $0) } }
func words(_ b: MTLBuffer) -> UnsafeMutablePointer<UInt16> {
  b.contents().assumingMemoryBound(to: UInt16.self)
}

func graphRun(_ s: Shape, _ buffers: [MTLBuffer], _ output: MTLBuffer) -> (MPSCommandBuffer) -> Void
{
  let g = MPSGraph()
  var feeds = [MPSGraphTensor: MPSGraphTensorData]()
  let args = zip(s.inputs, buffers).map { dims, b in
    let shape = numbers(dims)
    let x = g.placeholder(shape: shape, dataType: .bFloat16, name: nil)
    feeds[x] = MPSGraphTensorData(b, shape: shape, dataType: .bFloat16)
    return x
  }
  let y: MPSGraphTensor
  if s.conv {
    let desc = MPSGraphConvolution2DOpDescriptor(
      strideInX: 1, strideInY: 1, dilationRateInX: 1, dilationRateInY: 1,
      groups: 1, paddingLeft: 1, paddingRight: 1, paddingTop: 1, paddingBottom: 1,
      paddingStyle: .explicit, dataLayout: .NHWC, weightsLayout: .HWIO)!
    y = g.convolution2D(args[0], weights: args[1], descriptor: desc, name: nil)
  } else if s.attention {
    func expand(_ x: MPSGraphTensor) -> MPSGraphTensor {
      guard s.group > 1 else { return x }
      let repeated = g.broadcast(
        g.reshape(x, shape: numbers([s.heads / s.group, 1, s.m, s.k]), name: nil),
        shape: numbers([s.heads / s.group, s.group, s.m, s.k]), name: nil)
      return g.reshape(repeated, shape: numbers(s.output), name: nil)
    }
    var mask: MPSGraphTensor?
    if s.group > 1 {
      let bits: [UInt16] = (0..<s.m * s.m).map { $0 % s.m > $0 / s.m ? 0xff80 : 0 }
      mask = bits.withUnsafeBytes {
        g.constant(Data($0), shape: numbers([1, 1, s.m, s.m]), dataType: .bFloat16)
      }
    }
    y = g.scaledDotProductAttention(
      query: args[0], key: expand(args[1]), value: expand(args[2]), mask: mask,
      scale: 1 / sqrt(128), name: nil)
  } else {
    y = g.matrixMultiplication(
      primary: args[0],
      secondary: g.transposeTensor(args[1], dimension: 0, withDimension: 1, name: nil), name: nil)
  }
  let results = [y: MPSGraphTensorData(output, shape: numbers(s.output), dataType: .bFloat16)]
  return {
    g.encode(
      to: $0, feeds: feeds, targetOperations: nil, resultsDictionary: results,
      executionDescriptor: nil)
  }
}

func bench(_ gpu: GPU, _ s: Shape, small: Bool, design: Attention) throws {
  let inputs = try s.inputs.enumerated().map { seed, dims in
    let b = try gpu.buffer(dims.reduce(1, *) * 2)
    let ptr = words(b)
    for i in 0..<b.length / 2 { ptr[i] = UInt16(sample(i, seed).bitPattern >> 16) }
    return b
  }
  let count = s.output.reduce(1, *)
  let a = try gpu.buffer(count * 2)
  let b = try gpu.buffer(count * 2)
  let bytes = gpu.options.scratchBytes(s, design)
  let scratch = try bytes > 0 ? gpu.buffer(bytes) : nil
  let graph = graphRun(s, inputs, b)
  let mpp: (MPSCommandBuffer) throws -> Void = { try gpu.encode($0, s, inputs, a, scratch) }
  _ = try gpu.run(mpp)
  _ = try gpu.run(graph)
  let x = words(a)
  let y = words(b)
  let data = inputs.map(words)
  var error: Float = 0
  var power: Double = 0
  var delta: Double = 0
  for i in 0..<count {
    let u = wide(x[i])
    let v = wide(y[i])
    guard u.isFinite && v.isFinite else { throw Failure("nonfinite at \(i)") }
    error = max(error, abs(u - v))
    power += Double(v * v)
    delta += Double((u - v) * (u - v))
  }
  let relative = sqrt(delta / max(power, 1e-30))
  var cpu: [Float] = [0, 0]
  var peak: Float = 0
  let checks = small ? count : 17
  for j in 0..<checks {
    let i = j * (count - 1) / (checks - 1)
    let ref = reference(s, i) { wide(data[$0][$1]) }
    peak = max(peak, abs(ref))
    cpu[0] = max(cpu[0], abs(ref - wide(x[i])))
    cpu[1] = max(cpu[1], abs(ref - wide(y[i])))
  }
  guard relative <= 0.025, cpu.max()! <= 0.025 * peak + 0.001 else {
    throw Failure(
      "\(s.kind) mismatch: relative L2 \(relative), max abs vs FP32 \(cpu), peak \(peak)")
  }
  for (index, run) in [mpp, graph].enumerated() {
    let times = try (0..<(small ? 1 : 10)).map { _ in try gpu.run(run) }
    var row = try memory(gpu.device)
    row["backend"] = index == 0 ? "mpp" : "graph"
    row["case"] = s.kind
    row["size"] = s.m
    row["repetitions"] = times.count
    row["gpu_ms"] = median(times.map { $0.0 })
    row["wall_ms"] = median(times.map { $0.1 })
    row["fp32_max_abs"] = cpu[index]
    row["fp32_elements"] = checks
    row["pair_max_abs"] = error
    row["pair_relative_l2"] = relative
    if index == 0 {
      row["tiles"] = gpu.options.tiles
      row["encoder"] = gpu.options.concurrent ? "concurrent" : "serial"
      if s.conv { row["halo_bytes"] = bytes }
      if s.attention {
        row["attention"] = design.rawValue
        row["score_bytes"] = bytes
      }
      row["chunk_rows"] = gpu.options.chunk
    }
    try emit(row)
  }
}
