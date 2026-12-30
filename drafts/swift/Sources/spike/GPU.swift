import Foundation
import MetalPerformanceShadersGraph

func emit(_ fields: [String: Any]) throws {
  print(
    String(
      decoding: try JSONSerialization.data(withJSONObject: fields, options: .sortedKeys),
      as: UTF8.self))
}
func now() -> Double { ProcessInfo.processInfo.systemUptime * 1000 }

func memory(_ d: MTLDevice) throws -> [String: Any] {
  var r = rusage_info_v4()
  var task = mach_task_basic_info()
  let status = withUnsafeMutablePointer(to: &r) {
    proc_pid_rusage(
      getpid(), RUSAGE_INFO_V4,
      UnsafeMutableRawPointer($0).assumingMemoryBound(to: rusage_info_t?.self))
  }
  var count = mach_msg_type_number_t(MemoryLayout.size(ofValue: task) / 4)
  let result = withUnsafeMutablePointer(to: &task) {
    $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
      task_info(mach_task_self_, task_flavor_t(MACH_TASK_BASIC_INFO), $0, &count)
    }
  }
  guard status == 0, result == KERN_SUCCESS else { throw Failure("memory accounting failed") }
  return [
    "phys_footprint_bytes": r.ri_phys_footprint,
    "peak_footprint_bytes": r.ri_lifetime_max_phys_footprint,
    "resident_bytes": task.resident_size, "metal_allocated_bytes": d.currentAllocatedSize,
  ]
}

enum Attention: String, CaseIterable { case slab, online }

struct Options {
  var tiles = Options.defaults
  var chunk = 256
  var attention = Attention.slab
  var concurrent = true
  func padded(_ size: Int, _ key: String) -> Int {
    let tile = tiles[key]!
    return ((size + tile - 1) / tile) * tile + 2
  }
  func scratchBytes(_ s: Shape, _ design: Attention) -> Int {
    if s.conv { return 2 * s.k * padded(s.m, "CW") * padded(s.m, "CH") }
    return s.attention && design == .slab ? 2 * s.heads * min(s.m, chunk) * s.n : 0
  }
  var library: String?, archive: String?
  init(_ args: [String]) throws {
    for arg in args {
      let pair = arg.split(separator: "=", maxSplits: 1).map(String.init)
      guard pair.count == 2 else { throw Failure("expected --option=value") }
      let key = pair[0]
      let value = pair[1]
      switch key {
      case "--attention":
        guard let design = Attention(rawValue: value) else {
          throw Failure("expected slab or online")
        }
        attention = design
      case "--encoder":
        guard ["serial", "concurrent"].contains(value) else {
          throw Failure("expected serial or concurrent")
        }
        concurrent = value == "concurrent"
      case "--library": library = value
      case "--archive": archive = value
      default:
        let name = String(key.dropFirst(2)).uppercased()
        guard key.hasPrefix("--"), let v = Int(value),
          name == "CHUNK"
            ? (1...14912).contains(v)
            : tiles[name] != nil
              && (name == "RELAX"
                ? [0, 1] : name == "SG" ? [1, 2, 4, 8] : [1, 2, 4, 8, 16, 32, 64, 128]).contains(v)
        else { throw Failure("invalid option \(arg)") }
        if name == "CHUNK" { chunk = v } else { tiles[name] = v }
      }
    }
    if library != nil && tiles != Options.defaults {
      throw Failure("offline library uses default tiles")
    }
  }
  static let defaults = ["TM": 64, "TN": 64, "SG": 4, "CW": 8, "CH": 8, "RELAX": 0]
}

final class GPU {
  let device: MTLDevice, queue: MTLCommandQueue, options: Options
  private var pipelines = [String: Result<MTLComputePipelineState, Error>]()
  func pipeline(_ name: String) throws -> MTLComputePipelineState {
    guard let result = pipelines[name] else { throw Failure("unknown kernel \(name)") }
    return try result.get()
  }
  init(_ options: Options) throws {
    guard let d = MTLCreateSystemDefaultDevice(), let q = d.makeCommandQueue() else {
      throw Failure("no Metal device or command queue available")
    }
    device = d
    queue = q
    self.options = options
    let lib: MTLLibrary
    if let file = options.library {
      lib = try d.makeLibrary(URL: URL(fileURLWithPath: file))
    } else {
      let config = MTLCompileOptions()
      config.languageVersion = .version4_0
      config.preprocessorMacros = options.tiles.mapValues { NSNumber(value: $0) }
      let url = Bundle.module.url(forResource: "Kernels", withExtension: "metal")!
      lib = try d.makeLibrary(source: String(contentsOf: url, encoding: .utf8), options: config)
    }
    let archive = try options.archive.map { file in
      let desc = MTLBinaryArchiveDescriptor()
      if FileManager.default.fileExists(atPath: file) { desc.url = URL(fileURLWithPath: file) }
      return try d.makeBinaryArchive(descriptor: desc)
    }
    for name in ["product", "normalize", "weighted", "online", "halo", "convolution", "checksum"] {
      pipelines[name] = Result {
        guard let function = lib.makeFunction(name: name) else {
          throw Failure("missing kernel \(name), rebuild the metallib")
        }
        let descriptor = MTLComputePipelineDescriptor()
        descriptor.computeFunction = function
        if let archive {
          descriptor.binaryArchives = [archive]
          try archive.addComputePipelineFunctions(descriptor: descriptor)
        }
        return try d.makeComputePipelineState(
          descriptor: descriptor, options: [], reflection: nil)
      }
    }
    if let archive, let file = options.archive {
      try archive.serialize(to: URL(fileURLWithPath: file))
    }
  }
  func buffer(_ bytes: Int) throws -> MTLBuffer {
    guard bytes <= device.maxBufferLength,
      let b = device.makeBuffer(length: bytes, options: .storageModeShared)
    else { throw Failure("cannot allocate \(bytes) bytes") }
    return b
  }
  func run(_ encode: (MPSCommandBuffer) throws -> Void) throws -> (Double, Double) {
    try autoreleasepool {
      let start = now()
      let cb = MPSCommandBuffer(from: queue)
      let first = cb.rootCommandBuffer
      try encode(cb)
      let last = cb.rootCommandBuffer
      cb.commit()
      cb.waitUntilCompleted()
      if let e = first.error ?? last.error { throw e }
      let elapsed = (last.gpuEndTime - first.gpuStartTime) * 1000
      guard elapsed > 0 else { throw Failure("missing GPU timestamps") }
      return (elapsed, now() - start)
    }
  }
  func encode(
    _ cb: MPSCommandBuffer, _ s: Shape, _ inputs: [MTLBuffer], _ out: MTLBuffer,
    _ scratch: MTLBuffer?
  ) throws {
    guard
      let e = cb.makeComputeCommandEncoder(dispatchType: options.concurrent ? .concurrent : .serial)
    else {
      throw Failure("compute encoder unavailable")
    }
    defer { e.endEncoding() }
    let t = options.tiles
    func groups(_ n: Int, _ key: String) -> Int { (n + t[key]! - 1) / t[key]! }
    for first in stride(from: 0, to: s.m, by: s.attention ? options.chunk : s.m) {
      let rows = s.attention ? min(options.chunk, s.m - first) : s.m
      let params = [s.m, s.n, s.k, first, rows, s.group, s.group > 1 ? 1 : 0].map(Int32.init)
      func dispatch(_ name: String, _ buffers: [MTLBuffer], _ w: Int, _ h: Int, _ z: Int) throws {
        let p = try pipeline(name)
        let threads = p.threadExecutionWidth * (name == "normalize" ? 1 : t["SG"]!)
        guard threads <= p.maxTotalThreadsPerThreadgroup else {
          throw Failure("too many SIMD groups")
        }
        e.setComputePipelineState(p)
        for (i, b) in buffers.enumerated() { e.setBuffer(b, offset: 0, index: i) }
        e.setBytes(params, length: params.count * 4, index: buffers.count)
        e.dispatchThreadgroups(
          .init(width: w, height: h, depth: z),
          threadsPerThreadgroup: .init(width: threads, height: 1, depth: 1))
      }
      if s.conv {
        guard let scratch else { throw Failure("missing halo storage") }
        try dispatch(
          "halo", [inputs[0], scratch], options.padded(s.m, "CW"), options.padded(s.m, "CH"), 1)
        e.memoryBarrier(scope: .buffers)
        try dispatch(
          "convolution", [scratch, inputs[1], out], groups(s.m, "CW"), groups(s.m, "CH"),
          groups(s.k, "TN"))
      } else if s.attention && scratch == nil {
        // Chunks share read-only Q/K/V and write disjoint rows. No inter-chunk fence.
        try dispatch("online", inputs + [out], 1, (rows + 31) / 32, s.heads)
      } else {
        if first > 0 { e.memoryBarrier(scope: .buffers) }  // PV still reads the reused slab.
        try dispatch(
          "product", [inputs[0], inputs[1], scratch ?? out], groups(s.n, "TN"), groups(rows, "TM"),
          s.heads)
        if let scratch {
          e.memoryBarrier(scope: .buffers)
          try dispatch("normalize", [scratch], rows * s.heads, 1, 1)
          e.memoryBarrier(scope: .buffers)
          try dispatch(
            "weighted", [scratch, inputs[2], out], groups(128, "TN"), groups(rows, "TM"), s.heads)
        }
      }
    }
  }
}
