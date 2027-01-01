import Foundation
import MetalPerformanceShadersGraph
import Synchronization

public struct Failure: Error, CustomStringConvertible {
  public let description: String
  public init(_ message: String) { description = message }
}
public func milliseconds() -> Double { ProcessInfo.processInfo.systemUptime * 1000 }
public func dims(_ shape: [Int]) -> [NSNumber] { shape.map { NSNumber(value: $0) } }

public struct Tensor {
  public let buffer: MTLBuffer
  public let offset: Int
  public let shape: [Int]
  public let type: MPSDataType
  public let count: Int, length: Int
  static func layout(_ shape: [Int], _ type: MPSDataType) throws -> (Int, Int) {
    let width: Int
    switch type {
    case .bFloat16: width = 2
    case .float32, .uInt32: width = 4
    default: throw Failure("unsupported tensor dtype")
    }
    var length = width
    for d in shape {
      guard d > 0, d <= Int.max / length else { throw Failure("invalid tensor extent") }
      length *= d
    }
    return (length / width, length)
  }
  public var pointer: UnsafeMutableRawPointer { buffer.contents().advanced(by: offset) }
  public func data() -> Data { Data(bytes: pointer, count: length) }
  public init(_ buffer: MTLBuffer, _ shape: [Int], _ type: MPSDataType = .bFloat16, offset: Int = 0)
    throws
  {
    (count, length) = try Self.layout(shape, type)
    self.buffer = buffer
    self.shape = shape
    self.type = type
    self.offset = offset
    guard offset >= 0, offset % 4 == 0, offset <= buffer.length, length <= buffer.length - offset
    else { throw Failure("invalid tensor range") }
  }
  public func feed() throws -> MPSGraphTensorData {
    let descriptor = MPSNDArrayDescriptor(dataType: type, shape: dims(shape))
    descriptor.preferPackedRows = true
    let array = MPSNDArray(buffer: buffer, offset: offset, descriptor: descriptor)
    guard array.userBuffer() === buffer else { throw Failure("MPS lost buffer alias") }
    return MPSGraphTensorData(array)
  }
}

// MPSGraph may commit several roots during a single encode. Retain each
// until its handlers finish, including when a later encode throws.
public final class Submission: MPSCommandBuffer {
  #if Telemetry
    fileprivate var firstCommitMS: Double?
    private var commitDuration: Double?
    fileprivate func schedule(since start: Double) -> [String: Double] {
      guard let firstCommitMS, let first = roots.first else { return [:] }
      var result = schedulingTimes(
        start, firstCommitMS, first.kernelStartTime * 1000, first.gpuStartTime * 1000)
      result["first_commit_ms"] = commitDuration
      return result
    }
    public fileprivate(set) var acquisitionMS = 0.0
    public internal(set) var graphMS = 0.0
    public internal(set) var feedsMS = 0.0
  #endif
  private var roots = [MTLCommandBuffer]()
  private let errors = Mutex<Error?>(nil)
  private let callbacks = DispatchGroup()
  public override func commitAndContinue() {
    roots.append(rootCommandBuffer)
    #if Telemetry
      let begin = milliseconds()
      if firstCommitMS == nil { firstCommitMS = begin }
    #endif
    super.commitAndContinue()
    #if Telemetry
      if commitDuration == nil { commitDuration = milliseconds() - begin }
      acquisitionMS += milliseconds() - begin
    #endif
  }
  func descriptor() -> MPSGraphExecutableExecutionDescriptor {
    let d = MPSGraphExecutableExecutionDescriptor()
    callbacks.enter()
    d.completionHandler = { [self] _, error in
      if let error { errors.withLock { if $0 == nil { $0 = error } } }
      callbacks.leave()
    }
    return d
  }
  fileprivate func finishEncoding() {
    roots.append(rootCommandBuffer)
    #if Telemetry
      if firstCommitMS == nil { firstCommitMS = milliseconds() }
    #endif
    commit()
    #if Telemetry
      if commitDuration == nil, let firstCommitMS {
        commitDuration = milliseconds() - firstCommitMS
      }
    #endif
  }
  public func drain() throws -> [ClosedRange<Double>] {
    for b in roots { b.waitUntilCompleted() }
    for b in roots where b.status != .completed {
      throw b.error ?? Failure("Metal submission failed")
    }
    guard callbacks.wait(timeout: .now() + 10) == .success else {
      throw Failure("missing graph completion after Metal drain")
    }
    if let error = errors.withLock({ $0 }) { throw error }
    return deviceIntervals(roots) { ($0.gpuStartTime, $0.gpuEndTime) }
  }
}

// First root only. Encoding later roots may overlap the first one's GPU work.
func schedulingTimes(_ start: Double, _ commit: Double, _ kernel: Double, _ gpu: Double) -> [String:
  Double]
{
  var times = ["encode_to_commit_ms": commit - start]
  if gpu >= commit && gpu.isFinite {
    times["commit_to_gpu_ms"] = gpu - commit
    if kernel >= commit && kernel <= gpu {
      times["commit_to_kernel_ms"] = kernel - commit
      times["kernel_to_gpu_ms"] = gpu - kernel
    }
  }
  return times
}

// Timestamps are optional, even on a successfully completed command buffer.
func deviceIntervals<T>(_ roots: [T], _ read: (T) -> (Double, Double)) -> [ClosedRange<Double>] {
  #if Telemetry
    var result = [ClosedRange<Double>]()
    for root in roots {
      let (a, b) = read(root)
      guard a > 0, b > a, b.isFinite else { return [] }
      result.append(a...b)
    }
    return result
  #else
    return []
  #endif
}

// Supplying a provider bypasses MPS's device-wide temporary heap cache.
// MPS releases each returned heap when the encoded work retires.
private final class TransientHeaps: NSObject, MPSHeapProvider {
  let device: MTLDevice
  init(_ device: MTLDevice) { self.device = device }
  #if Telemetry
    let requests = Mutex(0)
  #endif
  func newHeap(with descriptor: MTLHeapDescriptor) -> MTLHeap? {
    #if Telemetry
      requests.withLock { $0 += 1 }
    #endif
    return device.makeHeap(descriptor: descriptor)
  }
}

public final class Runtime {
  private var heaps: TransientHeaps?
  package func useTransientHeaps() { heaps = TransientHeaps(device) }
  #if Telemetry
    private let explicit = NSHashTable<AnyObject>.weakObjects()
    package var explicitBytes: Int {
      autoreleasepool {
        explicit.allObjects.reduce(0) { $0 + (($1 as? MTLBuffer)?.length ?? 0) }
      }
    }
    package var heapRequests: Int { heaps?.requests.withLock { $0 } ?? 0 }
    package var sampledBytes = 0
    package private(set) var scheduling = [String: Double]()
    package private(set) var lastSubmit = (encode: 0.0, overlap: 0.0, wait: 0.0)
    package func sample() { sampledBytes = max(sampledBytes, device.currentAllocatedSize) }
  #endif
  public let device: MTLDevice
  private let queue: MTLCommandQueue
  private let library: MTLLibrary
  private var kernels = [String: MTLComputePipelineState]()
  public init() throws {
    guard let d = MTLCreateSystemDefaultDevice(), let q = d.makeCommandQueue() else {
      throw Failure("no Metal device or command queue available")
    }
    device = d
    queue = q
    guard let url = Bundle.module.url(forResource: "Ops", withExtension: "metal") else {
      throw Failure("missing Ops.metal")
    }
    let options = MTLCompileOptions()
    options.mathMode = .safe
    library = try d.makeLibrary(source: String(contentsOf: url, encoding: .utf8), options: options)
  }
  public func buffer(_ bytes: Int) throws -> MTLBuffer {
    guard bytes > 0, bytes <= device.maxBufferLength,
      let b = device.makeBuffer(length: bytes, options: .storageModeShared)
    else { throw Failure("cannot allocate \(bytes) bytes") }
    #if Telemetry
      explicit.add(b)
    #endif
    return b
  }
  public func tensor(_ shape: [Int], _ type: MPSDataType = .bFloat16, _ data: Data? = nil) throws
    -> Tensor
  {
    let bytes = try Tensor.layout(shape, type).1
    let b = try buffer(bytes)
    if let data {
      guard data.count == bytes else { throw Failure("wrong tensor byte count") }
      data.copyBytes(to: b.contents().assumingMemoryBound(to: UInt8.self), count: bytes)
    }
    return try Tensor(b, shape, type)
  }
  public func enqueue(_ encode: (Submission) throws -> Void) throws -> Submission {
    try autoreleasepool {
      #if Telemetry
        let begin = milliseconds()
      #endif
      guard let first = queue.makeCommandBuffer() else {
        throw Failure("cannot create command buffer")
      }
      let cb = Submission(commandBuffer: first)
      if let heaps { cb.heapProvider = heaps }
      #if Telemetry
        cb.acquisitionMS = milliseconds() - begin
      #endif
      let result = Result { try encode(cb) }
      #if Telemetry
        sample()
      #endif
      cb.finishEncoding()
      if case .failure(let error) = result {
        _ = try cb.drain()
        throw error
      }
      return cb
    }
  }
  public func submit(
    whileRunning: () throws -> Void = {}, _ encode: (Submission) throws -> Void
  ) throws -> [ClosedRange<Double>] {
    try groups(1, checkpoint: {}, whileRunning: whileRunning) { cb, _ in try encode(cb) }
  }

  // At most one successor behind a running group, including on cancellation.
  package func groups(
    _ count: Int, checkpoint: () throws -> Void, whileRunning: () throws -> Void = {},
    _ encode: (Submission, Int) throws -> Void
  ) throws -> [ClosedRange<Double>] {
    var pending = [Submission]()
    defer { for cb in pending { _ = try? cb.drain() } }
    var spans = [ClosedRange<Double>]()
    var missing = false
    #if Telemetry
      let start = milliseconds()
      var wait = 0.0
      scheduling = [:]
    #endif
    func retire() throws {
      let cb = pending.removeFirst()
      #if Telemetry
        let begin = milliseconds()
      #endif
      let times = try cb.drain()
      #if Telemetry
        wait += milliseconds() - begin
        if scheduling.isEmpty { scheduling = cb.schedule(since: start) }
      #endif
      if times.isEmpty { missing = true }
      spans += times
    }
    for i in 0..<count {
      if pending.count == 2 { try retire() }
      try checkpoint()
      pending.append(try enqueue { try encode($0, i) })
    }
    #if Telemetry
      let ready = milliseconds()
      let encoding = ready - start - wait
    #endif
    try whileRunning()
    #if Telemetry
      let overlap = milliseconds() - ready
    #endif
    while !pending.isEmpty { try retire() }
    #if Telemetry
      lastSubmit = (encoding, overlap, wait)
    #endif
    return missing ? [] : spans
  }
  public func dispatch(
    _ cb: MPSCommandBuffer, _ name: String, _ args: [Tensor], _ params: [UInt32], count: Int
  ) throws {
    if kernels[name] == nil {
      guard let fn = library.makeFunction(name: name) else {
        throw Failure("unknown kernel \(name)")
      }
      kernels[name] = try device.makeComputePipelineState(function: fn)
    }
    guard let p = kernels[name], let e = cb.makeComputeCommandEncoder() else {
      throw Failure("cannot encode \(name)")
    }
    e.setComputePipelineState(p)
    for (i, t) in args.enumerated() { e.setBuffer(t.buffer, offset: t.offset, index: i) }
    e.setBytes(params, length: params.count * 4, index: args.count)
    e.dispatchThreads(
      MTLSize(width: count, height: 1, depth: 1),
      threadsPerThreadgroup: MTLSize(
        width: min(256, p.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
    e.endEncoding()
  }
}
package func processUsage() -> rusage_info_v4? {
  var r = rusage_info_v4()
  let status = withUnsafeMutablePointer(to: &r) {
    proc_pid_rusage(
      getpid(), RUSAGE_INFO_V4,
      UnsafeMutableRawPointer($0).assumingMemoryBound(to: rusage_info_t?.self))
  }
  return status == 0 ? r : nil
}

public func memory(_ d: MTLDevice) throws -> [String: Any] {
  var task = mach_task_basic_info()
  var count = mach_msg_type_number_t(MemoryLayout.size(ofValue: task) / 4)
  let result = withUnsafeMutablePointer(to: &task) {
    $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
      task_info(mach_task_self_, task_flavor_t(MACH_TASK_BASIC_INFO), $0, &count)
    }
  }
  guard let r = processUsage(), result == KERN_SUCCESS else {
    throw Failure("memory accounting failed")
  }
  return [
    "phys_footprint_bytes": r.ri_phys_footprint,
    "peak_footprint_bytes": r.ri_lifetime_max_phys_footprint,
    "resident_bytes": task.resident_size, "metal_allocated_bytes": d.currentAllocatedSize,
  ]
}

extension Runtime {
  package func fluxLibrary() throws -> MTLLibrary {
    guard let url = Bundle.module.url(forResource: "Flux", withExtension: "metal") else {
      throw Failure("missing Flux.metal")
    }
    let options = MTLCompileOptions()
    options.languageVersion = .version4_0
    options.mathMode = .safe
    return try device.makeLibrary(
      source: String(contentsOf: url, encoding: .utf8), options: options)
  }
}
