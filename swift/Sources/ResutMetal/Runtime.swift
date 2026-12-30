import Foundation
import MetalPerformanceShadersGraph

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
  public var count: Int { shape.reduce(1, *) }
  public var length: Int { count * (type == .bFloat16 ? 2 : 4) }
  public var pointer: UnsafeMutableRawPointer { buffer.contents().advanced(by: offset) }
  public func data() -> Data { Data(bytes: pointer, count: length) }
  public init(_ buffer: MTLBuffer, _ shape: [Int], _ type: MPSDataType = .bFloat16, offset: Int = 0)
    throws
  {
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

public final class Runtime {
  public let device: MTLDevice
  private let queue: MTLCommandQueue
  private let library: MTLLibrary
  private var products: MTLLibrary?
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
    return b
  }
  public func tensor(_ shape: [Int], _ type: MPSDataType = .bFloat16, _ data: Data? = nil) throws
    -> Tensor
  {
    let bytes = shape.reduce(1, *) * (type == .bFloat16 ? 2 : 4)
    let b = try buffer(bytes)
    if let data {
      guard data.count == bytes else { throw Failure("wrong tensor byte count") }
      data.copyBytes(to: b.contents().assumingMemoryBound(to: UInt8.self), count: bytes)
    }
    return try Tensor(b, shape, type)
  }
  public func map(_ fd: Int32, size: Int) throws -> MTLBuffer {
    let page = Int(getpagesize())
    let length = (size + page - 1) / page * page
    guard length <= device.maxBufferLength,
      let ptr = mmap(nil, length, PROT_READ, MAP_PRIVATE, fd, 0), ptr != MAP_FAILED
    else { throw Failure("cannot map weights") }
    guard
      let b = device.makeBuffer(
        bytesNoCopy: ptr, length: length, options: .storageModeShared,
        deallocator: { p, n in munmap(p, n) })
    else {
      munmap(ptr, length)
      throw Failure("Metal refused mapped weights")
    }
    return b
  }
  public func submit(
    whileRunning: () throws -> Void = {}, _ encode: (MPSCommandBuffer) throws -> Void
  ) throws -> Double {
    try autoreleasepool {
      let cb = MPSCommandBuffer(from: queue)
      let first = cb.rootCommandBuffer
      try encode(cb)
      let last = cb.rootCommandBuffer
      cb.commit()
      // Drain the submitted work even if preparation of the next stage fails.
      let preparation = Result { try whileRunning() }
      cb.waitUntilCompleted()
      try preparation.get()
      if let e = first.error ?? last.error { throw e }
      return (last.gpuEndTime - first.gpuStartTime) * 1000
    }
  }
  public func linear(_ cb: MPSCommandBuffer, _ x: Tensor, _ w: Tensor, _ y: Tensor) throws {
    guard x.shape.count == 2, w.shape.count == 2, x.shape[1] == w.shape[1],
      y.shape == [x.shape[0], w.shape[0]],
      [x, w, y].allSatisfy({ $0.type == .bFloat16 && $0.count <= Int(Int32.max) })
    else { throw Failure("invalid MPP linear tensors") }
    let m = x.shape[0]
    let n = w.shape[0]
    let k = x.shape[1]
    try dispatch(
      cb, "linearProduct", [x, w, y], [UInt32(m), UInt32(n), UInt32(k)], count: 0,
      groups: MTLSize(width: (n + 63) / 64, height: (m + 63) / 64, depth: 1))
  }
  public func dispatch(
    _ cb: MPSCommandBuffer, _ name: String, _ args: [Tensor], _ params: [UInt32], count: Int,
    groups: MTLSize? = nil
  ) throws {
    if kernels[name] == nil {
      if groups != nil && products == nil {
        guard let url = Bundle.module.url(forResource: "Products", withExtension: "metal") else {
          throw Failure("missing Products.metal")
        }
        let options = MTLCompileOptions()
        options.languageVersion = .version4_0
        options.mathMode = .safe
        products = try device.makeLibrary(
          source: String(contentsOf: url, encoding: .utf8), options: options)
      }
      let source = groups == nil ? library : products
      guard let fn = source?.makeFunction(name: name) else {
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
    if let groups {
      e.dispatchThreadgroups(
        groups,
        threadsPerThreadgroup: MTLSize(width: 2 * p.threadExecutionWidth, height: 1, depth: 1))
    } else {
      e.dispatchThreads(
        MTLSize(width: count, height: 1, depth: 1),
        threadsPerThreadgroup: MTLSize(
          width: min(256, p.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
    }
    e.endEncoding()
  }
}
public func memory(_ d: MTLDevice) throws -> [String: Any] {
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
