import Foundation
import MetalPerformanceShadersGraph
import Synchronization

func parallelRead(_ fd: Int32, _ address: UnsafeMutableRawPointer, _ size: Int) throws {
  let failure = Mutex<Int32>(0)
  let base = Int(bitPattern: address)
  DispatchQueue.concurrentPerform(iterations: 4) { worker in
    // Disjoint byte ranges, joined before the owner can release the buffer.
    var pos = size * worker / 4
    let end = size * (worker + 1) / 4
    while pos < end {
      let n = pread(
        fd, UnsafeMutableRawPointer(bitPattern: base + pos), min(8 << 20, end - pos), off_t(pos))
      if n < 0 && errno == EINTR { continue }
      if n <= 0 {
        let code = n == 0 ? EIO : errno
        failure.withLock { $0 = code }
        return
      }
      pos += n
    }
  }
  let code = failure.withLock { $0 }
  guard code == 0 else { throw Failure("pread failed (errno \(code))") }
}

func load(_ gpu: GPU, _ route: String, _ file: String, expected: UInt64? = nil) throws {
  let checksum = try gpu.pipeline("checksum")
  let fd = open(file, O_RDONLY)
  guard fd >= 0 else { throw Failure("cannot open weights read-only (errno \(errno))") }
  defer { close(fd) }
  var info = stat()
  guard fstat(fd, &info) == 0, info.st_size > 8, (info.st_mode & S_IFMT) == S_IFREG else {
    throw Failure("expected regular safetensors file")
  }
  let size = Int(info.st_size)
  let page = Int(getpagesize())
  let padded = (size + page - 1) / page * page
  let lanes = 1 << 18
  let sums = try gpu.buffer(lanes * 4)
  let start = now()
  let weights: MTLBuffer
  switch route {
  case "mmap":
    guard padded <= gpu.device.maxBufferLength,
      let ptr = mmap(nil, padded, PROT_READ, MAP_PRIVATE, fd, 0), ptr != MAP_FAILED
    else { throw Failure("mmap failed or file exceeds Metal buffer limit") }
    guard
      let b = gpu.device.makeBuffer(
        bytesNoCopy: ptr, length: padded, options: .storageModeShared,
        deallocator: { p, n in munmap(p, n) })
    else {
      munmap(ptr, padded)
      throw Failure("Metal refused read-only no-copy mapping")
    }
    weights = b
  case "pread":
    weights = try gpu.buffer(size)
    try parallelRead(fd, weights.contents(), size)
  default: throw Failure("expected mmap or pread")
  }
  let setup = now() - start
  var previous = expected
  for pass in 1...2 {
    let times = try gpu.run { cb in
      guard let e = cb.makeComputeCommandEncoder() else { throw Failure("no checksum encoder") }
      e.setComputePipelineState(checksum)
      e.setBuffer(weights, offset: 0, index: 0)
      e.setBuffer(sums, offset: 0, index: 1)
      var length = UInt64(size)
      e.setBytes(&length, length: 8, index: 2)
      e.dispatchThreads(
        .init(width: lanes, height: 1, depth: 1),
        threadsPerThreadgroup: .init(width: 256, height: 1, depth: 1))
      e.endEncoding()
    }
    let total = UnsafeBufferPointer(
      start: sums.contents().assumingMemoryBound(to: UInt32.self), count: lanes
    ).reduce(UInt64(0)) { $0 + UInt64($1) }
    guard previous == nil || previous == total else { throw Failure("repeat checksum changed") }
    previous = total
    var row = try memory(gpu.device)
    row["case"] = "load"
    row["backend"] = route
    row["pass"] = pass
    row["file_bytes"] = size
    row["file_backed_bytes"] = route == "mmap" ? size : 0
    row["checksum"] = total
    row["gpu_ms"] = times.0
    row["setup_ms"] = pass == 1 ? setup : 0
    row["wall_ms"] = times.1 + (pass == 1 ? setup : 0)
    try emit(row)
  }
  withExtendedLifetime(weights) {}
}
