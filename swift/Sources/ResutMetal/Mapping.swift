import Foundation
import Metal
import os

// Immutable, read-only mapping. Both Metal and each outstanding read-ahead
// job retain it, so a hint cannot race munmap even on a failed load.
public final class Mapping: @unchecked Sendable {
  let base: UnsafeMutableRawPointer
  let length: Int
  public init(_ fd: Int32, size: Int) throws {
    let page = Int(getpagesize())
    guard size > 0, size <= Int.max - page else { throw Failure("invalid mapping size") }
    length = (size + page - 1) / page * page
    // The unlinked clone isolates weights. MAP_PRIVATE makes Metal wiring
    // copy every page into anonymous memory, even with PROT_READ.
    guard let p = mmap(nil, length, PROT_READ, MAP_SHARED, fd, 0), p != MAP_FAILED else {
      throw Failure("cannot map weights")
    }
    base = p
  }
  deinit { munmap(base, length) }
  public func buffer(_ device: MTLDevice) throws -> MTLBuffer {
    guard length <= device.maxBufferLength,
      let b = device.makeBuffer(
        bytesNoCopy: base, length: length, options: .storageModeShared,
        deallocator: { [self] _, _ in withExtendedLifetime(self) {} })
    else { throw Failure("Metal refused mapped weights") }
    return b
  }
}

public final class ReadAhead {
  private let queue: DispatchQueue
  private let stopped = OSAllocatedUnfairLock(initialState: false)
  #if Telemetry
    private let textHints = OSAllocatedUnfairLock(initialState: 0.0)
    package func takeTextHints() -> Double {
      textHints.withLock { value in
        defer { value = 0 }
        return value
      }
    }
  #endif
  public init(foreground: Bool = false) {
    queue = DispatchQueue(label: "Weight read ahead", qos: foreground ? .userInitiated : .utility)
  }
  // Finish issuing outstanding hints before Metal faults a large cold mapping.
  package func finish() { queue.sync {} }
  package static func pages(_ ranges: [Range<Int>], page: Int) -> [Range<Int>] {
    var spans = [Range<Int>]()
    for r in ranges.sorted(by: { $0.lowerBound < $1.lowerBound }) where !r.isEmpty {
      var start = r.lowerBound / page * page
      var end = (r.upperBound + page - 1) / page * page
      if let previous = spans.last, previous.upperBound >= start {
        start = previous.lowerBound
        end = max(end, previous.upperBound)
        spans.removeLast()
      }
      spans.append(start..<end)
    }
    return spans
  }
  package func start(
    _ file: Mapping, ranges: [Range<Int>], text: Bool = false,
    cancelled: @escaping @Sendable () -> Bool = { false }
  ) {
    let spans = Self.pages(ranges, page: Int(getpagesize()))
    #if Telemetry
      let record = textHints
    #endif
    queue.async { [stopped] in
      #if Telemetry
        let begin = milliseconds()
        defer { if text { record.withLock { $0 += milliseconds() - begin } } }
      #endif
      let chunk = 16 << 20
      for span in spans {
        if stopped.withLock({ $0 }) || cancelled() { return }
        DispatchQueue.concurrentPerform(iterations: 4) { lane in
          for offset in stride(
            from: span.lowerBound + lane * chunk, to: span.upperBound, by: 4 * chunk)
          {
            if stopped.withLock({ $0 }) || cancelled() { return }
            _ = madvise(file.base + offset, min(chunk, span.upperBound - offset), MADV_WILLNEED)
          }
        }
      }
    }
  }
  public func cancel() {
    stopped.withLock { $0 = true }
    finish()
  }
  deinit { cancel() }
}
