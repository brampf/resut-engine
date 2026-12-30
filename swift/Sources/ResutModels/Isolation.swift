import Foundation
import Metal
import ResutEngine
import ResutMetal

typealias IsolatedFile = ResutEngine.IsolatedFile
typealias SafeFile = ResutEngine.SafeFile
typealias Spec = ResutEngine.Spec
extension IsolatedFile {
  func buffer(_ gpu: Runtime, readAhead: ReadAhead? = nil, ranges: [Range<Int>] = []) throws
    -> MTLBuffer
  {
    if let clone {
      let file = try Mapping(clone.fileDescriptor, size: size)
      readAhead?.start(file, ranges: ranges)
      return try file.buffer(gpu.device)
    }
    guard let owned else { throw Failure("missing backing") }
    let b = try gpu.buffer(size)
    owned.copyBytes(to: b.contents().assumingMemoryBound(to: UInt8.self), count: size)
    return b
  }
}

typealias Entry = ResutEngine.Entry
