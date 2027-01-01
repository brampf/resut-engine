import Foundation
import Metal
import ResutEngine
import ResutMetal

typealias IsolatedFile = ResutEngine.IsolatedFile
typealias SafeFile = ResutEngine.SafeFile
typealias Spec = ResutEngine.Spec
final class MetalStorage: WeightStorage {
  let buffer: MTLBuffer
  init(_ buffer: MTLBuffer) { self.buffer = buffer }
  var pointer: UnsafeMutableRawPointer { buffer.contents() }
}
extension IsolatedFile {
  func buffer(_ gpu: Runtime, readAhead: ReadAhead? = nil, ranges: [Range<Int>] = []) throws
    -> MTLBuffer
  {
    if let storage = storage as? MetalStorage { return storage.buffer }
    if let clone {
      let file = try Mapping(clone.fileDescriptor, size: size)
      readAhead?.start(file, ranges: ranges) { [token = Cancellation.loading] in
        token?.requested == true
      }
      return try file.buffer(gpu.device)
    }
    throw Failure("missing Metal backing")
  }
}

typealias Entry = ResutEngine.Entry
