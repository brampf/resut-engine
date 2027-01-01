import MetalPerformanceShadersGraph

// Compile the feeds once. Rebind the same logical weight names at every layer.
public final class Block {
  let executable: MPSGraphExecutable
  let inputs: [String], outputs: [Int]
  let shapes: [String: [Int]]
  let results: [[Int]]
  let inputTypes: [String: MPSDataType], outputTypes: [MPSDataType]
  public init(
    _ runtime: Runtime, _ graph: MPSGraph, _ feeds: [String: MPSGraphTensor],
    _ targets: [MPSGraphTensor]
  ) throws {
    let types = Dictionary(
      uniqueKeysWithValues: feeds.values.map {
        ($0, MPSGraphShapedType(shape: $0.shape, dataType: $0.dataType))
      })
    let exe = graph.compile(
      with: MPSGraphDevice(mtlDevice: runtime.device), feeds: types, targetTensors: targets,
      targetOperations: nil, compilationDescriptor: nil)
    guard let order = exe.feedTensors, let out = exe.targetTensors,
      order.count == feeds.count, out.count == targets.count
    else {
      throw Failure("missing compiled graph signature")
    }
    inputs = try order.map { t in
      guard let key = feeds.first(where: { $0.value === t })?.key else {
        throw Failure("unknown feed")
      }
      return key
    }
    outputs = try out.map { t in
      guard let i = targets.firstIndex(where: { $0 === t }) else { throw Failure("unknown output") }
      return i
    }
    shapes = feeds.mapValues { $0.shape?.map(\.intValue) ?? [] }
    inputTypes = feeds.mapValues(\.dataType)
    outputTypes = targets.map(\.dataType)
    results = targets.map { $0.shape?.map(\.intValue) ?? [] }
    executable = exe
  }
  public func encode(
    _ cb: Submission, _ args: [String: Tensor], _ destinations: [Tensor],
    weight: (String) throws -> Tensor
  ) throws {
    #if Telemetry
      let begin = milliseconds()
    #endif
    let data = try inputs.map { key in
      let t = try args[key] ?? weight(key)
      guard t.shape == shapes[key], t.type == inputTypes[key] else {
        throw Failure("wrong input shape for \(key): \(t.shape)")
      }
      return try t.feed()
    }
    guard results == destinations.map({ $0.shape }), outputTypes == destinations.map(\.type) else {
      throw Failure("graph outputs \(results) disagree with buffers \(destinations.map{$0.shape})")
    }
    let out = try outputs.map { try destinations[$0].feed() }
    let descriptor = cb.descriptor()
    #if Telemetry
      let previousAcquisition = cb.acquisitionMS
      let ready = milliseconds()
      cb.feedsMS += ready - begin
    #endif
    _ = executable.encode(to: cb, inputs: data, results: out, executionDescriptor: descriptor)
    #if Telemetry
      // commitAndContinue also acquires a root. Count that interval only once.
      cb.graphMS += milliseconds() - ready - (cb.acquisitionMS - previousAcquisition)
    #endif
  }
}
