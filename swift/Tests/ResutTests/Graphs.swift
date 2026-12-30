import Foundation
import MetalPerformanceShadersGraph
import ResutMetal
import Testing

@testable import ResutModels

@Test func graphShapes() throws {
  let snapshot = try Snapshot(URL(fileURLWithPath: "."))
  var precision = Set<Precision>()
  func graph(_ prefix: String) -> Graph {
    var shapes = [String: [Int]]()
    for file in snapshot.roles.values {
      for (key, spec) in file where key.hasPrefix(prefix) {
        shapes[String(key.dropFirst(prefix.count))] = spec.shape
      }
    }
    return Graph(shapes, precision)
  }
  func check(_ outputs: [MPSGraphTensor], _ shapes: [[Int]], _ types: [MPSDataType]? = nil) {
    #expect(outputs.map { $0.shape?.map(\.intValue) ?? [] } == shapes)
    #expect(
      outputs.map(\.dataType) == (types ?? Array(repeating: precision.state, count: outputs.count)))
  }
  let combinations: [Set<Precision>] = [
    [.small32, .residual32, .mod32, .solver32, .qk32],
    [.mod32, .residual32, .qk32, .attention32, .small32, .solver32],
    [.mod32, .residual32, .rope32, .attention32], [.mod32, .solver32],
  ]
  for variant in Precision.allCases.map({ Set([$0]) }) + combinations {
    precision = variant
    let stream: MPSDataType =
      variant.contains(.residual32) || variant.contains(.all32) ? .float32 : .bFloat16
    let mods: MPSDataType =
      variant.contains(.mod32) || variant.contains(.all32) ? .float32 : .bFloat16
    let text = graph("model.layers.0.")
    try check(text.qwen(), [[512, 2560]], [stream])
    #expect(text.feeds["x"]?.dataType == stream)
    #expect(
      text.feeds["cos"]?.dataType
        == (variant.contains(.qk32) || variant.contains(.all32) ? .float32 : .bFloat16))
    #expect(text.feeds["self_attn.q_proj.weight"]?.dataType == .bFloat16)
    let start = graph("")
    let wide = variant.contains(.solver32)
    try check(start.start(320, fpLatent: wide), [[832, 3072], [17, 3072]], [stream, mods])
    #expect(start.feeds["latent"]?.dataType == (wide ? .float32 : .bFloat16))
    try check(graph("transformer_blocks.0.").dual(832), [[832, 3072]], [stream])
    let joint = graph("single_transformer_blocks.0.attn.")
    try check(joint.joint(832), [[832, 3072]], [stream])
    #expect(joint.feeds["mods"]?.dataType == mods)
    #expect(joint.feeds["x"]?.dataType == stream)
    try check(graph("").last(320), [[320, 128]])
  }
  precision = [.mpp, .rope32, .attention32]
  try check([graph("model.layers.0.").qwenAttention(nil)], [[512, 4096]])
  let joint = graph("single_transformer_blocks.0.attn.")
  try check([joint.jointFeatures(joint.input("z", [832, 27648]), 832)], [[832, 12288]])
  precision = []
  try check(
    graph("decoder.mid_block.attentions.0.").spatial([1, 32, 40, 512]),
    Array(repeating: [1, 1, 1280, 512], count: 3))
  try check(
    graph("decoder.up_blocks.2.upsamplers.0.conv.").convolution([1, 128, 160, 256], 3, true),
    [[1, 256, 320, 256]])
}
@Test(.enabled(if: ProcessInfo.processInfo.environment["RESUT_GPU_TESTS"] == "1"))
func offsetBinding() throws {
  let runtime = try Runtime()
  let ids = try runtime.tensor([2], .uInt32, bytes([UInt32(1), 0]))
  let a = try runtime.tensor([2, 16])
  let b = try runtime.tensor([2, 16])
  let g = Graph([:])
  let x = g.input("x", [2, 16])
  let block = try Block(runtime, g.g, g.feeds, [g.add(x, x)])
  func check(_ src: Tensor) throws {
    let input = src.data().withUnsafeBytes { Array($0.bindMemory(to: UInt16.self)) }
    _ = try runtime.submit { cb in
      try block.encode(cb, ["x": src], [a]) { throw Failure("unexpected weight \($0)") }
      try runtime.dispatch(cb, "embedding", [src, ids, b], [16], count: 32)
    }
    #expect(a.data() == bytes(input.map { bf(2 * wide($0)) }), "graph offset \(src.offset)")
    #expect(
      b.data() == bytes(Array(input.suffix(16) + input.prefix(16))), "kernel offset \(src.offset)")
  }
  for offset in [8, 16, 256] {
    let src = try Tensor(runtime.buffer(4096), [2, 16], offset: offset)
    bytes((0..<32).map { bf(Float($0)) }).copyBytes(
      to: src.pointer.assumingMemoryBound(to: UInt8.self), count: 64)
    try check(src)
  }
  if let path = snapshotPath {
    let snapshot = try Snapshot(URL(fileURLWithPath: path))
    for component in ["text_encoder", "transformer"] {
      for file in try snapshot.files(component) {
        try autoreleasepool {
          let mapped = try runtime.map(file.file.fileDescriptor, size: file.size)
          let entries = file.entries.values.filter { $0.length >= 64 }.sorted {
            $0.offset < $1.offset
          }
          for entry in [entries.first, entries.last].compactMap({ $0 }) {
            try check(Tensor(mapped, [2, 16], offset: entry.offset))
          }
        }
      }
    }
  }
}
@Test(.enabled(if: ProcessInfo.processInfo.environment["RESUT_GPU_TESTS"] == "1"))
func schedulerRounding() throws {
  let r = try Runtime()
  let delta: Float = -0.077913
  let x = (0..<4096).map { bf(Float($0 % 127 - 63) / 43) }
  let v = (0..<4096).map { bf(Float($0 % 89 - 31) / 7) }
  let expected = zip(x, v).map { bf(wide($0.0) + rounded(wide($0.1) * delta)) }
  let a = try r.tensor([4096], .bFloat16, bytes(x))
  let b = try r.tensor([4096], .bFloat16, bytes(v))
  let y = try r.tensor([4096])
  _ = try r.submit { try r.dispatch($0, "euler", [a, b, y], [delta.bitPattern], count: y.count) }
  #expect(y.data() == bytes(expected))
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["RESUT_GPU_TESTS"] == "1"))
func packedRows() throws {
  let runtime = try Runtime()
  for (shape, type) in [([768, 64, 1], MPSDataType.float32), ([1, 16, 32, 3], .bFloat16)] {
    let values = (0..<shape.reduce(1, *)).map { Float($0 % 127 - 63) }
    func encode(_ a: [Float]) -> Data { type == .float32 ? bytes(a) : bytes(a.map(bf)) }
    let src = try runtime.tensor(shape, type, encode(values))
    let dst = try runtime.tensor(shape, type)
    let array = try src.feed().mpsndarray()
    #expect(array.userBuffer() === src.buffer)
    #expect(array.resourceSize() == src.length)
    let g = Graph([:])
    let x = g.input("x", shape, type)
    let block = try Block(runtime, g.g, g.feeds, [g.add(x, x)])
    _ = try runtime.submit { cb in
      try block.encode(cb, ["x": src], [dst]) { throw Failure("unexpected weight \($0)") }
    }
    #expect(dst.data() == encode(values.map { 2 * $0 }))
  }
}
