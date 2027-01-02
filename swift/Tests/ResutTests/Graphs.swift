import Foundation
import MetalPerformanceShadersGraph
import Testing

import struct ResutEngine.Catalog

@testable import ResutMetal
@testable import ResutModels

@Test func optionalDeviceIntervals() {
  var reads = 0
  let valid = deviceIntervals([1.0]) { a in
    reads += 1
    return (a, a + 1)
  }
  #if Telemetry
    #expect(reads == 1 && valid == [1.0...2.0])
  #else
    #expect(reads == 0 && valid.isEmpty)
  #endif
  for end in [0.0, Double.nan, Double.infinity, 0.5] {
    #expect(deviceIntervals([2.0, end]) { (1.0, $0) }.isEmpty)
  }
}

@Test func graphShapes() throws {
  final class KleinGraph: Graph {
    var rotations = 0
    override func rotate(_ x: Node, _ n: Int, _ heads: Int) -> Node {
      rotations += 1
      #expect(x.dataType == .float32)
      let rotated = super.rotate(x, n, heads)
      #expect(rotated.dataType == .bFloat16)
      return rotated
    }
  }
  let snapshot = try Catalog()
  func shapes(_ prefix: String) -> [String: [Int]] {
    var shapes = [String: [Int]]()
    for file in snapshot.roles.values {
      for (key, spec) in file where key.hasPrefix(prefix) {
        shapes[String(key.dropFirst(prefix.count))] = spec.shape
      }
    }
    return shapes
  }
  func check(_ outputs: [MPSGraphTensor], _ shapes: [[Int]], _ types: [MPSDataType]? = nil) {
    #expect(outputs.map { $0.shape?.map(\.intValue) ?? [] } == shapes)
    #expect(
      outputs.map(\.dataType) == (types ?? Array(repeating: .bFloat16, count: outputs.count)))
  }
  let stream: MPSDataType = .float32
  let mods: MPSDataType = .float32
  let text = FP32TextGraph(shapes("model.layers.0."))
  try check(text.qwen(), [[512, 2560]], [stream])
  #expect(text.feeds["x"]?.dataType == stream)
  for key in ["cos", "sin", "mask"] { #expect(text.feeds[key]?.dataType == .float32) }
  #expect(try text.weight("self_attn.q_proj.weight").dataType == .float32)
  #expect(text.feeds["self_attn.q_proj.weight"]?.dataType == .bFloat16)
  let start = Graph(shapes(""))
  try check(start.start(320), [[832, 3072], [17, 3072]], [stream, mods])
  #expect(start.feeds["text"]?.dataType == .bFloat16)
  #expect(start.feeds["latent"]?.dataType == .float32)
  #expect(start.feeds["time"]?.dataType == .float32)
  let dual = KleinGraph(shapes("transformer_blocks.0."))
  try check(dual.dual(832), [[832, 3072]], [stream])
  #expect(dual.rotations == 2)
  let joint = KleinGraph(shapes("single_transformer_blocks.0.attn."))
  try check(joint.joint(832), [[832, 3072]], [stream])
  #expect(joint.rotations == 2)
  #expect(joint.feeds["mods"]?.dataType == mods)
  #expect(joint.feeds["x"]?.dataType == stream)
  let last = Graph(shapes(""))
  try check(last.last(320), [[320, 128]], [.float32])
  #expect(last.modulate(last.input("image", [320, 3072], .float32), 15, final: true).dataType == .float32)
  try check(
    Graph(shapes("decoder.mid_block.attentions.0.")).spatial([1, 32, 40, 512]),
    Array(repeating: [1, 1, 1280, 512], count: 3))
  try check(
    Graph(shapes("decoder.up_blocks.2.upsamplers.0.conv.")).convolution([1, 128, 160, 256], 3, true),
    [[1, 256, 320, 256]])
}
@Test(.enabled(if: ProcessInfo.processInfo.environment["RESUT_GPU_TESTS"] == "1"))
func offsetBinding() throws {
  let runtime = try Runtime()
  let ids = try runtime.tensor([2], .uInt32, bytes([UInt32(1), 0]))
  let a = try runtime.tensor([2, 16])
  let b = try runtime.tensor([2, 16], .float32)
  let g = Graph([:])
  let x = g.input("x", [2, 16])
  let block = try Block(runtime, g.g, g.feeds, [g.add(x, x)])
  func check(_ src: Tensor) throws {
    let input = src.data().withUnsafeBytes { Array($0.bindMemory(to: UInt16.self)) }
    _ = try runtime.submit { cb in
      try block.encode(cb, ["x": src], [a]) { throw Failure("unexpected weight \($0)") }
      try runtime.dispatch(cb, "embedding32", [src, ids, b], [16], count: 32)
    }
    #expect(a.data() == bytes(input.map { bf(2 * wide($0)) }), "graph offset \(src.offset)")
    #expect(
      b.data() == bytes((input.suffix(16) + input.prefix(16)).map(wide)),
      "kernel offset \(src.offset)")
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
      for file in try snapshot.files(component, allocate: { MetalStorage(try runtime.buffer($0)) })
      {
        try autoreleasepool {
          let mapped = try file.file.buffer(runtime)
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
  let delta: Float = -0.125
  let x = (0..<4096).map { Float($0 % 127 - 63) / 43 }
  let v = (0..<4096).map { Float($0 % 89 - 31) / 7 }
  let expected = zip(x, v).map { $0 + $1 * delta }
  let a = try r.tensor([4096], .float32, bytes(x))
  let b = try r.tensor([4096], .float32, bytes(v))
  let y = try r.tensor([4096], .float32)
  _ = try r.submit { try r.dispatch($0, "euler32", [a, b, y], [delta.bitPattern], count: y.count) }
  #expect(y.data() == bytes(expected))
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["RESUT_GPU_TESTS"] == "1"))
func kleinUnpack() throws {
  let r = try Runtime()
  let h = 2, w = 3
  let x = (0..<(h * w * 128)).map { Float($0 - 379) / 137 }
  let mean = (0..<128).map { bf(Float($0 - 64) / 171) }
  let variance = (0..<128).map { bf(Float($0 % 31) / 17) }
  let sample = try r.tensor([h * w, 128], .float32, bytes(x))
  let m = try r.tensor([128], .bFloat16, bytes(mean))
  let v = try r.tensor([128], .bFloat16, bytes(variance))
  let out = try r.tensor([1, 2 * h, 2 * w, 32])
  _ = try r.submit {
    try r.dispatch($0, "unpack", [sample, m, v, out], [UInt32(w)], count: out.count)
  }
  var expected = [UInt16]()
  for row in 0..<(2 * h) {
    for col in 0..<(2 * w) {
      let token = row / 2 * w + col / 2
      for channel in 0..<32 {
        let f = channel * 4 + row % 2 * 2 + col % 2
        let scale = sqrtf(wide(variance[f]) + 0.0001)
        expected.append(bf(x[token * 128 + f] * scale + wide(mean[f])))
      }
    }
  }
  #expect(out.data() == bytes(expected))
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

@Test(.enabled(if: ProcessInfo.processInfo.environment["RESUT_GPU_TESTS"] == "1"))
func residualRMS() throws {
  let r = try Runtime()
  let g = Graph(["norm.weight": [2]])
  let y = try g.rms(g.input("x", [1, 2], .float32), "norm")
  let op = try Block(r, g.g, g.feeds, [y])
  let x = try r.tensor([1, 2], .float32, bytes([Float(1.003), 0.997]))
  let w = try r.tensor([2], .bFloat16, bytes([bf(1.5), bf(1.5)]))
  let out = try r.tensor([1, 2])
  _ = try r.submit { try op.encode($0, ["x": x], [out]) { _ in w } }
  // Premature BF16 normalization gives 1.5 for the first lane.
  #expect(out.data() == bytes([bf(1.5078125), bf(1.4921875)]))
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["RESUT_GPU_TESTS"] == "1"))
func rotatedHeadsRoundOnce() throws {
  let r = try Runtime()
  let g = Graph(["norm.weight": [128]])
  let shape = [1, 1, 1, 128]
  let q = try g.rms32(g.input("q", shape), "norm")
  let rotated = g.rotate(q, 1, 1)
  let op = try Block(r, g.g, g.feeds, [rotated])
  func pairs(_ a: Float, _ b: Float) -> Data {
    bytes((0..<128).map { bf($0.isMultiple(of: 2) ? a : b) })
  }
  let x = try r.tensor(shape, .bFloat16, pairs(2, 3))
  let w = try r.tensor([128], .bFloat16, pairs(1.5, 0.75))
  let c = try r.tensor([1, 64, 1], .float32, bytes(Array(repeating: cosf(0.5), count: 64)))
  let s = try r.tensor([1, 64, 1], .float32, bytes(Array(repeating: sinf(0.5), count: 64)))
  let out = try r.tensor(shape)
  _ = try r.submit { try op.encode($0, ["q": x, "cos": c, "sin": s], [out]) { _ in w } }
  // Rotating (3, 2.25) / sqrt(6.5 + 1e-6) by half a radian. Rounding first gives (0.61328125, 1.34375).
  #expect(out.data() == pairs(0.609375, 1.3359375))
}

@Test func checkedTensorLayout() throws {
  #expect(throws: Failure.self) { try Tensor.layout([0, 2], .float32) }
  #expect(throws: Failure.self) { try Tensor.layout([Int.max, 2], .bFloat16) }
  #expect(throws: Failure.self) { try Tensor.layout([1], .float16) }
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["RESUT_GPU_TESTS"] == "1"))
func graphComputeGraph() throws {
  let r = try Runtime()
  let a = try r.tensor([2, 16], .bFloat16, bytes(Array(repeating: bf(1), count: 32)))
  let b = try r.tensor(a.shape)
  let g = Graph([:])
  let x = g.input("x", a.shape)
  let op = try Block(r, g.g, g.feeds, [g.add(x, x)])
  func chain(_ cb: Submission, split: Bool) throws {
    try op.encode(cb, ["x": a], [b]) { _ in throw Failure("unexpected feed") }
    if split { cb.commitAndContinue() }
    try r.dispatch(cb, "residual", [a, b], [0], count: a.count)
    if split { cb.commitAndContinue() }
    try op.encode(cb, ["x": b], [a]) { _ in throw Failure("unexpected feed") }
  }
  _ = try r.submit { try chain($0, split: false) }
  #expect(a.data() == bytes(Array(repeating: bf(6), count: 32)))
  enum Stop: Error { case encoding }
  do {
    _ = try r.submit {
      try chain($0, split: true)
      throw Stop.encoding
    }
    Issue.record("encoding failure was swallowed")
  } catch Stop.encoding {}
  #expect(a.data() == bytes(Array(repeating: bf(36), count: 32)))
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["RESUT_GPU_TESTS"] == "1"))
func isolatedMetalBuffers() throws {
  let r = try Runtime()
  let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: url) }
  let data = bytes(Array(repeating: bf(2), count: 16384))
  for buffered in [false, true] {
    try data.write(to: url)
    let file = try IsolatedFile(
      url, buffered: buffered, allocate: { MetalStorage(try r.buffer($0)) })
    let buffer = try file.buffer(r)
    if buffered { #expect(buffer.contents() == file.storage?.pointer) }
    let x = try Tensor(buffer, [16384])
    let y = try r.tensor(x.shape, .bFloat16, data)
    let handle = try FileHandle(forWritingTo: url)
    try handle.truncate(atOffset: 0)
    try handle.close()
    try Data(repeating: 0, count: data.count).write(to: url, options: .atomic)
    _ = try r.submit { try r.dispatch($0, "residual", [x, y], [0], count: x.count) }
    #expect(y.data() == bytes(Array(repeating: bf(4), count: x.count)))
  }
}

@Test(
  .enabled(if: snapshotPath != nil && ProcessInfo.processInfo.environment["RESUT_GPU_TESTS"] == "1")
)
func cancelBetweenEvaluations() throws {
  let snapshot = try Snapshot(URL(fileURLWithPath: try #require(snapshotPath)))
  let model = try ResidentModel(snapshot)
  let geo = try Geometry(256, 256)
  let p = Pipeline(model, geo)
  let x = try model.gpu.tensor(
    snapshot.z ? geo.sample : [geo.n, snapshot.qwen ? 64 : 128], snapshot.z ? .float32 : .bFloat16)
  let text = try model.gpu.tensor(
    snapshot.z ? [23, 2560] : snapshot.qwen ? [23, 4096] : [512, 7680],
    snapshot.catalog.bundle.conditioningType)
  var checkpoints = 0
  var submitted = false
  do {
    _ = try p.denoise(
      x, text,
      Schedule(
        geo, snapshot.qwen ? snapshot.catalog.bundle.steps : 4, z: snapshot.z, qwen: snapshot.qwen),
      checkpoint: {
        checkpoints += 1
        if !snapshot.qwen && checkpoints == 2 { throw CancellationError() }
      }, whileRunning: {
        // Qwen calls this after enqueueing the first image pass, before draining it.
        if snapshot.qwen {
          submitted = true
          throw CancellationError()
        }
      })
    Issue.record("cancellation was ignored")
  } catch is CancellationError {}
  #expect(snapshot.qwen ? submitted : checkpoints == 2)
  #if Telemetry
    #expect((p.timings["denoiser_gpu_ms"] ?? 0) > 0)
    #expect(p.timings["denoiser_gap_ms"] == nil)
  #endif
  if snapshot.qwen {
    #expect(p.qScratch == nil)
    let before = try model.prepare("transformer").get("img_in.weight").pointer
    let size = model.mappedBytes
    #expect(size > 0)
    model.releaseBindings()
    #expect(model.mappedBytes == 0)
    let after = try model.prepare("transformer").get("img_in.weight").pointer
    #expect(before == after)
    #expect(model.mappedBytes == size)
    return
  }
  let other = Pipeline(model, try Geometry(304, 432))
  let key = snapshot.z ? "all_x_embedder.2-1.weight" : "x_embedder.weight"
  let a = try p.prepare("transformer").get(key)
  let b = try other.prepare("transformer").get(key)
  #expect(a.buffer === b.buffer)
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["RESUT_GPU_TESTS"] == "1"))
func qwenArenaOffsets() throws {
  let r = try Runtime()
  r.useTransientHeaps()
  let arena = try r.buffer(4 * 16384)
  let views = try (0..<4).map { try Tensor(arena, [1, 16, 16, 16], .float32, offset: $0 * 16384) }
  for i in [0, 3] {
    views[i].pointer.initializeMemory(as: Float.self, repeating: Float(i + 1), count: 4096)
  }
  let g = Graph([:])
  let x = g.input("x", views[0].shape, .float32)
  let skip = g.input("skip", views[3].shape, .float32)
  let add = try Block(r, g.g, g.feeds, [g.add(x, skip)])
  _ = try r.submit { cb in
    for i in 0..<6 {
      try add.encode(cb, ["x": views[i % 3], "skip": views[3]], [views[(i + 1) % 3]]) { _ in
        throw Failure("unexpected weight")
      }
    }
  }
  #expect(views[0].data() == bytes(Array(repeating: Float(25), count: 4096)))
  #expect(views[3].data() == bytes(Array(repeating: Float(4), count: 4096)))
}

@Test func firstRootTiming() {
  let d = schedulingTimes(100, 111, 113, 139)
  #expect(d["encode_to_commit_ms"] == 11)
  #expect(d["commit_to_kernel_ms"] == 2)
  #expect(d["kernel_to_gpu_ms"] == 26)
  #expect(d["commit_to_gpu_ms"] == 28)
  #expect(schedulingTimes(100, 111, 0, 139)["kernel_to_gpu_ms"] == nil)
  #expect(schedulingTimes(100, 111, 113, 0)["commit_to_gpu_ms"] == nil)
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["RESUT_GPU_TESTS"] == "1"))
func mappedWeightsStayFileBacked() throws {
  let host = mach_host_self()
  defer { mach_port_deallocate(mach_task_self_, host) }
  func cowFaults() throws -> UInt64 {
    var stats = vm_statistics64_data_t()
    let words = MemoryLayout.size(ofValue: stats) / MemoryLayout<integer_t>.stride
    var count = mach_msg_type_number_t(words)
    let result = withUnsafeMutablePointer(to: &stats) {
      $0.withMemoryRebound(to: integer_t.self, capacity: words) {
        host_statistics64(host, HOST_VM_INFO64, $0, &count)
      }
    }
    try #require(result == KERN_SUCCESS)
    return stats.cow_faults
  }

  let size = 256 << 20
  let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: url) }
  let chunk = Data(repeating: 0x5a, count: 1 << 20)
  try chunk.write(to: url)
  let writer = try FileHandle(forWritingTo: url)
  for _ in 0..<(size / chunk.count) { try writer.write(contentsOf: chunk) }
  try writer.close()
  let file = try FileHandle(forReadingFrom: url)
  let device = try #require(MTLCreateSystemDefaultDevice())
  let queue = try #require(device.makeCommandQueue())
  let cb = try #require(queue.makeCommandBuffer())
  let blit = try #require(cb.makeBlitCommandEncoder())
  let out = try #require(device.makeBuffer(length: size, options: .storageModeShared))
  memset(out.contents(), 0, size)

  let before = try cowFaults()
  let src = try Mapping(file.fileDescriptor, size: size).buffer(device)
  blit.copy(from: src, sourceOffset: 0, to: out, destinationOffset: 0, size: size)
  blit.endEncoding()
  cb.commit()
  cb.waitUntilCompleted()
  let copied = try (cowFaults() - before) * UInt64(getpagesize())
  try #require(cb.status == .completed)
  #expect(memcmp(out.contents(), src.contents(), size) == 0)
  // System-wide counter: allow 128 MiB of unrelated COW during the blit.
  // Wiring a private mapping alone copies all 256 MiB.
  #expect(copied < UInt64(size / 2))
}
