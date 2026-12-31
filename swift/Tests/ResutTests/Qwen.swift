import Foundation
import MetalPerformanceShadersGraph
import ResutMetal
import Testing

import struct ResutContracts.BundleSpec
@testable import struct ResutEngine.Catalog

@testable import ResutModels

@Test func qwenExactFixtures() throws {
  for turbo in [true, false] {
    let b = BundleSpec.image(turbo)
    let cases = try JSONDecoder().decode(
      QFixtures.self,
      from: Data(contentsOf: fixtureRoot.appendingPathComponent(b.pipeline + "-inputs.json")))
    #expect(cases.cases.count == 5)
    for f in cases.cases.values {
      let g = try Geometry(f.inputs.width, f.inputs.height)
      try f.check(
        g, Schedule(g, b.steps, qwen: true), Tokens(ids: f.token_ids, mask: f.attention_mask))
    }
    #expect(b.capability.max_prompt_tokens == 8205)
    #expect(b.capability.guidance == nil)
    #expect(b.capability.width.multiple_of == 32)
    #expect(b.capability.license == b.license)
    #expect(b.fp32Weights.contains("vae") != turbo)
    #expect(b.fp32Arithmetic.contains("vae"))
    #expect(b.fp32Text == !turbo)
  }
}
@Test func retainedLimit() throws {
  let prefix = [Int64](repeating: 1, count: 14)
  func count(_ ids: [Int64]) throws -> Int { try Tokens(ids: prefix + ids, mask: []).retained() }
  #expect(try count(Array(repeating: 1, count: 8191)) == 8191)
  #expect(throws: (any Error).self) { try count(Array(repeating: 1, count: 8192)) }
  for token: Int64 in [151655, 151656] { #expect(throws: (any Error).self) { try count([token]) } }
}
@Test func qwenGraphs() throws {
  for fast in [true, false] {
    let catalog = try Catalog(.image(fast))
    #expect(catalog.active.count == 822)
    for wide in [false, true] {
      func graph(_ prefix: String = "", decoder: Bool = false) -> Graph {
        var shapes = [String: [Int]]()
        for file in catalog.roles.values {
          for (name, spec) in file where name.hasPrefix(prefix) {
            shapes[String(name.dropFirst(prefix.count))] = spec.shape
          }
        }
        let g = wide && !decoder ? QWitness(shapes) : Graph(shapes)
        g.decoder32 = decoder
        return g
      }
      func check(_ nodes: [Node], _ dims: [[Int]]) {
        #expect(nodes.map { $0.shape?.map(\.intValue) ?? [] } == dims)
      }
      try check(graph("model.language_model.layers.0.").qwen(37, 4096), [[37, 4096]])
      let captionType: MPSDataType = wide || !fast ? .float32 : .bFloat16
      try check(graph().qStart(23, true, captionType), [[23, 4096], [4, 4096]])
      try check(graph().qStart(256, false, captionType), [[256, 4096], [4, 4096], [1, 4096]])
      try check(
        graph("transformer_blocks.0.").qBlock(23, 0),
        [[23, 4096], [1, 32, 23, 128], [1, 32, 23, 128]])
      try check(graph("transformer_blocks.0.").qBlock(256, 23), [[256, 4096]])
      try check(graph("transformer_blocks.0.").qBlock(544, 23), [[544, 4096]])
      try check(graph("model.language_model.layers.0.").qwen(513, 4096), [[513, 4096]])
      if !wide {
        let caption = (fast ? Graph([:]) : QWitness([:])).qConditioning(37)
        #expect(caption.dataType == captionType)
        check([caption], [[23, 4096]])
        for text in [true, false] {
          let start = graph()
          let entry = try start.qStart(23, text, captionType)
          #expect(start.feeds["time"]?.dataType == .float32)
          #expect(start.feeds["x"]?.dataType == (text ? captionType : .float32))
          #expect(entry.allSatisfy { $0.dataType == .float32 })
          let layer = graph("transformer_blocks.0.")
          let outputs = try layer.qBlock(23, text ? 0 : 17)
          #expect(outputs.first?.dataType == .float32)
          if text {
            #expect(outputs[1].dataType == .bFloat16 && outputs[2].dataType == .bFloat16)
          } else {
            #expect(layer.feeds["k"]?.dataType == .bFloat16)
            #expect(layer.feeds["v"]?.dataType == .bFloat16)
          }
        }
      }
      let head = try graph().qHead(256)
      check(head, [[256, 64]])
      #expect(head.first?.dataType == .float32)
      for i in 0..<5 {
        let c = [1152, 1152, 576, 288, 144][i]
        let prefix = "decoder.up_blocks.\(i)."
        try check(
          graph(prefix + "resnets.0.", decoder: true).qResidual([1, 16, 20, i < 2 ? c : c * 2], c),
          [[1, 16, 20, c]])
        if i < 4 {
          try check(graph(prefix, decoder: true).qUp([1, 16, 20, c], i), [[1, 32, 40, c]])
        }
      }
    }
  }
}

@Test func terminalEvaluationCounts() throws {
  let geo = try Geometry(256, 256)
  let z = try Schedule(geo, 9, z: true)
  #expect(z.times.count == 9 && z.evaluations == 8)
  #expect(z.sigmas.suffix(2) == [0, 0])
  for n in [8, 40] { #expect(try Schedule(geo, n, qwen: true).evaluations == n) }
}

@Test func qwenFixedProfile() throws {
  for turbo in [true, false] {
    let b = BundleSpec.image(turbo)
    var request = try Request.read(URL(fileURLWithPath: "tests/fixtures/g5c/pear.json"))
    request.model = b.model
    request.revision = b.pin
    request.parameters.steps = nil
    request.parameters.guidance = nil
    request.parameters.scheduler = nil
    #expect(try request.validate().2 == b.steps)
    request.parameters.steps = b.steps + 1
    #expect(throws: (any Error).self) { try request.validate() }
    request.parameters.steps = b.steps
    request.parameters.guidance = 0
    #expect(throws: (any Error).self) { try request.validate() }
    request.parameters.guidance = nil
    request.width = 272
    #expect(throws: (any Error).self) { try request.validate() }
  }
}

@Test func turboTimeBeforeSinusoid() throws {
  let s = try Schedule(Geometry(512, 512), 8, qwen: true)
  let rounded: [Float] = [
    1, 0.98046875, 0.95703125, 0.9296875, 0.89453125, 0.84375, 0.703125, 0.4140625,
  ]
  #expect(s.times.indices.map { wide(s.modelTime($0)) } == rounded)
  let phaseError = s.times.indices.map {
    1000 * wide(s.modelTime($0)) - 1000 * s.qTime($0)
  }
  #expect(
    phaseError == [
      0, 2.015747, 2.8512573, 3.0614624, -0.54870605, -1.3980103, -1.4089966, -0.50549316,
    ])
}

@Test func isolatedQwenDecoderAllowance() throws {
  var rust = Dictionary(uniqueKeysWithValues: metricNames.map { ($0, 0.0) })
  rust["mean_absolute"] = 2.7476073872698126e-7
  rust["rmse"] = 4.6939292839897e-7
  rust["cosine_distance"] = 2.5546231796624852e-13
  var swift = rust
  swift["mean_absolute"] = 3.1982857090148697e-7
  swift["rmse"] = 4.837408374372684e-7
  swift["cosine_distance"] = 2.6711965972481266e-13
  let limit = 0.013390062308040903 * 1.25
  var bars = ["rmse": limit, "cosine_distance": 0.00014737942663589632 * 1.25]
  func passes(
    _ model: String = "qwen-image-2.1-turbo", _ part: String = "decoder",
    _ stage: String = "vae_decode"
  ) throws -> Bool {
    let report = try qDecision(swift, rust, model: model, part: part, stage: stage, limits: bars)
    return try #require(report["pass"] as? Bool)
  }
  #expect(try passes())
  #expect(try passes("qwen-image-2.1"))
  #expect(try !passes("flux2-klein-4b"))
  #expect(try !passes("qwen-image-2.1-turbo", "trajectory"))
  #expect(try !passes("qwen-image-2.1", "trajectory", "final_image"))
  bars["mean_absolute"] = 1e-5
  #expect(try !passes())
  bars["mean_absolute"] = nil
  swift["rmse"] = limit / 1000
  #expect(try passes())
  swift["rmse"] = (limit / 1000).nextUp
  #expect(try !passes())
  rust["rmse"] = swift["rmse"]
  #expect(try passes())
  swift["cosine_distance"] = .nan
  #expect(throws: (any Error).self) { try passes() }
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["RESUT_GPU_TESTS"] == "1"))
func qwenUnroundedConditioning() throws {
  let gpu = try Runtime()
  // Halfway between adjacent BF16 values. Base retains it and Turbo rounds to one.
  let row = [Float](repeating: 1.00390625, count: 4096)
  let input = try gpu.tensor([15, 4096], .float32, bytes([Float](repeating: 0, count: 14 * 4096) + row))
  for turbo in [false, true] {
    let graph = BundleSpec.image(turbo).fp32Text ? QWitness([:]) : Graph([:])
    let tap = graph.qConditioning(15)
    let block = try Block(gpu, graph.g, graph.feeds, [tap])
    let caption = try gpu.tensor([1, 4096], tap.dataType)
    _ = try gpu.submit { cb in
      try block.encode(cb, ["last": input], [caption]) { throw Failure("unexpected weight " + $0) }
    }
    let expected = turbo ? bytes([UInt16](repeating: bf(1), count: 4096)) : bytes(row)
    #expect(caption.data() == expected)
  }
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["RESUT_GPU_TESTS"] == "1"
  && snapshotPath?.hasSuffix(BundleSpec.image(false).pin) == true))
func qwenProductionConditioning() throws {
  let caption = try productionCaption()
  try #require(caption.type == .float32)
  let x = try floats(caption.data(), "F32")
  #expect(x.allSatisfy(\.isFinite) && x.contains { $0 != wide(bf($0)) })
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["RESUT_GPU_TESTS"] == "1"
  && snapshotPath?.hasSuffix(BundleSpec.image(true).pin) == true))
func qwenTurboProductionConditioning() throws {
  let caption = try productionCaption()
  try #require(caption.type == .bFloat16)
  let x = try floats(caption.data(), "BF16")
  #expect(x.contains { $0 != 0 } && x.allSatisfy { $0.isFinite && $0 == wide(bf($0)) })
}

private func productionCaption() throws -> Tensor {
  let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: dir) }
  let snapshot = try Snapshot(URL(fileURLWithPath: #require(snapshotPath)), receipts: dir)
  let p = try Pipeline(snapshot, Geometry(256, 256))
  let tokens = try snapshot.tokenizer().encode("A green pear on a white ceramic plate.")
  let caption = try p.text(tokens)
  #expect(!p.qWide)
  return caption
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["RESUT_GPU_TESTS"] == "1"))
func qwenBindingLifetimes() throws {
  let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: url) }
  var header = Data(#"{"w":{"dtype":"BF16","shape":[8],"data_offsets":[0,16]}}"#.utf8)
  while header.count % 4 != 0 { header.append(32) }
  let payload = bytes([UInt16](repeating: bf(1), count: 8))
  try (bytes([UInt64(header.count)]) + header + payload).write(to: url)
  let components = ["text_encoder", "transformer"]
  let roles = Dictionary(uniqueKeysWithValues: components.map {
    ($0 + "/test.safetensors", ["w": Spec(dtype: "BF16", shape: [8])])
  })
  let catalog = Catalog(testAssets: [], bundle: .image(true), roles: roles)
  for buffered in [false, true] {
    var opens = 0
    let snapshot = Snapshot(catalog: catalog, asset: { _, allocate in
      opens += 1
      return try IsolatedFile(url, buffered: buffered, allocate: allocate)
    }, converted: false)
    let adapter = ImageGenerator(snapshot: snapshot)
    let model = try ResidentModel(snapshot)
    weak var prior: MTLBuffer?
    weak var previous: Pipeline?
    let jobs = [(256, 20), (256, 20), (256, 30), (320, 30)]
    for (index, (width, rows)) in jobs.enumerated() {
      let p = try adapter.pipeline(for: model, geometry: Geometry(width, 256), rows: rows)
      #expect((previous === p) == (index == 1))
      previous = p
      for component in components {
        try p.stage(component, component) { w in
          #expect(prior == nil)
          let tensor = try w.get("w")
          #expect(tensor.data() == payload)
          #expect((model.mappedBytes == 0) == buffered)
          prior = tensor.buffer
          let other = component == "transformer" ? "text_encoder" : "transformer"
          #expect(throws: Failure.self) { try model.prepare(other) }
        }
        #expect(prior == nil)
        #expect(model.mappedBytes == 0)
      }
    }
    #expect(opens == (buffered ? 8 : 2))
  }
}
