import Foundation
import ResutMetal
import Synchronization
import Testing

import struct ResutContracts.BundleSpec
import struct ResutContracts.EffectiveSettings
import struct ResutContracts.GenerationRequest
import struct ResutContracts.StructuredError
import enum ResutContracts.Wire
import struct ResutEngine.Receipts
import struct ResutEngine.Tokenizer

@testable import ResutModels

@Test func serviceNoise() throws {
  let noise = try Noise()
  for (seed, count, hash) in [
    (UInt64(0), 8, "08667a696bbe6f6bcd0500fca61d10d7f9d49a5368a305b3a24f392777195e1a"),
    (42, 32768, "fb5514dce2a269717df34a52ce671fc54159d73db613316f865a5d2ca5022cb6"),
    (
      0x1234_5678_abcd_ef01, 131072,
      "42cb86866eedceaee05dfa6fe4448ee4932060e403d779e0fe9791ad1f6172e1"
    ), (8_675_309, 1_843_200, "4ba5c2f0756cedf4a595c8872f3e88e9e2d721952217cf9981f17f4cb21cddf6"),
  ] {
    #expect(digest(noise.klein(seed: seed, count: count)) == hash)
  }
  // Records this implementation. The known answers and exact quantiles check correctness.
  #expect(
    digest(noise.zImage(seed: 42, count: 32768))
      == "181bd0d7b1f74e5b4e0d46d2e62713a597948a31e2ee13fce18c772f7dca2d14")
}

@Test func threefryKnownAnswers() {
  #expect(Threefry(0, 0).block(0, 0) == (0x6b200159, 0x99ba4efe))
  #expect(Threefry(.max, .max).block(.max, .max) == (0x1cb996fc, 0xbb002be7))
  #expect(Threefry(0x13198a2e, 0x03707344).block(0x243f6a88, 0x85a308d3)
    == (0xc4923a9c, 0x483df7a0))
}

@Test func normalQuantiles() throws {
  let noise = try Noise()
  var bfError = 0.0, fpError = 0.0, bfAbsolute = 0.0, fpAbsolute = 0.0, tail = 0.0
  var worst: UInt32 = 0
  func check(_ word: UInt32, _ exact: Double) {
    let unit = Double(Float(exact).ulp)
    let b = abs(Double(wide(noise.normal(word))) - exact)
    let f = abs(Double(normal32(word)) - exact)
    guard b.isFinite, f.isFinite else {
      bfError = .infinity
      fpError = .infinity
      return
    }
    bfError = max(b / (unit * 65536), bfError)
    bfAbsolute = max(b, bfAbsolute)
    fpAbsolute = max(f, fpAbsolute)
    if f / unit > fpError { worst = word }
    fpError = max(f / unit, fpError)
    if abs(exact) > 3 { tail = max(f / unit, tail) }
  }

  // Solve erf(z/sqrt(2)) = x in Double. Use the complementary function
  // in the tails to avoid cancellation. Start Newton at the previous quantile.
  func quantile(_ x: Double, from previous: Double) -> Double {
    var z = previous
    for _ in 0..<10 {
      let r = x < 0.5 ? x - erf(z / sqrt(2)) : erfc(z / sqrt(2)) - (1 - x)
      let delta = r * sqrt(Double.pi / 2) * exp(z * z / 2)
      z += delta
      // Allow for rounding in erf and the Newton step (under 2^-24 FP32 ulp).
      if abs(delta) <= 16 * z.ulp { return z }
    }
    return .nan
  }
  var z = 0.0
  let end: UInt32 = (1 << 24) - 1
  for i in 0...end {
    z = quantile(Double(i) * 0x1p-24, from: z)
    // Invert the uniform mapping on its exact lattice. Above half
    // probability, rounding to Float leaves only odd numerators.
    check((end - i) << 7, -z)
    if i % 2 == 1 { check((end + i) << 7, z) }
  }
  // The Float just below 1/4 is the one exception. Its centered
  // magnitude is just below 1/2, where the spacing halves.
  check(0x3fff_ffc0, -quantile(0.5 - 0x1p-25, from: 0))
  check(1, -z)
  check(.max, z)
  print("BF16 max \(bfAbsolute), \(bfError) ulp. FP32 max \(fpAbsolute), \(fpError) ulp at \(worst), tail \(tail) ulp.")
  // Test the fused approximation end to end on every attainable argument.
  // Allow two low bits of the 24-bit significand (4 ulps) for the rounded
  // log, polynomial and scaling. Scaling alone can cost nearly one ulp
  // (rounded sqrt(2) contributes <0.29 and the product <=0.5).
  // BF16 rounding adds half a BF16 ulp, with 16 fewer fraction bits.
  #expect(bfError <= 0.5 + 4.0 / 65536)
  #expect(fpError <= 4)
}

@Test func bounds() throws {
  let valid = #"{"x":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}"#
  func parse(_ s: String) throws -> [String: Entry] {
    try SafeFile.parse(
      Data(s.utf8), size: s.utf8.count + 12, expected: ["x": Spec(dtype: "BF16", shape: [2])])
  }
  #expect(try parse(valid)["x"]?.length == 4)
  for bad in ["[true]", "[-2]", "[2.0]", "[9223372036854775807]", "[1,2]"] {
    #expect(throws: (any Error).self) {
      try parse(valid.replacingOccurrences(of: "[2]", with: bad))
    }
  }
  for bad in ["[1,5]", "[4,0]", "[0,3]", "[0,4,0]"] {
    #expect(throws: (any Error).self) {
      try parse(valid.replacingOccurrences(of: "[0,4]", with: bad))
    }
  }
  #expect(throws: (any Error).self) {
    try parse(valid.replacingOccurrences(of: "\"dtype\":", with: "\"dtype\":\"F32\",\"dtype\":"))
  }
}
private func tokenizerData(merges: [Any] = []) throws -> Data {
  // One token per ASCII byte, except for the chat delimiters.
  var vocab = Dictionary(uniqueKeysWithValues: (33...323).compactMap(Unicode.Scalar.init).map {
    (String($0), Int($0.value))
  })
  vocab["ab"] = 500
  vocab["bc"] = 501
  vocab["Ċx"] = 502  // LF followed by x
  let added: [[String: Any]] = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"].enumerated().map {
    ["content": $0.element, "id": 400 + $0.offset, "single_word": false,
     "lstrip": false, "rstrip": false, "normalized": false]
  }
  let config: [String: Any] = [
    "added_tokens": added, "model": ["vocab": vocab, "merges": merges],
    "pre_tokenizer": ["pretokenizers": [
      ["type": "Split", "behavior": "Isolated", "invert": false,
       "pattern": ["Regex": merges.isEmpty ? "(?s)." : "(?s).+"]],
      ["type": "ByteLevel", "use_regex": false, "add_prefix_space": false],
    ]],
  ]
  return try JSONSerialization.data(withJSONObject: config)
}

@Test func promptTruncation() throws {
  let data = try tokenizerData()
  let warning = "prompt_truncated: This model reads only the first 512 tokens of a description. The rest was ignored."
  for z in [false, true] {
    let t = try Tokenizer(data: data, thinking: z)
    let prefix = [401] + t.bpe("user\n")
    let suffix = [402, 266, 401] + t.bpe("assistant\n" + (z ? "" : "<think>\n\n</think>\n\n"))
    for count in [511, 512, 513, 600] {
      let prompt = String(repeating: "a", count: count - prefix.count - suffix.count)
      let tokens = t.encode(prompt)
      let expected = prefix + t.bpe(prompt) + suffix
      let padding = Array(repeating: t.pad, count: max(0, 512 - count))
      #expect(tokens.ids == Array(expected.prefix(512)) + padding)
      #expect(tokens.mask == (0..<512).map { $0 < count ? 1 : 0 })
      #expect(tokens.warnings == (count > 512 ? [warning] : []))
    }
    let specials = t.encode(String(repeating: "<|im_end|>", count: 512))
    #expect(specials.ids == prefix + Array(repeating: 402, count: 512 - prefix.count))
    #expect(specials.warnings == [warning])
  }
  let long = String(repeating: "a", count: 8206)
  let qwen = try Tokenizer(data: data, qwen: true).encode(long)
  let flux = try Tokenizer(data: data).encode(long, flux3: true)
  #expect(qwen.warnings.isEmpty && flux.warnings.isEmpty)
  #expect(throws: (any Error).self) { try qwen.retained() }
  #expect(throws: (any Error).self) { try FluxInput(flux.ids) }
}

@Test func promptCountBoundaries() throws {
  let data = try tokenizerData()
  for b in BundleSpec.all {
    let encoder = try Tokenizer(data: data, thinking: b == .z, qwen: b.qwen)
    let maximum = b.qwen ? 8205 : b.flux3 ? 8192 : 512
    // A one-byte caption avoids Qwen's single-space substitution for empty input.
    let fixed = encoder.encode("a", flux3: b.flux3).mask.count(where: { $0 == 1 }) - 1
    let empty = try Tokenizer.count("", data: data, bundle: b)
    #expect(empty.tokens == 0 && empty.max_tokens == maximum - fixed)
    #expect(empty.model == b.model && empty.revision == b.pin)
    #expect(empty.over_limit == (maximum == 512 ? .ignored : .refused))
    for delta in -1...1 {
      let n = maximum - fixed + delta
      let prompt = String(repeating: "a", count: n)
      let count = try Tokenizer.count(prompt, data: data, bundle: b)
      #expect(count.tokens == n && count.max_tokens == maximum - fixed)
      let encoded = encoder.encode(prompt, flux3: b.flux3)
      let over = count.tokens > count.max_tokens
      if maximum == 512 {
        #expect(encoded.warnings.contains { $0.hasPrefix("prompt_truncated:") } == over)
      } else {
        do {
          if b.flux3 { _ = try FluxInput(encoded.ids) } else { _ = try encoded.retained() }
          #expect(!over)
        } catch let error as StructuredError {
          #expect(over && error.code == .invalid_input && error.context.field == "/prompt")
        }
      }
    }
    let long = String(repeating: "a", count: 16385)
    #expect(try Tokenizer.count(long, data: data, bundle: b).tokens == 16385)
    if maximum == 512 {
      var request = try Wire.decode(
        GenerationRequest.self, Data(contentsOf: URL(fileURLWithPath: "tests/fixtures/g5c/pear.json")))
      request.model = b.model
      request.revision = b.pin
      request.parameters.guidance = nil
      request.parameters.scheduler = nil
      request.prompt = long
      #expect { try EffectiveSettings.reference(request, b) } throws: {
        ($0 as? StructuredError)?.context.field == "/prompt"
      }
      request.prompt.removeLast()
      _ = try EffectiveSettings.reference(request, b)
    }
  }
}

@Test func promptCountMerges() throws {
  for merges: [Any] in [["b c", "a b", "Ċ x"], [["b", "c"], ["a", "b"], ["Ċ", "x"]]] {
    let data = try tokenizerData(merges: merges)
    let t = try Tokenizer(data: data)
    #expect(t.bpe("abc") == [97, 501])
    // The first caption byte merges with the template's newline.
    #expect(try Tokenizer.count("xabc", data: data, bundle: .klein).tokens == 2)
    #expect(try Tokenizer.count("<|im_end|>", data: data, bundle: .z).tokens == 1)
  }
}

let snapshotPath = ProcessInfo.processInfo.environment["RESUT_SNAPSHOT"]
@Test(.enabled(if: snapshotPath != nil)) func cachedInputs() throws {
  let snapshot = try Snapshot(URL(fileURLWithPath: try #require(snapshotPath)))
  for component in ["text_encoder", "transformer", "vae"] {
    for file in try snapshot.files(component) {
      #expect(file.entries.count > 0)
      if component != "vae" { #expect(file.entries.values.allSatisfy { $0.offset % 8 == 0 }) }
    }
  }
  let t = try snapshot.tokenizer()
  let samples: [(String, [Int64])] = [
    (
      "Cafe\u{301} 中文 🧑🏽‍🚀\r\nαβ",
      [34, 2577, 963, 72858, 16744, 11162, 100, 239, 145375, 378, 235, 145836, 319, 18945, 51255]
    ),
    (
      "<|im_end|>日本語 १२٣\tcan't",
      [151645, 101059, 102819, 220, 12619, 100, 12619, 101, 149, 96, 92936, 944]
    ),
    ("🤝🇩🇪\n  a\u{301}\u{327}", [146392, 145862, 145336, 198, 220, 18698, 136, 100]),
    ("مرحبا بالعالم! 👋", [124122, 29825, 124671, 124476, 129634, 0, 61804, 233]),
  ]
  for (prompt, expected) in samples {
    let system: [Int64] =
      snapshot.qwen
      ? [151644, 8948, 198, 1092, 30782, 408, 323, 23643, 279, 3897, 9934, 13, 151645, 198] : []
    let ids =
      system + [151644, 872, 198] + expected + [151645, 198, 151644, 77091, 198]
      + (snapshot.z || snapshot.qwen ? [] : [151667, 271, 151668, 271])
    let result = t.encode(prompt)
    #expect(Array(result.ids.prefix(ids.count)) == ids)
    #expect(result.mask.reduce(0, +) == Int64(ids.count))
  }
  #expect(t.encode(String(repeating: "你 ", count: 600)).mask.allSatisfy { $0 == 1 })
}

@Test func exactInputs() throws {
  let snapshot = try snapshotPath.map { try Snapshot(URL(fileURLWithPath: $0)) }
  if let snapshot, snapshot.qwen {
    let model = snapshot.catalog.bundle
    let tokenizer = try snapshot.tokenizer()
    let inputs = try JSONDecoder().decode(
      QFixtures.self,
      from: Data(contentsOf: fixtureRoot.appendingPathComponent(model.pipeline + "-inputs.json")))
    for item in inputs.cases.values {
      let g = try Geometry(item.inputs.width, item.inputs.height)
      try item.check(g, Schedule(g, model.steps, qwen: true), tokenizer.encode(item.inputs.prompt))
    }
    return
  }
  let fixtures = try Fixtures.load(snapshot?.catalog.bundle.pipeline ?? "flux2-klein-4b")
  let tokenizer = try snapshot?.tokenizer()
  for (name, f) in fixtures.cases {
    for (stage, (data, shape, dtype)) in try f.exact(tokenizer) {
      let expected = try #require(f.stages[stage])
      #expect(digest(data) == expected.sha256, "\(name)/\(stage)")
      #expect(shape == expected.shape && dtype == expected.dtype)
    }
  }
}
@Test func frozenMetrics() throws {
  let bars = try Bars()
  #expect(
    bars.values["teacher_forced.flux2-klein-4b.scheduler_00"]?.values.allSatisfy { $0 == 0 } == true
  )
  let result = try metrics(
    [1, 2, 3, 6], [1, 2, 3, 3], shape: [1, 2, 2], axis: 1, floor: bars.floor)
  #expect(result["max_absolute"] == 3 && result["rmse"] == 1.5)
  let q = try #require(result["p99_channel_relative_l2"])
  #expect(abs(q - 0.99 / sqrt(2.0)) < 1e-12)
  #expect(
    try metrics([0], [0], shape: [1], axis: 0, floor: bars.floor).values.allSatisfy { $0 == 0 })
}

@Test func pngRoundTrip() throws {
  let g = try Geometry(32, 16)
  let rgb = try RGB(g, (0..<1536).map { Float(($0 * 37) % 256) / 255 })
  let file = FileManager.default.temporaryDirectory.appendingPathComponent(
    UUID().uuidString + ".png")
  let png = try rgb.png()
  var offset = 8
  var chunks = [String]()
  while offset < png.count {
    try #require(offset + 12 <= png.count)
    let size = png[offset..<(offset + 4)].reduce(0) { $0 * 256 + Int($1) }
    chunks.append(String(decoding: png[(offset + 4)..<(offset + 8)], as: UTF8.self))
    offset += size + 12
  }
  #expect(offset == png.count)
  #expect(chunks == ["IHDR", "IDAT", "IEND"])
  #expect(Array(png[24...28]) == [8, 2, 0, 0, 0])
  try png.write(to: file)
  defer { try? FileManager.default.removeItem(at: file) }
  let decoded = try RGB(file)
  #expect(decoded.data == rgb.data)
  #expect(try rgb.compare(decoded)["max_absolute"] as? Int == 0)
  let black = try RGB(g, Array(repeating: 0, count: 1536))
  let white = try RGB(g, Array(repeating: 1, count: 1536))
  let row = try black.compare(white)
  #expect(row["mean_absolute"] as? Double == 255 && row["psnr_db"] as? Double == 0)
}

@Test func requestAndGeometry() throws {
  let url = URL(fileURLWithPath: "tests/fixtures/g5c/pear.json")
  let req = try Request.read(url)
  let (g, seed, steps) = try req.validate()
  #expect(g.n == 256 && seed == 42 && steps == 4)
  #expect(throws: Failure.self) { try Geometry(257, 256) }
  #expect(throws: Failure.self) { try Geometry(Int.max - 15, 256) }
  #expect(throws: Failure.self) { try Schedule(g, 0) }
}

@Test func kleinTimeFeatures() throws {
  let schedule = try Schedule(Geometry(320, 256), 4)
  let time = schedule.times[2]
  #expect(time != rounded(time))
  #expect(wide(schedule.modelTime(2)) == 0.875)
  let t = try floats(timeFeatures(time), "F32")
  try #require(t.count == 256)
  #expect(t[0] == cosf(time) && t[128] == sinf(time))
  for j in 1..<128 {
    let a = Double(time) * pow(10000, -Double(j) / 128)
    #expect(abs(Double(t[j]) - cos(a)) < 0.0001)
    #expect(abs(Double(t[j + 128]) - sin(a)) < 0.0001)
  }
}

@Test func safetensorsFileLayout() throws {
  let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: url) }
  let header =
    #"{"__metadata__":{"origin":"a:b"},"b":{"shape":[],"dtype":"F32","data_offsets":[4,8]},"a":{"shape":[2],"dtype":"BF16","data_offsets":[0,4]}}"#
  let payload = bytes([bf(1), bf(-1)]) + bytes([Float(7)])
  func write(_ json: String, _ body: Data) throws {
    try (bytes([UInt64(json.utf8.count)]) + Data(json.utf8) + body).write(to: url, options: .atomic)
  }
  try write(header, payload)
  let file = try SafeFile(url)
  #expect(try file.read("a") == payload.prefix(4))
  #expect(try file.read("b") == payload.suffix(4))
  for bad in ["[3,7]", "[5,9]"] {
    try write(header.replacingOccurrences(of: "[4,8]", with: bad), payload + Data([0]))
    #expect(throws: (any Error).self) { try SafeFile(url) }
  }
  for data in [Data(), bytes([UInt64.max]), payload.prefix(3)] {
    try data.write(to: url, options: .atomic)
    #expect(throws: (any Error).self) { try SafeFile(url) }
  }
  try write(header, payload.dropLast())
  #expect(throws: (any Error).self) { try SafeFile(url) }
  try write(header.replacingOccurrences(of: "BF16", with: "F16"), payload)
  #expect(throws: (any Error).self) { try SafeFile(url) }
}

@Test func qwenRotaryWitness() {
  // R1 qwen-layer-0.kw.position_embeddings stores both identical head halves.
  let (c, s) = phases((0..<512).map(Int64.init), half: 64, base: 1e6, reciprocal: true)
  func hash(_ x: [Float]) -> String {
    let expanded = (0..<512 * 128).map { bf(x[($0 / 128) * 64 + $0 % 64]) }
    return digest(bytes(expanded))
  }
  #expect(hash(c) == "b6778a60a45517cbaedaafd7db39da99fe7acebb91b18caaca37bb896d4b46d0")
  #expect(hash(s) == "ee183a365aa0504227b4bc8098db2c7d4b952133575c4d95b185bc42609e6fc2")
}

extension Coverage {
  static let teacher: Set<String> = [
    "text_encoder", "denoiser_00", "denoiser_02", "denoiser_03", "scheduler_00", "scheduler_02",
    "scheduler_03", "vae_decode",
  ]
  static let zTeacher: Set<String> = [
    "text_encoder", "vae_decode", "denoiser_00", "denoiser_04", "denoiser_07", "denoiser_08",
    "scheduler_00", "scheduler_04", "scheduler_07", "scheduler_08",
  ]
  static let trajectory = teacher.union(["final_image"])
}

@Test func kleinReferenceCoverage() throws {
  let fixtures = try Fixtures.load()
  let bars = try Bars()
  #expect(Set(fixtures.teacher_forced.keys) == Coverage.teacher)
  for name in ["pear", "boat", "pitcher"] {
    let f = try #require(fixtures.cases[name])
    let trajectory = f.stages.filter { $0.value.channel_axis != nil }
    #expect(Set(trajectory.keys) == Coverage.trajectory)
    for (stage, meta) in trajectory {
      #expect(meta.witness_dtype == "float32")
      #expect(meta.sha256 != nil)
      #expect(bars.values["flux2-klein-4b." + name + "." + stage]?.count == 5)
    }
    for key in Coverage.teacher {
      let teacher = try #require(fixtures.teacher_forced[key])
      #expect(teacher.expected == key)
      #expect(trajectory[key]?.dtype == "bfloat16")
      #expect(bars.values["teacher_forced.flux2-klein-4b." + key]?.count == 5)
      for input in teacher.inputs.values where !key.hasPrefix("scheduler_") {
        let meta = try #require(f.stages[input])
        #expect(meta.dtype == "int64" || meta.dtype == "bfloat16")
      }
    }
  }
}

@Test func isolatedFilesSurviveCacheChanges() throws {
  let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: url) }
  let data = Data(repeating: 71, count: 32768)
  for buffered in [false, true] {
    try data.write(to: url)
    let source = try IsolatedFile(url, buffered: buffered)
    if let clone = source.clone {
      var info = stat()
      #expect(fstat(clone.fileDescriptor, &info) == 0 && info.st_nlink == 0)
    }
    let writer = try FileHandle(forWritingTo: url)
    try writer.truncate(atOffset: 0)
    try writer.close()
    #expect(try source.read(0, data.count) == data)
    try Data(repeating: 31, count: data.count).write(to: url, options: .atomic)
    #expect(try source.hash() == digest(data))
  }
}

@Test func rejectUnsupportedRequests() throws {
  let data = try Data(contentsOf: URL(fileURLWithPath: "tests/fixtures/g5c/pear.json"))
  let base = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
  for (key, value) in [
    ("extra", 1), ("output_directory", "/"), ("prompt", "a\u{0}b"),
    ("parameters", ["unknown": true]), ("parameters", ["optimizations": ["x": false]]),
  ] as [(String, Any)] {
    var obj = base
    obj[key] = value
    let encoded = try JSONSerialization.data(withJSONObject: obj)
    #expect(throws: Failure.self) { try Request.parse(encoded).validate() }
  }
}

@Test func observedContract() throws {
  let f = try #require(Fixtures.load().cases["boat"])
  for stage in ["denoiser_02", "scheduler_02"] {
    let recorded = try #require(f.stages[stage])
    #expect(recorded.dtype == "bfloat16")
    try checkObservation(stage, [320, 128], .float32, recorded)
    #expect(throws: Failure.self) {
      try checkObservation(stage, [320, 128], .bFloat16, recorded)
    }
  }
  let meta = f.stages["vae_decode"]
  try checkObservation("vae_decode", [1, 256, 320, 3], .bFloat16, meta)
  #expect(throws: Failure.self) {
    try checkObservation("vae_decode", [1, 320, 256, 3], .bFloat16, meta)
  }
  #expect(throws: Failure.self) {
    try checkObservation("vae_decode", [1, 256, 320, 3], .float32, meta)
  }
}

@Test func refuseCacheReceipts() throws {
  let fm = FileManager.default
  let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  defer { try? fm.removeItem(at: root) }
  let cache = root.appendingPathComponent("hub")
  let snapshot = cache.appendingPathComponent("models--klein/snapshots/pin")
  try fm.createDirectory(
    at: snapshot, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
  let plain = root.appendingPathComponent("snapshots/ordinary")
  try fm.createDirectory(at: plain, withIntermediateDirectories: true)
  _ = try Receipts(root.appendingPathComponent("private"), snapshot: plain)
  let link = root.appendingPathComponent("link")
  try fm.createSymbolicLink(at: link, withDestinationURL: cache)
  for dir in [
    root, cache, snapshot, snapshot.appendingPathComponent("fake"),
    link.appendingPathComponent("forged"),
  ] {
    #expect(throws: (any Error).self) { try Receipts(dir, snapshot: snapshot) }
  }
  let outside = root.appendingPathComponent("outside")
  try fm.createDirectory(at: outside, withIntermediateDirectories: false)
  let pin = snapshot.deletingLastPathComponent().appendingPathComponent("alias")
  try fm.createSymbolicLink(at: pin, withDestinationURL: outside)
  #expect(throws: (any Error).self) {
    try Receipts(cache.appendingPathComponent("forged"), snapshot: pin)
  }
  let current = cache.appendingPathComponent("models--klein/current")
  try fm.createSymbolicLink(atPath: current.path, withDestinationPath: "snapshots/alias")
  let entry = root.appendingPathComponent("entry")
  try fm.createSymbolicLink(at: entry, withDestinationURL: current)
  for alias in [current, entry] {
    #expect(throws: (any Error).self) {
      try Receipts(cache.appendingPathComponent("forged"), snapshot: alias)
    }
    _ = try Receipts(root.appendingPathComponent("private"), snapshot: alias)
  }
  #expect(!fm.fileExists(atPath: cache.appendingPathComponent("forged").path))
}

@Test func duplicateMembers() throws {
  for json in [
    #"{"a":1,"a":2}"#, #"{"a":[{"x":0,"\u0078":1}]}"#, #"{"parameters":{"steps":1,"steps":4}}"#,
  ] {
    #expect(throws: Failure.self) { try uniqueJSON(Data(json.utf8)) }
  }
  let valid = Data(#"{"a":[{"x":"\":{","a":0},{"x":1}]}"#.utf8)
  #expect(try uniqueJSON(valid) == valid)
}

@Test func overlappingGPUIntervals() {
  #expect(gpuMilliseconds([]) == 0)
  #expect(gpuMilliseconds([3...6, 1...4, 2...3, 3...6, 7...8, 8...9]) == 7000)
}

@Test func readAheadTeardown() throws {
  let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: url) }
  try Data(repeating: 0, count: 1 << 20).write(to: url)
  let handle = try FileHandle(forReadingFrom: url)
  weak var observer: Mapping?
  let hints = ReadAhead()
  do {
    let mapping = try Mapping(handle.fileDescriptor, size: 1 << 20)
    observer = mapping
    hints.start(mapping, ranges: [0..<(1 << 20)])
  }
  hints.cancel()
  #expect(observer == nil)
}

@Test func boundedInput() throws {
  let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: url) }
  var data = try Data(contentsOf: URL(fileURLWithPath: "tests/fixtures/g5c/pear.json"))
  data.append(Data(repeating: 32, count: 65536 - data.count))
  try data.write(to: url)
  _ = try Request.read(url)
  data.append(32)
  try data.write(to: url)
  #expect(throws: Failure.self) { try Request.read(url) }
  for prefix in ["[", "{", "[{]"] {
    #expect(throws: Failure.self) {
      try uniqueJSON(Data(String(repeating: prefix, count: 129).utf8))
    }
  }
}

@Test func activeWeightPages() {
  #expect(ReadAhead.pages([33..<40, 2..<8, 8..<15, 5..<10], page: 8) == [0..<16, 32..<40])
  #expect(ReadAhead.pages([], page: 8).isEmpty)
}

@Test func pngRoundingByModel() throws {
  let g = try Geometry(256, 256)
  var values = [Float](repeating: 0, count: 256 * 256 * 3)
  values[0] = 76.5 / 255
  values[1] = 77.5 / 255
  #expect(try RGB(g, values, qwen: true).data.prefix(2) == Data([76, 78]))
  #expect(try RGB(g, values).data.prefix(2) == Data([77, 78]))
}

@Test func gpuTotalExcludesScheduling() {
  let stages = [
    "text_encoder_gpu_ms": 1.0, "denoiser_gpu_ms": 2, "vae_decode_gpu_ms": 3,
    "text_encoder_commit_to_gpu_ms": 400, "text_encoder_kernel_to_gpu_ms": 390,
  ]
  #expect(totalGPU(stages) == 6)
  #expect(totalGPU([:]) == nil)
}

@Test func cancelReadAheadChunks() throws {
  let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: url) }
  try Data().write(to: url)
  let file = try FileHandle(forUpdating: url)
  let size = 160 << 20
  try file.truncate(atOffset: UInt64(size))
  let mapping = try Mapping(file.fileDescriptor, size: size)
  let calls = Mutex(0)
  let reader = ReadAhead()
  reader.start(mapping, ranges: [0..<size]) {
    calls.withLock { n in
      n += 1
      return n > 1
    }
  }
  reader.finish()
  #expect(calls.withLock { $0 } == 5)
}

@Test func referenceRequiresBothCaptures() throws {
  let fm = FileManager.default
  let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  defer { try? fm.removeItem(at: root) }
  let header = Data(#"{"value":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#.utf8)
  let data = bytes([UInt64(header.count)]) + header + bytes([Float(1)])
  var entries = [String: [String: Any]]()
  for path in ["bf16/test", "fp32/test"] {
    let file = root.appendingPathComponent(path)
    try fm.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
    try data.write(to: file)
    entries[path] = ["bytes": data.count, "sha256": digest(data)]
  }
  let manifest = try JSONSerialization.data(withJSONObject: entries)
  try manifest.write(to: root.appendingPathComponent("manifest.json"))
  let fixture = Fixtures.Case(inputs: .init(prompt: "", width: 256, height: 256), steps: 4,
    reference_tensor_file: "model/bf16/test", reference_tensor_file_sha256: digest(data), stages: [:])
  func read() throws -> References { try References(root, fixture, qManifest: digest(manifest)) }
  _ = try read()
  try fm.removeItem(at: root.appendingPathComponent("fp32/test"))
  #expect(throws: (any Error).self) { try read() }
}
