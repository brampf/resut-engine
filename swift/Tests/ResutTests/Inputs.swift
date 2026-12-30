import Foundation
import ResutMetal
import Testing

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
    #expect(digest(bytes(noise.samples(seed: seed, count: count))) == hash)
  }
}
@Test func bounds() throws {
  let valid = #"{"x":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}"#
  func parse(_ s: String) throws -> [String: Entry] {
    try SafeFile.parse(
      Data(s.utf8), size: s.utf8.count + 12, expected: ["x": Spec(dtype: "BF16", shape: [2])])
  }
  #expect(try parse(valid)["x"]?.length == 4)
  for bad in ["[true]", "[-2]", "[2.0]", "[9223372036854775807]", "[1,2]"] {
    #expect(throws: Failure.self) { try parse(valid.replacingOccurrences(of: "[2]", with: bad)) }
  }
  for bad in ["[1,5]", "[4,0]", "[0,3]", "[0,4,0]"] {
    #expect(throws: Failure.self) { try parse(valid.replacingOccurrences(of: "[0,4]", with: bad)) }
  }
  #expect(throws: Failure.self) {
    try parse(valid.replacingOccurrences(of: "\"dtype\":", with: "\"dtype\":\"F32\",\"dtype\":"))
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
    let ids =
      [151644, 872, 198] + expected + [151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271]
    let result = t.encode(prompt)
    #expect(Array(result.ids.prefix(ids.count)) == ids)
    #expect(result.mask.reduce(0, +) == Int64(ids.count))
  }
  #expect(t.encode(String(repeating: "你 ", count: 600)).mask.allSatisfy { $0 == 1 })
}

@Test func exactInputs() throws {
  let fixtures = try Fixtures.load()
  let tokenizer = try snapshotPath.map {
    try Snapshot(URL(fileURLWithPath: $0)).tokenizer()
  }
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
  try rgb.png().write(to: file)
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
  // 0.12353515625 is exactly BF16. Its scaled time rounds to 123.5.
  let t = try floats(timeFeatures(bf(0.12353515625)), "BF16")
  for (j, divisor) in [1.0, 10, 100, 1000].enumerated() {
    let a = 123.5 / divisor
    #expect(t[j * 32] == rounded(Float(cos(a))))
    #expect(t[128 + j * 32] == rounded(Float(sin(a))))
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
    #expect(throws: Failure.self) { try SafeFile(url) }
  }
  for data in [Data(), bytes([UInt64.max]), payload.prefix(3)] {
    try data.write(to: url, options: .atomic)
    #expect(throws: Failure.self) { try SafeFile(url) }
  }
  try write(header, payload.dropLast())
  #expect(throws: Failure.self) { try SafeFile(url) }
  try write(header.replacingOccurrences(of: "BF16", with: "F16"), payload)
  #expect(throws: Failure.self) { try SafeFile(url) }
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

@Test func receiptIdentity() throws {
  let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  let cache = dir.appendingPathComponent("cache")
  try FileManager.default.createDirectory(at: cache, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: dir) }
  let privateDir = dir.appendingPathComponent("private")
  let receipts = try Receipts(privateDir, snapshot: cache)
  let url = cache.appendingPathComponent("source")
  let data = Data("model".utf8)
  let pin = Asset(path: "source", bytes: data.count, sha256: digest(data))
  try data.write(to: url)
  #expect(try !receipts.authenticate(IsolatedFile(url), pin))
  #expect(
    try Receipts(privateDir, snapshot: cache).authenticate(IsolatedFile(url), pin)
      == IsolatedFile(url).canReuse)
  let fallback = try IsolatedFile(url, buffered: true)
  #expect(try !receipts.authenticate(fallback, pin))
  try Data("other".utf8).write(to: url)
  // Simulate an unchanged identity by planting the exact matching record.
  let changed = try IsolatedFile(url, buffered: true)
  let marker = privateDir.appendingPathComponent("klein-" + pin.sha256 + ".receipt")
  try Data(("v1 " + pin.sha256 + " " + changed.identity).utf8).write(to: marker)
  #expect(throws: Failure.self) { try receipts.authenticate(changed, pin) }
  try Data("third".utf8).write(to: url)
  #expect(throws: Failure.self) { try receipts.authenticate(IsolatedFile(url), pin) }
  try Data("wrong".utf8).write(to: url, options: .atomic)
  #expect(throws: Failure.self) { try receipts.authenticate(IsolatedFile(url), pin) }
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
    #expect(throws: Failure.self) { try Receipts(dir, snapshot: snapshot) }
  }
  let outside = root.appendingPathComponent("outside")
  try fm.createDirectory(at: outside, withIntermediateDirectories: false)
  let pin = snapshot.deletingLastPathComponent().appendingPathComponent("alias")
  try fm.createSymbolicLink(at: pin, withDestinationURL: outside)
  #expect(throws: Failure.self) {
    try Receipts(cache.appendingPathComponent("forged"), snapshot: pin)
  }
  let current = cache.appendingPathComponent("models--klein/current")
  try fm.createSymbolicLink(atPath: current.path, withDestinationPath: "snapshots/alias")
  let entry = root.appendingPathComponent("entry")
  try fm.createSymbolicLink(at: entry, withDestinationURL: current)
  for alias in [current, entry] {
    #expect(throws: Failure.self) {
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
