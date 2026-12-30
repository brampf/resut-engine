import Foundation
import Testing

@testable import spike

@Test func shapes() throws {
  for n in [1536, 4608, 14912] {
    #expect(try Shape("up", n).output == [n, 27648])
    #expect(try Shape("down", n).inputs == [[n, 12288], [3072, 12288]])
    #expect(try Shape("attention", n).output == [1, 24, n, 128])
  }
  #expect(try Shape("text", 512).inputs[1] == [1, 8, 512, 128])
  #expect(try Shape("conv", 128).output == [1, 128, 128, 512])
  #expect(try Shape("conv", 1024).inputs[1] == [3, 3, 128, 128])
  #expect(throws: Failure.self) { try Shape("up", 0) }
  #expect(throws: Failure.self) { try Options(["--chunk=0"]) }
  #expect(throws: Failure.self) { try Options(["--library=x", "--sg=2"]) }
  #expect(median([9, 1, 4, 3]) == 3.5)
}

@Test func arithmetic() throws {
  for i in 0..<4096 {
    let v = sample(i, 2)
    #expect(wide(UInt16(v.bitPattern >> 16)) == v)
  }
  let up = try Shape("up", 0, small: true)
  #expect(reference(up, 81) { input, i in i == 98 ? Float(input + 2) : 0 } == 6)
  let conv = try Shape("conv", 0, small: true)
  #expect(reference(conv, 0) { _, _ in 1 } == 4 * 32)
  #expect(reference(conv, 32 * 10) { _, _ in 1 } == 9 * 32)
  let text = try Shape("text", 0, small: true)
  let values: (Int, Int) -> Float = { input, i in input == 2 ? Float(i / 128) : 0 }
  #expect(reference(text, 128 * (4 * 67 + 2), values) == 68)
  let full = try Shape("attention", 0, small: true)
  #expect(reference(full, 0, values) == 33)
}

@Test func readUnevenRanges() throws {
  let source = Data((0..<1031).map { UInt8(truncatingIfNeeded: $0) })
  let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  try source.write(to: file)
  defer { try? FileManager.default.removeItem(at: file) }
  let handle = try FileHandle(forReadingFrom: file)
  defer { try? handle.close() }
  var bytes = Data(count: source.count)
  try bytes.withUnsafeMutableBytes {
    try parallelRead(handle.fileDescriptor, $0.baseAddress!, $0.count)
  }
  #expect(bytes == source)
  #expect(throws: Failure.self) {
    try bytes.withUnsafeMutableBytes { try parallelRead(-1, $0.baseAddress!, $0.count) }
  }
}

@Test func nonuniformScoresAndLayout() throws {
  let text = try Shape("text", 0, small: true)
  // Two eligible keys with logits zero and one. Large future values must be invisible.
  let value = reference(text, 128) { input, i in
    switch input {
    case 0: return i == 128 ? sqrt(128) : 0
    case 1: return i == 128 ? 1 : 0
    default: return i == 0 ? 0 : i == 128 ? 1 : 100
    }
  }
  #expect(abs(value - 1 / (1 + exp(Float(-1)))) < 0.00001)
  let c = try Shape("conv", 0, small: true)
  // At output (0,0), only the kernel's bottom-right tap sees input (1,1).
  #expect(
    reference(c, 5) { input, i in
      input == 0 ? (i == 10 * 32 + 7 ? 2 : 0) : (i == (8 * 32 + 7) * 32 + 5 ? 3 : 0)
    } == 6)
}

@Test func selftestCollectsFailures() throws {
  var cases = [String]()
  do {
    try selftest { name, design in
      cases.append(name + "/" + design.rawValue)
      if name == "mmap" || name == "conv" || design == .online { throw Failure("failed") }
    }
    Issue.record("selftest accepted failures")
  } catch let error as Failure {
    #expect(
      error.description.split(separator: "\n").map(String.init) == [
        "mmap: failed", "conv: failed", "text/online: failed", "attention/online: failed",
      ])
  }
  #expect(cases.count == 9)
  #expect(cases.contains("text/slab") && cases.contains("attention/slab"))
}

@Test func tileStorageAndOptions() throws {
  let s = try Shape("attention", 14912)
  let opts = try Options(["--encoder=serial", "--attention=online"])
  #expect(!opts.concurrent && opts.attention == .online)
  #expect(opts.scratchBytes(s, .online) == 0)
  #expect(opts.scratchBytes(s, .slab) == 183_238_656)
  #expect(throws: Failure.self) { try Options(["--attention=other"]) }
  #expect(throws: Failure.self) { try Options(["--encoder=other"]) }
  let image = try Shape("conv", 0, small: true)
  for w in [1, 4, 8, 16] {
    for h in [1, 4, 8, 16] {
      let o = try Options(["--cw=\(w)", "--ch=\(h)"])
      let pitch = o.padded(image.m, "CW")
      let height = o.padded(image.m, "CH")
      #expect(o.scratchBytes(image, .slab) == pitch * height * 32 * 2)
      #expect((pitch - 2) % w == 0 && (height - 2) % h == 0)
      #expect(pitch >= image.m + 2 && height >= image.m + 2)
    }
  }
}

@Test func onlineRescaling() throws {
  // Independent scalar recurrence, including a new maximum after the 64-key boundary.
  for name in ["attention", "text"] {
    let shape = try Shape(name, 0, small: true)
    let read: (Int, Int) -> Float = { input, i in
      if input == 0 { return 1 }
      if input == 1 && (i / 128) % 67 == 65 { return 0.75 }
      return sample(i, input)
    }
    for row in [0, 63, 64, 65, 66] {
      let end = name == "text" ? row + 1 : shape.m
      var high = -Float.infinity
      var sum: Float = 0
      var acc: Float = 0
      for base in stride(from: 0, to: end, by: 64) {
        let scores = (base..<min(base + 64, end)).map { key in
          (0..<128).reduce(Float(0)) { $0 + read(1, key * 128 + $1) } / sqrt(Float(128))
        }
        let next = max(high, scores.max()!)
        let scale = exp(high - next)
        acc *= scale
        sum *= scale
        high = next
        for (i, score) in scores.enumerated() {
          let weight = exp(score - high)
          acc += weight * read(2, (base + i) * 128)
          sum += weight
        }
      }
      #expect(abs(acc / sum - reference(shape, row * 128, read)) < 0.00001)
    }
  }
}
