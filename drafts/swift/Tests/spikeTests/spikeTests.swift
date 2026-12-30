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
