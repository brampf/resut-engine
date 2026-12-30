import Foundation
import ResutMetal

// Threefry2x32-20 (Salmon et al., Parallel Random Numbers: As Easy as 1, 2, 3).
// The service consumes the two counter lanes as contiguous half-vectors.
struct Noise {
  private let cuts: [UInt32], values: [UInt16]
  init() throws {
    guard let url = Bundle.module.url(forResource: "Normal", withExtension: "bin") else {
      throw Failure("missing normal quantiles")
    }
    let data = try Data(contentsOf: url)
    guard digest(data) == "5b6ae64c5db8e6be0ae8e3722cd529a35237793b879fbd2d5bd8e30441e12372" else {
      throw Failure("invalid normal quantiles")
    }
    var edges: [UInt32] = [0]
    var levels: [UInt16] = [0]
    try data.withUnsafeBytes { raw in
      for i in stride(from: 0, to: data.count, by: 6) {
        let edge = raw.loadUnaligned(fromByteOffset: i, as: UInt32.self)
        guard edge > (edges.last ?? 0) else { throw Failure("unordered normal quantiles") }
        edges.append(edge)
        levels.append(raw.loadUnaligned(fromByteOffset: i + 4, as: UInt16.self))
      }
    }
    cuts = edges
    values = levels
  }
  // BF16(sqrt(2) * erfinv(x)). The rounded uniform argument lies on the
  // 2^-24 lattice. Store only transitions measured through the CPU black box.
  func normal(_ word: UInt32) -> UInt16 {
    let x = min(Float(word) * 0x1p-32, Float(1).nextDown) * 2 - Float(1).nextDown
    let index = UInt32(abs(x) * 0x1p24)
    var l = 0
    var r = cuts.count
    while l + 1 < r {
      let mid = (l + r) / 2
      if cuts[mid] <= index { l = mid } else { r = mid }
    }
    return values[l] | (x < 0 ? 0x8000 : 0)
  }
  func samples(seed: UInt64, count: Int) -> [UInt16] {
    let hi = UInt32(seed >> 32)
    let lo = UInt32(truncatingIfNeeded: seed)
    let keys = [hi, lo, hi ^ lo ^ 0x1bd1_1bda]
    let rot = [13, 15, 26, 6, 17, 29, 16, 24]
    var data = Array(repeating: UInt16(0), count: count)
    for i in 0..<count / 2 {
      var x = UInt32(i) &+ hi
      var y = UInt32(i + count / 2) &+ lo
      for round in 0..<20 {
        let r = rot[round % 8]
        x &+= y
        y = ((y << r) | (y >> (32 - r))) ^ x
        if round % 4 == 3 {
          let s = round / 4 + 1
          x &+= keys[s % 3]
          y &+= keys[(s + 1) % 3] &+ UInt32(s)
        }
      }
      data[i] = normal(x)
      data[i + count / 2] = normal(y)
    }
    return data
  }
}
