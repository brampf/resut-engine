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
  func klein(seed: UInt64, count: Int) -> Data {
    bytes(words(seed: seed, count: count).map(normal))
  }
  func zImage(seed: UInt64, count: Int) -> Data {
    bytes(words(seed: seed, count: count).map(normal32))
  }
  private func words(seed: UInt64, count: Int) -> [UInt32] {
    let generator = Threefry(UInt32(seed >> 32), UInt32(truncatingIfNeeded: seed))
    var data = Array(repeating: UInt32(0), count: count)
    for i in 0..<count / 2 {
      let (x, y) = generator.block(UInt32(i), UInt32(i + count / 2))
      data[i] = x
      data[i + count / 2] = y
    }
    return data
  }
}

struct Threefry {
  private let keys: [UInt32]
  private let rot = [13, 15, 26, 6, 17, 29, 16, 24]

  init(_ hi: UInt32, _ lo: UInt32) {
    keys = [hi, lo, hi ^ lo ^ 0x1bd1_1bda]
  }

  func block(_ a: UInt32, _ b: UInt32) -> (UInt32, UInt32) {
    var x = a &+ keys[0]
    var y = b &+ keys[1]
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
    return (x, y)
  }
}

// Juffa two-range inverse-erf approximation, evaluated with fused Horner steps.
// The uniform lattice is the same as the BF16 path. Z-Image keeps FP32 samples.
func normal32(_ word: UInt32) -> Float {
  let x = min(Float(word) * 0x1p-32, Float(1).nextDown) * 2 - Float(1).nextDown
  let t = logf(Float(1).addingProduct(-x, x))
  let p: [Float]
  if t < -6.125 {
    p = [
      3.03697567e-10, 2.93243101e-8, 1.22150334e-6, 2.84108955e-5, 3.93552968e-4, 3.02698812e-3,
      4.83185798e-3, -2.64646143e-1, 8.40016484e-1,
    ]
  } else {
    p = [
      5.43877832e-9, 1.43286059e-7, 1.22775396e-6, 1.12962631e-7, -5.61531961e-5, -1.47697705e-4,
      2.31468678e-3, 1.15392581e-2, -2.32015476e-1, 8.86226892e-1,
    ]
  }
  return (p.reduce(Float(0)) { $1.addingProduct($0, t) } * x) * sqrtf(2)
}
