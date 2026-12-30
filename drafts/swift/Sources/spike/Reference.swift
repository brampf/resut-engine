import Accelerate
import Foundation

struct Failure: Error, CustomStringConvertible {
  let description: String
  init(_ message: String) { description = message }
}

struct Shape {
  let kind: String
  let m, n, k, heads, group: Int
  var attention: Bool { heads > 1 }
  var conv: Bool { kind == "conv" }
  var output: [Int] { attention ? [1, heads, m, k] : conv ? [1, m, m, k] : [m, n] }
  var inputs: [[Int]] {
    if attention {
      let kv = [1, heads / group, m, k]
      return [output, kv, kv]
    }
    return conv ? [output, [3, 3, k, k]] : [[m, k], [n, k]]
  }
  init(_ kind: String, _ size: Int, small: Bool = false) throws {
    self.kind = kind
    m = small ? (kind == "conv" ? 9 : 67) : size
    heads = kind == "text" ? (small ? 8 : 32) : kind == "attention" ? (small ? 2 : 24) : 1
    group = kind == "text" ? 4 : 1
    switch kind {
    case "up", "down":
      k = small ? 96 : kind == "up" ? 3072 : 12288
      n = small ? 80 : kind == "up" ? 27648 : 3072
    case "attention", "text":
      k = 128
      n = m
    case "conv":
      k = small ? 32 : size == 128 ? 512 : 128
      n = k
    default: throw Failure("expected up, down, attention, text or conv")
    }
    guard
      small || (conv ? [128, 1024] : kind == "text" ? [512] : [1536, 4608, 14912]).contains(size)
    else { throw Failure("unsupported size") }
  }
}

func sample(_ i: Int, _ seed: Int) -> Float {
  var x = UInt32(truncatingIfNeeded: i + seed * 1_000_000_007)
  x = (x ^ (x >> 16)) &* 0x7feb_352d
  x = (x ^ (x >> 15)) &* 0x846c_a68b
  return Float(Int(x >> 24) - 128) / 256
}
func wide(_ bits: UInt16) -> Float { Float(bitPattern: UInt32(bits) << 16) }

// Gather just one output's operands. The reference never invokes a GPU operation.
func reference(_ s: Shape, _ index: Int, _ read: (Int, Int) -> Float) -> Float {
  var a = [Float]()
  var b = [Float]()
  let c = index % s.k
  if s.attention {
    let row = index / s.k
    let head = row / s.m / s.group
    let q = (0..<s.k).map { read(0, row * s.k + $0) }
    var key = q
    for j in 0..<(s.group == 1 ? s.m : row % s.m + 1) {
      let start = (head * s.m + j) * s.k
      for i in key.indices { key[i] = read(1, start + i) }
      a.append(vDSP.dot(q, key) / sqrt(Float(s.k)))
      b.append(read(2, start + c))
    }
    let high = a.max()!
    for i in a.indices { a[i] = exp(a[i] - high) }
    return vDSP.dot(a, b) / vDSP.sum(a)
  }
  if s.conv {
    let pixel = index / s.k
    for tap in 0..<9 {
      let y = pixel / s.m + tap / 3 - 1
      let x = pixel % s.m + tap % 3 - 1
      if !(0..<s.m).contains(x) || !(0..<s.m).contains(y) { continue }
      for i in 0..<s.k {
        a.append(read(0, (y * s.m + x) * s.k + i))
        b.append(read(1, (tap * s.k + i) * s.k + c))
      }
    }
  } else {
    for i in 0..<s.k {
      a.append(read(0, index / s.n * s.k + i))
      b.append(read(1, index % s.n * s.k + i))
    }
  }
  return vDSP.dot(a, b)
}

func median(_ x: [Double]) -> Double {
  let sorted = x.sorted()
  return (sorted[(x.count - 1) / 2] + sorted[x.count / 2]) / 2
}
