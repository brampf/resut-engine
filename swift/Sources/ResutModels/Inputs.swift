import CryptoKit
import Foundation
import ResutMetal

import struct ResutEngine.Tokenizer

func digest(_ data: Data) -> String {
  SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
}
func bytes<T>(_ a: [T]) -> Data { a.withUnsafeBytes { Data($0) } }
func bf(_ f: Float) -> UInt16 {
  let x = f.bitPattern
  return UInt16(truncatingIfNeeded: (x &+ 0x7fff &+ ((x >> 16) & 1)) >> 16)
}
func wide(_ b: UInt16) -> Float { Float(bitPattern: UInt32(b) << 16) }
func rounded(_ f: Float) -> Float { wide(bf(f)) }

struct Geometry {
  let width: Int, height: Int
  var h: Int { height / 16 }
  var w: Int { width / 16 }
  var n: Int { h * w }
  init(_ width: Int, _ height: Int) throws {
    guard width > 0, height > 0, width % 16 == 0, height % 16 == 0,
      width <= Int(Int32.max) / height, width * height <= Int(Int32.max) / 256
    else { throw Failure("invalid image dimensions") }
    self.width = width
    self.height = height
  }
  var image: [Int64] { (0..<n).flatMap { [0, Int64($0 / w), Int64($0 % w), 0] } }
  var text: [Int64] { (0..<512).flatMap { [0, 0, 0, Int64($0)] } }
}
struct Schedule {
  let sigmas: [Float], times: [Float]
  init(_ g: Geometry, _ steps: Int, z: Bool = false, qwen: Bool = false) throws {
    if qwen {
      guard steps == 8 || steps == 40 else { throw Failure("invalid Qwen steps") }
      if steps == 8 {
        sigmas = [1, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0]
      } else {
        let shift = Float(exp(0.5 + Double(g.n - 256) * 0.4 / 7936))
        let raw = (0..<40).map { i -> Float in
          let u = Float(1 - Double(i) / 40)
          return shift / (shift + (1 / u - 1))
        }
        let stretch = (1 - raw[39]) / 0.98
        sigmas = raw.map { 1 - (1 - $0) / stretch } + [0]
      }
      times = sigmas.dropLast().map { $0 * 1000 }
      return
    }
    if z {
      guard (2...50).contains(steps) else { throw Failure("invalid Z-Image schedule") }
      let values = (0..<steps).reversed().map { i -> Float in
        let s = Float(i) / Float(steps - 1)
        return 3 * s / (1 + 2 * s)
      }
      times = values.map { $0 * 1000 }
      sigmas = values + [0]
      return
    }
    guard (1...65535).contains(steps) else { throw Failure("invalid step count") }
    let n = Double(g.n)
    let a = 0.0000873809524 * n + 1.89833333
    let b = 0.00016927 * n + 0.45666666
    let shift = Float(exp(n <= 4300 ? a + (b - a) * (Double(steps) - 10) / 190 : b))
    var values = [Float]()
    for i in 0..<steps {
      let raw = 1 - Float(i) / Float(steps)
      values.append(shift / (shift + (1 / raw - 1)))
    }
    times = values.map { $0 * 1000 }
    sigmas = values + [0]
  }
  // P8 keeps the published count but skips the terminal equal-sigma interval.
  var evaluations: Int { times.count - (sigmas[times.count - 1] == sigmas[times.count] ? 1 : 0) }
  func qTime(_ i: Int) -> Float { times[i] / 1000 }
  func modelTime(_ i: Int) -> UInt16 { bf(rounded(times[i]) / 1000) }
}

struct Tokens {
  let ids: [Int64], mask: [Int64]
  var warnings: [String] = []
}
extension Tokenizer {
  func encode(_ prompt: String, flux3: Bool = false) -> Tokens {
    // Stop only after seeing a token beyond the limit. An exact fit is not truncated.
    let limit = (qwen || flux3) ? Int.max : 512
    let prompt = qwen && prompt.isEmpty ? " " : prompt
    let ids = render(prompt, flux3: flux3, limit: limit)
    if qwen || flux3 { return Tokens(ids: ids, mask: Array(repeating: 1, count: ids.count)) }
    let valid = min(ids.count, limit)
    return Tokens(
      ids: Array(ids.prefix(limit)) + Array(repeating: pad, count: limit - valid),
      mask: (0..<limit).map { $0 < valid ? 1 : 0 },
      warnings: ids.count > limit
        ? ["prompt_truncated: This model reads only the first 512 tokens of a description. The rest was ignored."] : [])
  }
}
