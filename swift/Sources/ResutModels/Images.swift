import CoreGraphics
import Foundation
import ImageIO
import ResutMetal
import UniformTypeIdentifiers
import zlib

func pixels(_ raw: [Float]) -> [Float] { raw.map { min(1, max(0, ($0 + 1) * 0.5)) } }
func nchw(_ raw: [Float]) -> [Float] {
  let size = raw.count / 3
  return raw.indices.map { raw[($0 % size) * 3 + $0 / size] }
}
struct RGB {
  let width: Int, height: Int, data: Data
  init(_ g: Geometry, _ values: [Float], qwen: Bool = false) throws {
    width = g.width
    height = g.height
    guard values.count == width * height * 3, values.allSatisfy({ (0...1).contains($0) }) else {
      throw Failure("invalid pixel array")
    }
    let rule: FloatingPointRoundingRule = qwen ? .toNearestOrEven : .toNearestOrAwayFromZero
    data = Data(values.map { UInt8(($0 * 255).rounded(rule)) })
  }
  func png() throws -> Data {
    // Rust writes RGB8, filter zero, one level-six zlib stream, no ancillary chunks.
    var scans = Data(capacity: data.count + height)
    for row in stride(from: 0, to: data.count, by: width * 3) {
      scans.append(0)
      scans.append(data[row..<(row + width * 3)])
    }
    var n = compressBound(UInt(scans.count))
    var compressed = Data(count: Int(n))
    let status = compressed.withUnsafeMutableBytes { dst in
      scans.withUnsafeBytes { src in
        compress2(
          dst.bindMemory(to: UInt8.self).baseAddress, &n,
          src.bindMemory(to: UInt8.self).baseAddress, UInt(src.count), 6)
      }
    }
    guard status == Z_OK else { throw Failure("PNG compression failed") }
    compressed.count = Int(n)
    func word(_ value: Int) -> Data { withUnsafeBytes(of: UInt32(value).bigEndian) { Data($0) } }
    var png = Data([137, 80, 78, 71, 13, 10, 26, 10])
    func chunk(_ tag: String, _ payload: Data) {
      let bytes = Data(tag.utf8) + payload
      png.append(word(payload.count))
      png.append(bytes)
      png.append(
        word(
          Int(
            bytes.withUnsafeBytes {
              crc32(0, $0.bindMemory(to: UInt8.self).baseAddress, UInt32($0.count))
            })))
    }
    chunk("IHDR", word(width) + word(height) + Data([8, 2, 0, 0, 0]))
    chunk("IDAT", compressed)
    chunk("IEND", Data())
    return png
  }
  init(_ url: URL) throws {
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
      CGImageSourceGetType(src) as String? == UTType.png.identifier,
      let image = CGImageSourceCreateImageAtIndex(src, 0, nil),
      let space = CGColorSpace(name: CGColorSpace.sRGB)
    else { throw Failure("invalid PNG") }
    width = image.width
    height = image.height
    guard width <= Int(Int32.max) / 4 / height,
      let context = CGContext(
        data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
        space: space, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue), let ptr = context.data
    else { throw Failure("cannot allocate pixels") }
    context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
    let p = ptr.assumingMemoryBound(to: UInt8.self)
    var rgb = Data(capacity: width * height * 3)
    withExtendedLifetime(context) { [width, height] in
      for i in 0..<width * height { rgb.append(p.advanced(by: i * 4), count: 3) }
    }
    data = rgb
  }
  func compare(_ other: RGB) throws -> [String: Any] {
    guard width == other.width, height == other.height else {
      throw Failure("image dimensions differ")
    }
    var peak = 0
    var sum = 0
    var square = 0
    for i in data.indices {
      let d = abs(Int(data[i]) - Int(other.data[i]))
      peak = max(peak, d)
      sum += d
      square += d * d
    }
    let mse = Double(square) / Double(data.count)
    var row: [String: Any] = [
      "max_absolute": peak, "mean_absolute": Double(sum) / Double(data.count), "psnr_db": NSNull(),
    ]
    if square > 0 { row["psnr_db"] = 10 * log10(255 * 255 / mse) }
    return row
  }
}
