import CoreGraphics
import Foundation
import ImageIO
import ResutMetal
import UniformTypeIdentifiers

func pixels(_ raw: [Float]) -> [Float] { raw.map { min(1, max(0, ($0 + 1) * 0.5)) } }
func nchw(_ raw: [Float]) -> [Float] {
  let size = raw.count / 3
  return raw.indices.map { raw[($0 % size) * 3 + $0 / size] }
}
struct RGB {
  let width: Int, height: Int, data: Data
  init(_ g: Geometry, _ values: [Float]) throws {
    width = g.width
    height = g.height
    guard values.count == width * height * 3, values.allSatisfy({ (0...1).contains($0) }) else {
      throw Failure("invalid pixel array")
    }
    data = Data(values.map { UInt8(($0 * 255).rounded()) })
  }
  func png() throws -> Data {
    let out = NSMutableData()
    guard let space = CGColorSpace(name: CGColorSpace.sRGB),
      let source = CGDataProvider(data: data as CFData),
      let image = CGImage(
        width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 24, bytesPerRow: width * 3,
        space: space, bitmapInfo: CGBitmapInfo(rawValue: 0), provider: source, decode: nil,
        shouldInterpolate: false, intent: .defaultIntent),
      let dest = CGImageDestinationCreateWithData(out, UTType.png.identifier as CFString, 1, nil)
    else { throw Failure("cannot create PNG") }
    CGImageDestinationAddImage(dest, image, nil)
    guard CGImageDestinationFinalize(dest) else { throw Failure("PNG encoding failed") }
    return out as Data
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
