// FP32 decoder live ranges. Prefix and band passes reuse the same three
// regions. Only the quarter-resolution feature plane survives across bands.
package struct QwenMemory {
  package let rows, band, plane, rgba: Int
  package let slots: [Int]
  // Shift the first and last windows inwards. Every band compiles to one shape.
  package func window(_ i: Int) -> Range<Int> {
    let count = min(rows, band + 24)
    let start = min(max(i - 12, 0), rows - count)
    return start..<(start + count)
  }
  package var arena: Int { slots.reduce(plane, +) }
  package var decoder: Int { arena + rgba }
  package let image: Int
  // Keep the pre-arena high water covered until new host samples replace it.
  package var workspace: Int { max(image, decoder) + (3 << 30) + rgba / 16 * 5376 }
  package init(_ w: Int, _ h: Int) {
    let pixels = w * h
    rows = h / 4
    plane = pixels * 288
    rgba = pixels * 16
    // A, B and C require 4608, 2304 and 1152 bytes per column
    // per input row at the last three levels, including the halo.
    let available = (3 << 30) - plane - rgba
    let capacity = min(available / (8064 * w), (available - pixels * 72) / (6912 * w))
    let maxBand = rows <= capacity ? rows : max(1, capacity - 24)
    let count = (rows + maxBand - 1) / maxBand
    band = (rows + count - 1) / count
    let tile = min(rows, band + 24) * w
    slots = [4608, 2304, 1152].map { max(pixels * 72, tile * $0) }
    // Two 4096-wide FP32 states, two rotary planes and four latent buffers.
    image = pixels / 256 * (32768 + 512 + 4 * 256)
  }
}
