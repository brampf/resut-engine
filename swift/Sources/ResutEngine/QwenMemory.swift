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
  // Exclude the persistent FP32 decoder weights. Keep the 1024² high
  // water in the allowance until the smaller bands have been measured.
  var transformerScratch: Int { arena + (4 << 30) }
  var decoderScratch: Int { min(16 << 30, max(4 << 30, rgba * 1024)) }
  package init(_ w: Int, _ h: Int) {
    let pixels = w * h
    rows = h / 4
    plane = pixels * 288
    rgba = pixels * 16
    // A, B and C require 4608, 2304 and 1152 bytes per column
    // per input row at the last three levels, including the halo.
    let available = (3 << 30) - plane - rgba
    // Up to 1024², keep a window near the measured 512² working set.
    // Grow linearly to the validated 2560×1440 window (96 × 2560).
    let window = 65536 + max(0, pixels - 1024 * 1024) * 180224 / (2560 * 1440 - 1024 * 1024)
    let capacity = min(
      max(48, window / w), available / (8064 * w), (available - pixels * 72) / (6912 * w))
    let maxBand = rows <= capacity ? rows : max(1, capacity - 24)
    let count = (rows + maxBand - 1) / maxBand
    band = (rows + count - 1) / count
    let tile = min(rows, band + 24) * w
    slots = [4608, 2304, 1152].map { max(pixels * 72, tile * $0) }
  }
}

package struct QwenWeights: Sendable {
  let text, transformer: Int
  let vae = 1_012_281_936
  package init(_ catalog: Catalog) {
    func size(_ prefix: String) -> Int {
      catalog.assets.filter { $0.path.hasPrefix(prefix) && catalog.used($0.path) }.reduce(0) {
        $0 + $1.bytes
      }
    }
    text = size("text_encoder/")
    transformer = size("transformer/")
  }
  var full: Int { text + transformer + vae }
  func peak(_ m: QwenMemory, staged: Bool) -> Int {
    if !staged { return full + max(m.transformerScratch, m.decoderScratch) }
    return vae + max(text + (3 << 30), transformer + m.transformerScratch, m.decoderScratch)
  }
  // Placement already reserves the other models. Expand only within both ceilings.
  func dispatch(_ m: QwenMemory, allowance: Int, staged: Plan, budget: Int, combined: Int)
    -> Plan
  {
    let keep = staged.retained
    let peak = peak(m, staged: false) + allowance
    guard peak <= budget - keep, keep == 0 || peak <= combined - keep else { return staged }
    let high = max(staged.peak_bytes, peak + keep)
    var plan = Plan(
      resident_bytes: full + keep, activation_bytes: peak - full,
      peak_bytes: high, headroom_bytes: budget - high, other: staged.other, retained: keep)
    plan.bindings = .both
    return plan
  }
  package func needsStaging(_ m: QwenMemory, tokens: Int, budget: Int) -> Bool {
    peak(m, staged: false) + tokens * (768 << 10) > budget
  }
}
