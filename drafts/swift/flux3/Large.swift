import Foundation
import ResutMetal

@testable import ResutModels

// Repeat the strict early image states, keeping the caption and using QHD positions.
// No QHD reference trajectory is implied by these derived inputs.
func largeBlock(
  _ gpu: Runtime, _ w: Weights, _ text: Tensor, _ image: Tensor, _ mods: [Tensor],
  _ positions: [Float]
) throws {
  let g = try Geometry(2560, 1440)
  let t = text.shape[0]
  let n = t + g.n
  let input = try gpu.tensor([n, 3072], .float32)
  memcpy(input.pointer, text.pointer, text.length)
  for offset in stride(from: text.length, to: input.length, by: image.length) {
    memcpy(input.pointer + offset, image.pointer, min(image.length, input.length - offset))
  }
  let truth = try gpu.tensor(input.shape, .float32)
  let prefix = "single_transformer_blocks.0."
  var failed = false
  for (mode, label) in [
    (FluxMode.reference, "strict+graph"), (.strict, "strict+fused"), (.split, "split+fused"),
  ] {
    var row: [String: Any] = [
      "variant": label, "block": 0, "image_tokens": g.n, "text_tokens": t, "rows": n,
      "tokens_per_row": g.w, "image_rows": g.h, "channels": 3072, "repetitions": 3,
    ]
    do {
      try autoreleasepool {
        var layer = FluxLayer(arena: FluxArena(gpu), n: n, mode: mode)
        let y = try layer.build(w, input, mods, t, positions + g.fluxImage)
        let out = layer.work.count - 5
        let full = { (cb: Submission) in try layer.encode(cb, prefix) }
        _ = try gpu.submit(full)
        let first = y.data()
        var wall = Set<String>()
        func median(_ key: String, _ op: (Submission) throws -> Void) throws -> Double {
          var times = [Double]()
          for _ in 0..<3 {
            let begin = milliseconds()
            let spans = try gpu.submit(op)
            if spans.isEmpty {
              wall.insert(key)
              times.append(milliseconds() - begin)
            } else {
              times.append(gpuMilliseconds(spans))
            }
            if key == "total"
              && !first.withUnsafeBytes({ memcmp($0.baseAddress, y.pointer, y.length) == 0 })
            {
              throw Failure("non-repeatable joint block")
            }
          }
          return times.sorted()[1]
        }
        row["total_ms"] = try median("total", full)
        if mode == .reference { memcpy(truth.pointer, y.pointer, y.length) }
        var e = FluxError()
        e.add(y, truth)
        row["relative_rmse"] = e.relative
        row["slope"] = e.slope
        row["cosine_distance"] = max(
          0, 1 - (1 + e.slope) / sqrt(1 + 2 * e.slope + e.square / e.norm))
        row["sdpa_ms"] = try median("sdpa") { cb in
          for i in 4..<out { try layer.work[i](cb, prefix) }
        }
        // Reuse the warmed activation. Include split packing, exclude SiLU and residuals.
        row["linear_ms"] = try median("linear") { cb in
          for i in [1, 2, 3, out, out + 1, out + 3] { try layer.work[i](cb, prefix) }
        }
        row["wall_fallback"] = wall.sorted()
      }
    } catch {
      row["error"] = String(describing: error)
      failed = true
    }
    try tuneRow(row)
    if failed && mode == .reference { break }
  }
  if failed { throw Failure("incomplete large-block comparison") }
}
