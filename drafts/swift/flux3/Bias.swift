import Foundation
import ResutMetal
import Testing

@testable import ResutModels

// Swift Testing can interleave its stderr diagnostics with test stdout.
func tuneRow(_ row: [String: Any]) throws {
  guard let file = ProcessInfo.processInfo.environment["RESUT_TUNE_FILE"] else {
    return try emit(row)
  }
  let f = try FileHandle(forWritingTo: URL(fileURLWithPath: file))
  defer { try? f.close() }
  try f.seekToEnd()
  try f.write(
    contentsOf: JSONSerialization.data(withJSONObject: row, options: .sortedKeys) + Data([10]))
}

extension FluxError {
  fileprivate var row: [String: Double] {
    ["relative": relative, "slope": slope, "residual": residual]
  }
}

func biasReport(
  _ layer: FluxLayer, _ reference: FluxLayer, _ inputs: [Tensor], _ index: Int, _ prefix: String,
  _ weights: Weights
) throws {
  let a = layer.arena
  let gpu = a.gpu
  let n = layer.n
  let corrected = a.gain != 1
  if index == 0 && !corrected {
    for k in [128, 3072, 9216] {
      for blocked in (k == 128 ? [false] : [false, true]) {
        for kind in ["signed", "positive", "rounded", "dominant"] {
          try tuneRow([
            "k": k, "inner": blocked ? 256 : 0, "input": kind,
            "error": try a.probe(k, kind, blocked).row,
          ])
        }
      }
    }
    for kind in ["score", "value"] {
      try tuneRow(["k": 128, "input": kind, "error": try a.probe(128, kind).row])
    }
  }
  var table = [String: [String: Double]]()
  func compare(_ label: String, _ key: String) throws {
    let fast = try #require(layer.observations[key])
    let exact = try #require(reference.observations[key])
    var e = FluxError()
    e.add(fast, exact)
    table[label] = e.row
  }
  // Start both chains at the control's dumped inputs, bypassing rotary and modulation.
  for (key, t) in zip(["rq", "rk", "rv", "z"], inputs) {
    let b = try #require(a.buffers[key])
    memcpy(b.contents(), t.pointer, t.length)
  }
  guard layer.work.count == 11 else { throw Failure("unexpected fused layer") }
  _ = try gpu.submit { cb in
    for i in [1, 2, 3, 5, 6, 7, 8, 9] { try layer.work[i](cb, prefix) }
  }
  for key in ["q", "k", "v", "sdpa", "ff", "attention"] { try compare(key, key) }
  var up = FluxError()
  up.add(
    try a.tensor("ff.linear_in", [n, 18432]),
    try reference.arena.tensor("ff.linear_in", [n, 18432]))
  table["up"] = up.row
  // Isolate the final maps by restoring the strict activation and context.
  for key in ["hidden", "context"] {
    let src = try #require(reference.arena.buffers[key])
    let dst = try #require(a.buffers[key])
    memcpy(dst.contents(), src.contents(), n * (key == "hidden" ? 9216 : 3072) * 4)
  }
  _ = try gpu.submit { cb in for i in [6, 9] { try layer.work[i](cb, prefix) } }
  try compare("out", "attention")
  try compare("down", "ff")
  if !corrected {
    // Independent hypothesis check. Discard 13 fraction bits, then multiply strictly.
    let hidden = try a.tensor("hidden", [n, 9216])
    let bits = hidden.pointer.assumingMemoryBound(to: UInt32.self)
    for i in 0..<hidden.count { bits[i] &= 0xffff_e000 }
    let down = try #require(layer.observations["ff"])
    let weight = try weights.get(prefix + "ff.linear_out.weight")
    _ = try gpu.submit { cb in
      try a.dispatch(
        cb, "strict", [hidden, weight, down], [UInt32(n), 3072, 9216], 48, (n + 63) / 64)
    }
    try compare("down_truncated10", "ff")
    // All heads and rows, strict probabilities for both value maps.
    let band = 256
    let s = try (0..<3).map { _ in try gpu.tensor([24, band, n], .float32) }
    let v = try (0..<2).map { _ in try gpu.tensor([24, n, 128], .float32) }
    var score = FluxError()
    var value = FluxError()
    for start in stride(from: 0, to: n, by: band) {
      let m = min(band, n - start)
      let p = SIMD3(UInt32(n), UInt32(m), UInt32(start))
      _ = try gpu.submit { cb in
        for (i, suffix) in ["Exact", "R"].enumerated() {
          try a.dispatch(
            cb, "score" + suffix, [inputs[0], inputs[1], s[i]], p, (n + 127) / 128, (m + 127) / 128,
            24)
        }
        try a.dispatch(cb, "softR", [s[0], s[2]], p, 24 * m)
        for (i, suffix) in ["Exact", "R"].enumerated() {
          try a.dispatch(
            cb, "value32" + suffix, [s[2], inputs[2], v[i]], p, 1, (m + 127) / 128, 24)
        }
      }
      score.add(s[1], s[0], count: 24 * m * n)
    }
    value.add(v[1], v[0])
    table["score"] = score.row
    table["value"] = value.row
  }
  try tuneRow([
    "block": index, "variant": corrected ? "corrected" : "raw", "gain": a.gain, "parts": table,
  ])
}
