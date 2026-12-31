import Foundation
import MetalPerformanceShadersGraph
import ResutMetal

import struct ResutEngine.QwenMemory

extension Graph {
  func qConv(_ x: Node, _ key: String, _ up: Bool = false) throws -> Node {
    guard let dims = shapes[key + ".weight"], dims.count == 4 else {
      throw Failure("invalid decoder convolution " + key)
    }
    let y = try convolutionNode(x, dims[2], up, weight(key + ".weight"), weight(key + ".bias"))
    return y
  }
  func pixelNorm(_ x: Node, _ key: String, _ channels: Int) throws -> Node {
    let length = g.squareRoot(with: g.reductionSum(with: mul(x, x), axis: 3, name: nil), name: nil)
    let denominator = g.maximum(length, scalar(1e-12), name: nil)
    let gain = try shape(weight(key + ".gamma"), [channels])
    return mul(mul(g.division(x, denominator, name: nil), scalar(sqrt(Double(channels)))), gain)
  }
  func qResidual(_ dims: [Int], _ out: Int) throws -> [Node] {
    let x = input("x", dims, .float32)
    let skip = try dims[3] == out ? x : qConv(x, "conv_shortcut")
    let a = try qConv(silu(pixelNorm(x, "norm1", dims[3])), "conv1")
    return try [add(skip, qConv(silu(pixelNorm(a, "norm2", out)), "conv2"))]
  }
  func qUp(_ dims: [Int], _ stage: Int) throws -> [Node] {
    let h = dims[1]
    let w = dims[2]
    let c = dims[3]
    let x = input("x", dims, .float32)
    let skip = input("skip", [1, h, w, stage < 2 ? c : c * 2], .float32)
    let pair = shape(skip, stage < 2 ? [h, 1, w, 1, c, 1] : [h, 1, w, 1, c, 2])
    let selected =
      stage < 2 ? pair : stage == 2 ? slice(pair, 5, 1, 1) : perm(pair, [0, 5, 2, 3, 4, 1])
    let expanded = g.broadcast(
      selected, shape: [NSNumber(value: h), 2, NSNumber(value: w), 2, NSNumber(value: c), 1],
      name: nil)
    return try [add(shape(expanded, [1, h * 2, w * 2, c]), qConv(x, "upsampler.resample.1", true))]
  }
}
extension Pipeline {
  func imagePixels(_ decoded: Tensor) throws -> [Float] {
    if !qwen { return try pixels(floats(decoded.data(), "BF16")) }
    let rgba = try floats(decoded.data(), "F32")
    return pixels((0..<rgba.count / 4 * 3).map { rgba[$0 + $0 / 3] })
  }
  func qDecode(_ source: Tensor, _ packed: Bool, checkpoint: () throws -> Void) throws -> Tensor {
    try stage("vae_decode", "vae") { w in
      let g = geometry
      var values = try floats(source.data(), source.type == .float32 ? "F32" : "BF16")
      if packed {
        struct Stats: Decodable { let latents_mean, latents_std: [Float] }
        let file = try model.snapshot.asset("vae/config.json", nil)
        let s = try JSONDecoder().decode(Stats.self, from: file.read(0, file.size))
        guard s.latents_mean.count == 64, s.latents_std.count == 64 else {
          throw Failure("latent statistics")
        }
        for i in values.indices {
          values[i] = values[i] * s.latents_std[i % 64] + s.latents_mean[i % 64]
        }
      } else {
        values = values.indices.map { values[$0 % 64 * g.n + $0 / 64] }
      }
      // Encode a batch before waiting. Retain only the current band at high resolution.
      let layout = QwenMemory(g.width, g.height)
      let arena = try qScratch ?? gpu.buffer(layout.arena)
      qScratch = nil
      let sizes = layout.slots + [layout.plane]
      func view(_ slot: Int, _ shape: [Int]) throws -> Tensor {
        let t = try Tensor(arena, shape, .float32, offset: sizes.prefix(slot).reduce(0, +))
        guard t.length <= sizes[slot] else { throw Failure("decoder scratch overflow") }
        return t
      }
      var batch = [(Submission) throws -> Void]()
      func flush() throws {
        defer { batch.removeAll(keepingCapacity: true) }
        #if Telemetry
          let start = milliseconds()
          var encoded = 0.0
        #endif
        try groups(batch.count, checkpoint: checkpoint) { cb, i in
          #if Telemetry
            let begin = milliseconds()
          #endif
          try batch[i](cb)
          #if Telemetry
            encoded += milliseconds() - begin
            timings["decoder_graph_ms", default: 0] += cb.graphMS
            timings["decoder_feeds_ms", default: 0] += cb.feedsMS
          #endif
        }
        #if Telemetry
          timings["decoder_encode_ms", default: 0] += encoded
          timings["decoder_drain_ms", default: 0] += milliseconds() - start - encoded
          timings["decoder_batches", default: 0] += 1
        #endif
      }
      func run(
        _ slot: Int, _ key: String, _ prefix: String, _ x: Tensor, _ shape: [Int],
        _ extra: [String: Tensor] = [:], _ build: (Graph) throws -> [Node]
      ) throws -> Tensor {
        let op = try block(key + String(describing: x.shape), w, prefix, build)
        let dst = try view(slot, shape)
        for t in [x] + Array(extra.values) where t.buffer === arena {
          guard dst.offset + dst.length <= t.offset || t.offset + t.length <= dst.offset else {
            throw Failure("decoder scratch alias")
          }
        }
        var args = extra
        args["x"] = x
        batch.append { try op.encode($0, args, [dst]) { try w.get(prefix + $0) } }
        return dst
      }
      func residual(_ slot: Int, _ x: Tensor, _ prefix: String, _ c: Int) throws -> Tensor {
        let shape = Array(x.shape.prefix(3)) + [c]
        return try run(slot, "res\(c)", prefix, x, shape) { try $0.qResidual(x.shape, c) }
      }
      let start = try gpu.tensor([1, g.h, g.w, 64], .float32, bytes(values))
      let dims = [1, g.h, g.w, 1152]
      var h = try run(0, "entry", "", start, dims) { b in
        try [
          b.qConv(
            b.qConv(b.input("x", start.shape, .float32), "post_quant_conv"), "decoder.conv_in")
        ]
      }
      h = try residual(1, h, "decoder.mid_block.resnets.0.", 1152)
      let att = "decoder.mid_block.attentions.0."
      let qkv = try run(2, "qkv", att, h, [3, g.n, 1152]) { b in
        let a = try b.qConv(b.pixelNorm(b.input("x", dims, .float32), "norm", 1152), "to_qkv")
        return [b.perm(b.shape(a, [g.n, 3, 1152]), [1, 0, 2])]
      }
      let context = try view(0, dims)
      for i in stride(from: 0, to: g.n, by: 512) {
        batch.append { [self] cb in
          let count = min(512, g.n - i)
          let query = [1, 1, count, 1152]
          let all = [1, 1, g.n, 1152]
          let op = try block("spatial\(count)", w, "") { b in
            [
              b.g.scaledDotProductAttention(
                query: b.input("q", query, .float32), key: b.input("k", all, .float32),
                value: b.input("v", all, .float32), scale: 1 / sqrt(Float(1152)), name: nil)
            ]
          }
          try op.encode(
            cb,
            [
              "q": Tensor(qkv.buffer, query, .float32, offset: qkv.offset + i * 4608),
              "k": Tensor(qkv.buffer, all, .float32, offset: qkv.offset + g.n * 4608),
              "v": Tensor(qkv.buffer, all, .float32, offset: qkv.offset + g.n * 9216),
            ], [Tensor(context.buffer, query, .float32, offset: context.offset + i * 4608)],
            weight: w.get)
        }
      }
      h = try run(2, "proj", att, context, dims, ["skip": h]) { b in
        try [b.add(b.input("skip", dims, .float32), b.qConv(b.input("x", dims, .float32), "proj"))]
      }
      h = try residual(0, h, "decoder.mid_block.resnets.1.", 1152)
      func up(_ index: Int, _ x: Tensor) throws -> Tensor {
        let c = [1152, 1152, 576, 288, 144][index]
        let prefix = "decoder.up_blocks.\(index)."
        // Preserve x for the shortcut until upsampling. Level four has no shortcut.
        let (a, b, out) = [(1, 2, 2), (1, 0, 3), (2, 0, 1), (2, 0, 0), (1, 0, 0)][index]
        var y = x
        for j in 0..<3 { y = try residual(j == 1 ? b : a, y, prefix + "resnets.\(j).", c) }
        if index == 4 { return y }
        let shape = y.shape
        return try run(
          out, "up\(index)", prefix, y, [1, shape[1] * 2, shape[2] * 2, c], ["skip": x]
        ) {
          try $0.qUp(shape, index)
        }
      }
      for i in 0..<2 { h = try up(i, h) }
      try flush()
      #if Telemetry
        timings["decoder_arena_bytes"] = Double(layout.arena)
        timings["decoder_band_rows"] = Double(layout.band)
        timings["decoder_prefix_owned_bytes"] = Double(
          max(0, gpu.device.currentAllocatedSize - mappedBytes))
      #endif
      if layout.band < layout.rows { dropGraphs() }
      // Six local convolutions, then ceil((1 + 6 + 8/2)/2) more rows of halo.
      let result = try gpu.tensor([1, g.height, g.width, 4], .float32)
      let rows = layout.rows
      let strideBytes = g.width * 16
      let band = layout.band
      for i in stride(from: 0, to: rows, by: band) {
        try autoreleasepool {
          let window = layout.window(i)
          let first = window.lowerBound
          let end = window.upperBound
          let tile = try Tensor(
            h.buffer, [1, end - first, g.width / 4, 1152], .float32,
            offset: h.offset + first * g.width * 1152)
          let x = try up(4, up(3, up(2, tile)))
          let rgba = try run(0, "out", "decoder.", x, [1, 4 * (end - first), g.width, 4]) { b in
            let a = try b.pixelNorm(b.input("x", x.shape, .float32), "norm_out", 144)
            let y = try b.qConv(b.silu(a), "conv_out")
            return [b.g.maximum(b.scalar(-1), b.g.minimum(y, b.scalar(1), name: nil), name: nil)]
          }
          try flush()
          memcpy(
            result.pointer + i * 4 * strideBytes, rgba.pointer + (i - first) * 4 * strideBytes,
            min(band, rows - i) * 4 * strideBytes)
        }
      }
      return result
    }
  }
}
