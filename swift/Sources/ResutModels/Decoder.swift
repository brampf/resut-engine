import Foundation
import MetalPerformanceShadersGraph
import ResutMetal

extension Graph {
  func convolution(_ xShape: [Int], _ kernel: Int, _ up: Bool) throws -> [Node] {
    return try [convolutionNode(input("x", xShape), kernel, up, weight("weight"), weight("bias"))]
  }
  func convolutionNode(_ source: Node, _ kernel: Int, _ up: Bool, _ filter: Node, _ bias: Node)
    throws -> Node
  {
    var x = source
    guard let xShape = x.shape?.map({ $0.intValue }) else {
      throw Failure("invalid convolution shape")
    }
    if up {
      let h = xShape[1]
      let w = xShape[2]
      let c = xShape[3]
      let repeated = g.broadcast(
        shape(x, [h, 1, w, 1, c]), shape: dims([h, 2, w, 2, c]), name: nil)
      x = shape(repeated, [1, h * 2, w * 2, c])
    }
    let p = kernel / 2
    guard
      let d = MPSGraphConvolution2DOpDescriptor(
        strideInX: 1, strideInY: 1, dilationRateInX: 1, dilationRateInY: 1, groups: 1,
        paddingLeft: p, paddingRight: p, paddingTop: p, paddingBottom: p, paddingStyle: .explicit,
        dataLayout: .NHWC, weightsLayout: .HWIO)
    else { throw Failure("invalid convolution") }
    let w = perm(filter, [2, 3, 1, 0])
    return add(g.convolution2D(x, weights: w, descriptor: d, name: nil), bias)
  }
  func spatial(_ image: [Int]) throws -> [Node] {
    let x = input("x", image, decoder32 ? .float32 : .bFloat16)
    let n = image[1] * image[2]
    let f = shape(x, [image[1], image[2], 32, 16])
    let z = shape(normalized(f, axes: [0, 1, 3], center: true), [n, 512])
    let norm = try cast(
      add(
        mul(z, cast(weight("group_norm.weight"), .float32)),
        cast(weight("group_norm.bias"), .float32)), decoder32 ? .float32 : .bFloat16)
    return try ["to_q", "to_k", "to_v"].map {
      try shape(linear(norm, $0, bias: true), [1, 1, n, 512])
    }
  }
}

extension Pipeline {
  func conv(
    _ cb: Submission, _ w: Weights, _ key: String, _ x: Tensor, _ dst: Tensor,
    up: Bool = false
  ) throws {
    let filter = try w.get(key + ".weight")
    if x.type == .float32 {
      // Normalize globally. Band only the convolution, retaining one source halo row.
      let h = x.shape[1]
      let scale = up ? 2 : 1
      let row = dst.shape[2] * dst.shape[3]
      let band = max(1, (64 << 20) / (scale * row * 4))
      for start in stride(from: 0, to: h, by: band) {
        let end = min(start + band, h)
        let lo = max(0, start - 1)
        let hi = min(h, end + 1)
        let shape = [1, hi - lo, x.shape[2], x.shape[3]]
        let trim = (start - lo) * scale
        let rows = (end - start) * scale
        let op = try block("band-\(shape)-\(filter.shape)-\(scale)-\(trim)-\(rows)", w, key + ".") {
          b in
          let y = try b.convolutionNode(
            b.input("x", shape, .float32), filter.shape[2], up, b.weight("weight"), b.weight("bias")
          )
          return [b.slice(y, 1, trim, rows)]
        }
        let src = try Tensor(
          x.buffer, shape, .float32, offset: x.offset + lo * x.shape[2] * x.shape[3] * 4)
        let out = try Tensor(
          dst.buffer, [1, rows, dst.shape[2], dst.shape[3]], .float32,
          offset: dst.offset + start * scale * row * 4)
        try op.encode(cb, ["x": src], [out]) { try w.get(key + "." + $0) }
      }
      return
    }
    let id = "conv-\(x.shape)-\(filter.shape)-\(up)"
    let op = try block(id, w, key + ".") { try $0.convolution(x.shape, filter.shape[2], up) }
    try op.encode(cb, ["x": x], [dst]) { try w.get(key + "." + $0) }
  }
  func spatial(_ cb: Submission, _ w: Weights, _ x: Tensor, _ dst: Tensor) throws {
    let prefix = "decoder.mid_block.attentions.0."
    let n = x.count / 512
    let shape = [1, 1, n, 512]
    let qkv = try (0..<3).map { _ in try gpu.tensor(shape, x.type) }
    let project = try block("spatial", w, prefix) { try $0.spatial(x.shape) }
    try project.encode(cb, ["x": x], qkv) { try w.get(prefix + $0) }
    // Bound temporary scores even on an unfused 512-wide attention implementation.
    let context = try gpu.tensor([n, 512], x.type)
    for start in stride(from: 0, to: n, by: 512) {
      let rows = min(512, n - start)
      let query = [1, 1, rows, 512]
      let sdpa = try block("spatial-\(rows)", w, "") { b in
        let a = b.g.scaledDotProductAttention(
          query: b.input("q", query, x.type), key: b.input("k", shape, x.type),
          value: b.input("v", shape, x.type),
          scale: 1 / sqrt(Float(512)), name: nil)
        return [a]
      }
      let q = try Tensor(
        qkv[0].buffer, query, x.type, offset: start * (x.type == .float32 ? 2048 : 1024))
      let y = try Tensor(
        context.buffer, query, x.type, offset: start * (x.type == .float32 ? 2048 : 1024))
      try sdpa.encode(cb, ["q": q, "k": qkv[1], "v": qkv[2]], [y], weight: w.get)
    }
    let out = try block("spatialOut", w, prefix) { b in
      let a = try b.linear(b.input("context", [n, 512], x.type), "to_out.0", bias: true)
      return [b.add(b.input("x", x.shape, x.type), b.shape(a, x.shape))]
    }
    try out.encode(cb, ["x": x, "context": context], [dst]) { try w.get(prefix + $0) }
  }
  func decode(
    _ source: Tensor, packed: Bool = true, checkpoint: () throws -> Void = { try Task.checkCancellation() }
  ) throws -> Tensor {
    if qwen { return try qDecode(source, checkpoint: checkpoint) }
    return try stage("vae_decode", "vae") { w in
      let full = model.snapshot.catalog.bundle.flux3
      let dtype: MPSDataType = full ? .float32 : .bFloat16
      let suffix = full ? "32" : ""
      let h = geometry.h * 2
      let width = geometry.w * 2
      let stats = try gpu.tensor([32832], .float32)
      func norm(_ cb: Submission, _ x: Tensor, _ key: String, _ result: Tensor) throws {
        let c = UInt32(x.shape[3])
        for pass: UInt32 in [0, 1] {
          let params = [UInt32(x.count / Int(c)), c, pass, 0]
          try gpu.dispatch(cb, "partial" + suffix, [x, stats], params, count: 32768)
          try gpu.dispatch(cb, "reduceGroup", [stats], params, count: 32)
        }
        var inputs = try [x, w.get(key + ".weight"), w.get(key + ".bias"), stats]
        let inPlace = x.buffer === result.buffer
        if !inPlace { inputs.append(result) }
        try gpu.dispatch(
          cb, (inPlace ? "activateInPlace" : "activate") + suffix, inputs, [c], count: x.count)
      }
      func resnet(_ cb: Submission, _ key: String, _ x: Tensor, _ tmp: Tensor, _ y: Tensor)
        throws
      {
        // A projected shortcut frees the wide input after both statistics
        // reductions. Activate it in place, then reuse its prefix for norm2.
        let shortcut: Tensor
        let first: Tensor
        let second: Tensor
        if x.shape != y.shape {
          shortcut = tmp
          try conv(cb, w, key + ".conv_shortcut", x, shortcut)
          first = x
          second = try Tensor(x.buffer, y.shape, dtype)
        } else {
          shortcut = x
          first = tmp
          second = tmp
        }
        try norm(cb, x, key + ".norm1", first)
        try conv(cb, w, key + ".conv1", first, y)
        try norm(cb, y, key + ".norm2", second)
        try conv(cb, w, key + ".conv2", second, y)
        try gpu.dispatch(cb, "residual" + suffix, [shortcut, y], [0], count: y.count)
      }
      // Each resolution starts in A. Three residuals ping-pong A → B → A → B,
      // so upsampling can write A again. The last level enters at 256 channels
      // and narrows to 128. These maxima cover every smaller level as well.
      let pixels = geometry.width * geometry.height
      let aBuffer = try gpu.buffer(pixels * 256 * (full ? 4 : 2))
      let scratchBuffer = try gpu.buffer(pixels * 128 * (full ? 4 : 2))
      let bBuffer = try gpu.buffer(pixels * 128 * (full ? 4 : 2))
      var state = try Tensor(aBuffer, [1, h, width, 512], dtype)
      try submit { cb in
        let shape = [1, h, width, z ? 16 : 32]
        let latent: Tensor
        if !packed {
          guard source.shape == shape, source.type == dtype else { throw Failure("invalid decoder input") }
          latent = source
        } else if full {
          var a = try floats(source.data(), "F32")
          a = try geometry.fluxUnpack(
            a, mean: floats(w.get("bn.running_mean").data(), "F32"),
            variance: floats(w.get("bn.running_var").data(), "F32"), primary: false)
          guard a.count == 32 * h * width else { throw Failure("invalid decoder input") }
          a = a.indices.map { a[$0 % 32 * h * width + $0 / 32] }
          latent = try gpu.tensor(shape, .float32, bytes(a))
        } else if z {
          latent = try gpu.tensor(shape)
          try gpu.dispatch(
            cb, "zDecode", [source, latent], [UInt32(h * width)], count: latent.count)
        } else {
          guard source.type == .float32, source.shape == [geometry.n, 128] else {
            throw Failure("invalid packed decoder input")
          }
          latent = try gpu.tensor(shape)
          try gpu.dispatch(
            cb, "unpack",
            [source, w.get("bn.running_mean"), w.get("bn.running_var"), latent],
            [UInt32(geometry.w)], count: latent.count)
        }
        let projected = try z ? latent : gpu.tensor(shape, dtype)
        if !z { try conv(cb, w, "post_quant_conv", latent, projected) }
        let a = try Tensor(bBuffer, state.shape, dtype)
        let tmp = try Tensor(scratchBuffer, state.shape, dtype)
        try conv(cb, w, "decoder.conv_in", projected, a)
        try resnet(cb, "decoder.mid_block.resnets.0", a, tmp, state)
        try spatial(cb, w, state, a)
        try resnet(cb, "decoder.mid_block.resnets.1", a, tmp, state)
      }
      // Bound the lifetime of graph-internal convolution temporaries per resolution.
      for (level, channels) in [512, 512, 256, 128].enumerated() {
        let prefix = "decoder.up_blocks.\(level)."
        let rows = state.shape[1]
        let cols = state.shape[2]
        let shape = [1, rows, cols, channels]
        let tmp = try Tensor(scratchBuffer, shape, dtype)
        var alt = try Tensor(bBuffer, shape, dtype)
        try groups(full ? 4 : 1, checkpoint: { if full { try checkpoint() } }) { cb, group in
          let blocks = full ? group..<min(group + 1, 3) : 0..<3
          for i in blocks {
            try resnet(cb, prefix + "resnets.\(i)", state, tmp, alt)
            let next = try Tensor(state.buffer, shape, dtype)
            state = alt
            alt = next
          }
          if full && group < 3 { return }
          if level < 3 {
            let next = try Tensor(aBuffer, [1, rows * 2, cols * 2, channels], dtype)
            try conv(cb, w, prefix + "upsamplers.0.conv", state, next, up: true)
            state = next
          } else {
            try norm(cb, state, "decoder.conv_norm_out", tmp)
            let rgb = try gpu.tensor([1, rows, cols, 3], dtype)
            try conv(cb, w, "decoder.conv_out", tmp, rgb)
            state = rgb
          }
          #if Telemetry
            maxMetal = max(maxMetal, gpu.device.currentAllocatedSize)
          #endif
        }
      }
      return state
    }
  }
}
