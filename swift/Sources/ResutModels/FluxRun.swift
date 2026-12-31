import Foundation
import MetalPerformanceShadersGraph
import ResutMetal

extension Pipeline {
  func fluxText(_ input: FluxInput) throws -> Tensor {
    let n = input.ids.count
    let d = 2560
    let prefix = "model.language_model."
    qWide = true
    defer { qWide = false }
    return try stage("text_encoder", "text_encoder") { w in
      let layer = try block("language", w, prefix + "layers.0.") { try $0.qwen(n, d) }
      let pair = try (0..<2).map { _ in try gpu.tensor([n, d], .float32) }
      let caption = try gpu.tensor([n, d * 8], .float32)
      let ids = try gpu.tensor([n], .uInt32, bytes(input.ids.map(UInt32.init)))
      let (c, s) = phases(input.positions, half: 64, base: 5e6, reciprocal: true)
      let mask = try gpu.tensor([1, 1, n, n], .float32)
      let m = mask.pointer.assumingMemoryBound(to: Float.self)
      for i in 0..<n * n { m[i] = i % n <= i / n && input.mask[i % n] == 1 ? 0 : -Float.infinity }
      var args = try [
        "mask": mask, "cos": gpu.tensor([n, 64], .float32, bytes(c)),
        "sin": gpu.tensor([n, 64], .float32, bytes(s)),
      ]
      finishReadAhead("text_encoder")
      for group in 0..<8 {
        try submit { cb in
          if group == 0 {
            try gpu.dispatch(
              cb, "embedding32", [w.get(prefix + "embed_tokens.weight"), ids, pair[0]], [UInt32(d)],
              count: n * d)
          }
          for i in group * 4..<group * 4 + 4 {
            args["x"] = pair[i % 2]
            try layer.encode(cb, args, [pair[1 - i % 2]]) {
              try w.get(prefix + "layers.\(i)." + $0)
            }
          }
          try gpu.dispatch(cb, "fluxTap", [pair[0], caption], [UInt32(group)], count: n * d)
        }
      }
      return caption
    }
  }

  // With isolated inputs every evaluation starts from its recorded sample and time pair.
  func fluxRun(
    _ input: FluxInput, _ caption: Tensor, _ initial: Tensor, _ mode: FluxMode,
    isolated: [Int: (Tensor, Float, Float)]? = nil,
    observe: ((Int, Tensor, Tensor) throws -> Void)? = nil
  ) throws -> Tensor {
    try stage("denoiser", "transformer") { w in
      let t = input.ids.count
      let n = geometry.n
      let rows = t + n
      let d = 3072
      let arena = FluxArena(gpu)
      let state = try gpu.tensor([rows, d], .float32)
      let text = try Tensor(state.buffer, [t, d], .float32)
      let image = try Tensor(state.buffer, [n, d], .float32, offset: t * d * 4)
      let base = try gpu.tensor([t, d], .float32)
      let mods = try (0..<4).map { _ in try gpu.tensor([1, 3 * d], .float32) }
      let final = try gpu.tensor([1, 2 * d], .float32)
      let captionOp = try block("caption", w, "") { b in
        try [b.project32(b.input("text", [t, 20480], .float32), "context_embedder")]
      }
      let start = try block("start", w, "") { try $0.fluxStart(n) }
      let end = try block("end", w, "") { try $0.fluxHead(n) }
      func stack(
        _ x: Tensor, _ m: [Tensor], _ split: Int, _ coords: [Float], _ prefix: String, _ count: Int
      ) throws -> (Submission) throws -> Void {
        var layer = FluxLayer(arena: arena, n: x.shape[0], mode: mode)
        let y = try layer.build(w, x, m, split, coords)
        return { cb in
          for i in 0..<count {
            try layer.encode(cb, prefix + "\(i).")
            try copy(cb, y, x)
            // Bound long command buffers without waiting between blocks.
            if layer.n > 6144 || (layer.n > 2048 && i % 4 == 3) { cb.commitAndContinue() }
          }
        }
      }
      func copy(_ cb: Submission, _ a: Tensor, _ b: Tensor) throws {
        guard a.length == b.length, let e = cb.makeBlitCommandEncoder() else {
          throw Failure("state copy")
        }
        e.copy(
          from: a.buffer, sourceOffset: a.offset, to: b.buffer, destinationOffset: b.offset,
          size: a.length)
        e.endEncoding()
      }
      let joint = try stack(
        state, [mods[1], mods[3]], t, input.text + geometry.fluxImage, "single_transformer_blocks.",
        28)
      let txt = try stack(text, [mods[0]], 0, input.text, "txt_mode_blocks.", 5)
      let img = try stack(image, [mods[2]], 0, geometry.fluxImage, "mode_blocks.image.", 5)
      let schedule = FluxSchedule()
      func time(_ value: Float) throws -> Tensor {
        let a = (0..<128).map { value * 1000 * expf(-logf(10000) * Float($0) / 128) }
        return try gpu.tensor([1, 256], .float32, bytes(a.map(cosf) + a.map(sinf)))
      }
      let zero = try time(0)
      let v = try gpu.tensor([n, 128], .float32)
      let pair = try (0..<2).map { _ in try gpu.tensor([n, 128], .float32) }
      var sample = initial
      finishReadAhead("transformer")
      try submit { try captionOp.encode($0, ["text": caption], [base], weight: w.get) }
      for i in isolated?.keys.sorted() ?? Array(0..<16) {
        try Task.checkCancellation()
        let (x, a, b) = isolated?[i] ?? (sample, schedule.model[i], schedule.model[i + 1])
        let dst = pair[i % 2]
        let args = try ["from": time(a), "to": time(b), "zero": zero, "sample": x]
        try submit { cb in
          try start.encode(cb, args, mods + [final, image], weight: w.get)
          try copy(cb, base, text)
          try txt(cb)
          try img(cb)
          try joint(cb)
          try end.encode(cb, ["x": image, "h": final], [v], weight: w.get)
          try gpu.dispatch(
            cb, "euler32", [x, v, dst], [(schedule.sigmas[i + 1] - schedule.sigmas[i]).bitPattern],
            count: v.count)
        }
        try observe?(i, v, dst)
        sample = dst
      }
      return sample
    }
  }
}

extension Graph {
  func fluxStart(_ n: Int) throws -> [Node] {
    let b = self
    func embed(_ input: String, _ key: String) throws -> Node {
      let a = try b.project32(b.input(input, [1, 256], .float32), key + ".linear_1")
      return try b.project32(b.mul(a, b.g.sigmoid(with: a, name: nil)), key + ".linear_2")
    }
    let target = try embed("to", "target_timestep_embedder")
    var outputs = [Node]()
    for (stream, key) in [("txt", "zero"), ("image", "from")] {
      let e = try b.add(embed(key, "timestep_embedder"), target)
      let a = b.mul(e, b.g.sigmoid(with: e, name: nil))
      for phase in ["early", "single"] {
        outputs.append(try b.project32(a, phase + "_stream_modulations." + stream + ".linear"))
      }
      if stream == "image" { outputs.append(try b.project32(a, "norm_out.linear")) }
    }
    outputs.append(try b.project32(b.input("sample", [n, 128], .float32), "x_embedders.image"))
    return outputs
  }
  func fluxHead(_ n: Int) throws -> [Node] {
    let b = self
    let d = 3072
    let x = b.normalized(b.input("x", [n, d], .float32), axes: [1], center: true)
    let h = b.input("h", [1, 2 * d], .float32)
    let f = b.add(b.mul(x, b.add(b.scalar(1), b.slice(h, 1, 0, d))), b.slice(h, 1, d, d))
    return try [b.project32(f, "proj_out")]
  }
}
