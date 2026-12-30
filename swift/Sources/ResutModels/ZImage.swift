import Foundation
import MetalPerformanceShadersGraph
import ResutMetal

extension Geometry {
  var sample: [Int] { [1, 16, h * 2, w * 2] }
  var frame: [Int] { [16, 1, h * 2, w * 2] }
}

private func aligned(_ n: Int) -> Int { (n + 31) & ~31 }

extension Graph {
  func affine(_ x: Node, _ key: String) throws -> Node {
    try add(project32(x, key), cast(weight(key + ".bias"), .float32))
  }
  func zNorm(_ x: Node, _ key: String) throws -> Node {
    try mul(
      normalized(x, axes: [-1], center: false, epsilon: 1e-5),
      cast(weight(key + ".weight"), .float32))
  }
  func zStart(_ geo: Geometry, _ length: Int) throws -> [Node] {
    func pad(_ x: Node, _ n: Int, _ key: String) throws -> Node {
      if aligned(n) == n { return x }
      let extra = try g.broadcast(
        cast(weight(key + "_pad_token"), .float32), shape: dims([aligned(n) - n, 3840]), name: nil)
      return cat([x, extra], 0)
    }
    let latent = input("latent", geo.frame)
    let patches = shape(
      perm(shape(latent, [16, geo.h, 2, geo.w, 2]), [1, 3, 2, 4, 0]), [geo.n, 64])
    let caption = try zNorm(input("text", [length, 2560]), "cap_embedder.0")
    let t = try affine(input("features", [1, 256], .float32), "t_embedder.mlp.0")
    return try [
      pad(affine(patches, "all_x_embedder.2-1"), geo.n, "x"),
      pad(affine(caption, "cap_embedder.1"), length, "cap"),
      affine(mul(t, g.sigmoid(with: t, name: nil)), "t_embedder.mlp.2"),
    ]
  }
  func zLayer(_ n: Int, _ conditioned: Bool) throws -> [Node] {
    let x = input("x", [n, 3840], .float32)
    let mod =
      try conditioned
      ? shape(affine(input("t", [1, 256], .float32), "adaLN_modulation.0"), [4, 3840]) : nil
    func scale(_ a: Node, _ i: Int) -> Node {
      cast(mod.map { mul(a, add(scalar(1), slice($0, 0, i, 1))) } ?? a)
    }
    func gate(_ i: Int) -> Node? { mod.map { g.tanh(with: slice($0, 0, i, 1), name: nil) } }
    let h = try scale(zNorm(x, "attention_norm1"), 0)
    func project(_ k: String) throws -> Node {
      let v = try heads(linear(h, "attention.to_" + k), n, 30)
      if k == "v" { return v }
      return try rotate(cast(zNorm(v, "attention.norm_" + k)), n, 30)
    }
    let a = try attend(project("q"), project("k"), project("v"), n, 30)
    let y = try residual(x, zNorm(linear(a, "attention.to_out.0"), "attention_norm2"), gate(1))
    let f = try scale(zNorm(y, "ffn_norm1"), 2)
    let ff = try mul(silu(linear(f, "feed_forward.w1")), linear(f, "feed_forward.w3"))
    return try [residual(y, zNorm(linear(ff, "feed_forward.w2"), "ffn_norm2"), gate(3))]
  }
  func zLast(_ geo: Geometry) throws -> [Node] {
    let x = input("x", [geo.n, 3840], .float32)
    let t = input("t", [1, 256], .float32)
    let prefix = "all_final_layer.2-1."
    let scale = try affine(mul(t, g.sigmoid(with: t, name: nil)), prefix + "adaLN_modulation.1")
    let y = mul(normalized(x, axes: [1], center: true), add(scale, scalar(1)))
    let patches = try affine(y, prefix + "linear")
    return [
      cast(shape(perm(shape(patches, [geo.h, geo.w, 2, 2, 16]), [4, 0, 2, 1, 3]), geo.frame))
    ]
  }
}

func zPhases(_ geo: Geometry, _ length: Int) -> ([Float], [Float]) {
  let m = aligned(geo.n)
  let l = aligned(length)
  let frequencies = [16, 24, 24].map { n in (0..<n).map { pow(256.0, -Double($0) / Double(n)) } }
  var c = [Float]()
  var s = [Float]()
  for i in 0..<(m + l) {
    let pos = i >= m ? [i - m + 1, 0, 0] : i < geo.n ? [l + 1, i / geo.w, i % geo.w] : [0, 0, 0]
    for (p, axis) in zip(pos, frequencies) {
      for f in axis {
        let a = Double(p) * f
        c.append(Float(cos(a)))
        s.append(Float(sin(a)))
      }
    }
  }
  return (c, s)
}

extension Pipeline {
  struct ZInput {
    let latent, text: Tensor
    let time: Float
  }
  func zDenoise(
    _ noise: Tensor, _ conditioning: Tensor, _ schedule: Schedule, capture: Bool,
    forced: [Int: ZInput], trajectory: Bool,
    checkpoint: () throws -> Void, completed: (Double?) throws -> Void,
    whileRunning: () throws -> Void
  ) throws -> (Tensor, [String: Tensor]) {
    try stage("denoiser", "transformer") { w in
      let geo = geometry
      let length = conditioning.shape[0]
      guard (1...512).contains(length) else { throw Failure("invalid caption length") }
      let m = aligned(geo.n)
      let l = aligned(length)
      let n = m + l
      let start = try block("zStart", w, "") { try $0.zStart(geo, length) }
      let last = try block("zLast", w, "") { try $0.zLast(geo) }
      let phases = zPhases(geo, length)
      let cs = try [phases.0, phases.1].map { try gpu.tensor([n, 64, 1], .float32, bytes($0)) }
      let t = try gpu.tensor([1, 256], .float32)
      let states = try (0..<2).map { _ in try gpu.tensor([n, 3840], .float32) }
      func view(_ i: Int, _ count: Int, _ offset: Int = 0) throws -> Tensor {
        try Tensor(states[i].buffer, [count, 3840], .float32, offset: offset * 3840 * 4)
      }
      let frame = try gpu.tensor(geo.frame)
      var current = noise
      var outputs = [String: Tensor]()
      func evaluate(_ input: ZInput, _ step: Int?) throws -> Tensor {
        try checkpoint()
        let angles = (0..<128).map { 1000 * input.time * expf(-logf(10000) * Float($0) / 128) }
        let features = try gpu.tensor(
          [1, 256], .float32, bytes(angles.map { cosf($0) } + angles.map { sinf($0) }))
        let raw = try gpu.tensor(geo.frame, wideZ ? .float32 : .bFloat16)
        let next = try gpu.tensor(geo.sample, .float32)
        try submit(whileRunning: { if step == 0 { try whileRunning() } }) { cb in
          if step != nil {
            try gpu.dispatch(cb, "narrow", [current, frame], [0], count: frame.count)
          }
          try start.encode(
            cb, ["features": features, "latent": input.latent, "text": input.text],
            [view(0, m), view(0, l, m), t], weight: w.get)
          for (name, count, offset, layers) in [
            ("context_refiner", l, m, 2), ("noise_refiner", m, 0, 2), ("layers", n, 0, 30),
          ] {
            let layer = try block(name, w, name + ".0.") {
              try $0.zLayer(count, name != "context_refiner")
            }
            var args = try [
              "cos": Tensor(cs[0].buffer, [count, 64, 1], .float32, offset: offset * 256),
              "sin": Tensor(cs[1].buffer, [count, 64, 1], .float32, offset: offset * 256),
            ]
            if name != "context_refiner" { args["t"] = t }
            for i in 0..<layers {
              args["x"] = try view(i % 2, count, offset)
              try layer.encode(cb, args, [view(1 - i % 2, count, offset)]) {
                try w.get(name + ".\(i)." + $0)
              }
            }
          }
          try last.encode(cb, ["x": view(0, geo.n), "t": t], [raw], weight: w.get)
          if let i = step {
            try gpu.dispatch(
              cb, "zStep", [current, raw, next],
              [(schedule.sigmas[i + 1] - schedule.sigmas[i]).bitPattern], count: next.count)
          }
        }
        if let i = step {
          current = next
          #if Diagnostics
            observeStep?(i, raw, next)
          #endif
          #if Profiling
            try completed(lastDeviceMS)
          #else
            try completed(nil)
          #endif
        }
        return raw
      }
      for i in schedule.times.indices {
        let suffix = String(format: "_%02d", i)
        if let input = forced[i] { outputs["teacher.denoiser" + suffix] = try evaluate(input, nil) }
        // P8 skips the zero interval. The fixed-input teacher still evaluates it.
        if trajectory && i < schedule.times.count - 1 {
          let raw = try evaluate(
            ZInput(latent: frame, text: conditioning, time: (1000 - schedule.times[i]) / 1000), i)
          if capture {
            outputs["denoiser" + suffix] = raw
            outputs["scheduler" + suffix] = current
          }
        }
      }
      if capture { outputs[String(format: "scheduler_%02d", schedule.times.count - 1)] = current }
      return (current, outputs)
    }
  }
}
