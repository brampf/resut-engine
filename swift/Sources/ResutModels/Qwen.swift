import Foundation
import MetalPerformanceShadersGraph
import ResutMetal

import struct ResutContracts.StructuredError
import struct ResutEngine.QwenMemory

extension Tokens {
  func retained() throws -> Int {
    let n = ids.count - 14
    guard (1...8191).contains(n) else {
      throw StructuredError(
        .invalid_input, "prompt has \(n) retained tokens, maximum is 8191", field: "/prompt")
    }
    if let id = ids.dropFirst(14).first(where: { $0 == 151655 || $0 == 151656 }) {
      throw StructuredError(
        .invalid_input, "image and video placeholders are unsupported (token \(id))",
        field: "/prompt")
    }
    return n
  }
}
extension ImageGenerator {
  package static func counter(_ data: Data) throws -> @Sendable (String) throws -> Int {
    let tokenizer = try Tokenizer(data: data, qwen: true)
    return { try tokenizer.encode($0).retained() * (768 << 10) }
  }
}
extension Geometry {
  func joint(_ t: Int) -> [Int64] {
    var p = [Int64]()
    for i in 0..<t { p += Array(repeating: Int64(i), count: 3) }
    for i in 0..<n { p += [Int64(t), Int64(i / w - h / 2), Int64(i % w - w / 2)] }
    return p
  }
  // MT19937 in channel-major groups of 16. Qwen uses low octets and BF16
  // Box-Muller, FLUX 3 uses low 24 bits and rounds only the FP32 draws.
  func qNoise(_ seed: UInt64, flux3: Bool = false) -> [UInt16] {
    let channels = flux3 ? 128 : 64
    var state = [UInt32(truncatingIfNeeded: seed)]
    for i in 1..<624 {
      let x = state[i - 1]
      state.append(1_812_433_253 &* (x ^ (x >> 30)) &+ UInt32(i))
    }
    var i = 0
    func uniform() -> Float {
      let j = (i + 1) % 624
      let p = (state[i] & 0x8000_0000) | (state[j] & 0x7fff_ffff)
      var x = state[(i + 397) % 624] ^ (p >> 1) ^ (p & 1 == 0 ? 0 : 0x9908_b0df)
      state[i] = x
      i = j
      x ^= x >> 11
      x ^= (x << 7) & 0x9d2c_5680
      x ^= (x << 15) & 0xefc6_0000
      x ^= x >> 18
      return flux3 ? Float(x & 0x00ff_ffff) / 16_777_216 : Float(x & 255) / 256
    }
    var out = [UInt16](repeating: 0, count: n * channels)
    for k in stride(from: 0, to: out.count, by: 16) {
      let u = (0..<16).map { _ in uniform() }
      for j in 0..<8 {
        if flux3 {
          let r = sqrt(-2 * logf(1 - u[j]))
          let a = Double(Float(2 * Double.pi * Double(u[j + 8])))
          for (index, v) in [(k + j, cos(a)), (k + j + 8, sin(a))] {
            out[index % n * channels + index / n] = bf(r * Float(v))
          }
          continue
        }
        let r = rounded(sqrt(-2 * rounded(logf(1 - u[j]))))
        let a = Double(rounded(Float(2 * Double.pi * Double(u[j + 8]))))
        for (index, v) in [(k + j, cos(a)), (k + j + 8, sin(a))] {
          out[index % n * 64 + index / n] = bf(r * rounded(Float(v)) + 0)
        }
      }
    }
    return out
  }
}

extension Graph {
  func qConditioning(_ n: Int) -> Node {
    cast(slice(input("last", [n, 4096], .float32), 0, 14, n - 14))
  }
  func qStart(_ n: Int, _ text: Bool, _ captionType: MPSDataType) throws -> [Node] {
    let x = input("x", [n, text ? 4096 : 64], text ? captionType : .float32)
    let key = "time_text_embed.timestep_embedder."
    func embed(_ v: Node, _ name: String) throws -> Node {
      let y = try project32(v, key + name)
      return mul(y, g.sigmoid(with: y, name: nil))
    }
    let h = try embed(input("time", [1, 256], .float32), "linear_1")
    let t = try embed(h, "linear_2")
    let mods = try shape(project32(t, "modulation.1"), [4, 4096])
    if !text {
      return try [project32(x, "img_in"), mods, project32(t, "norm_out.linear")]
    }
    let gain = try add(scalar(1), cast(weight("txt_in.text_norm.weight"), .float32))
    let norm = mul(normalized(x, axes: [1], center: false), gain)
    let a = try project32(norm, "txt_in.in_layer")
    let cube = mul(mul(a, a), a)
    let u = mul(scalar(sqrt(2 / Double.pi)), add(a, mul(scalar(0.044715), cube)))
    let gelu = mul(mul(scalar(0.5), a), add(scalar(1), g.tanh(with: u, name: nil)))
    return try [project32(gelu, "txt_in.out_layer"), mods]
  }
  func qBlock(_ n: Int, _ prefix: Int) throws -> [Node] {
    let x = input("x", [n, 4096], .float32)
    let mods = input("mods", [4, 4096], .float32)
    func scaled(_ a: Node, _ i: Int) -> Node {
      let norm = normalized(a, axes: [1], center: true)
      let gain = add(scalar(1), slice(mods, 0, i, 1))
      return cast(mul(norm, gain))
    }
    func gate(_ i: Int) -> Node { g.tanh(with: slice(mods, 0, i, 1), name: nil) }
    let a = scaled(x, 0)
    func projection(_ key: String) throws -> Node {
      let p = try heads(linear(a, "attn.to_" + key), n, 32)
      if key == "v" { return p }
      let wide = try mul(
        normalized(p, axes: [-1], center: false),
        cast(weight("attn.norm_" + key + ".weight"), .float32))
      return rotate(wide, n, 32)
    }
    let q = try projection("q")
    let k = try projection("k")
    let v = try projection("v")
    func join(_ name: String, _ a: Node) -> Node {
      prefix == 0 ? a : cat([input(name, [1, 32, prefix, 128], a.dataType), a], 2)
    }
    let mask = prefix == 0 ? input("mask", [1, 1, n, n]) : nil
    let context = attend(q, join("k", k), join("v", v), n, 32, mask: mask)
    let y = try residual(x, linear(context, "attn.to_out.0"), gate(1))
    let f = scaled(y, 2)
    let gateInput = try cast(linear(f, "img_mlp.gate_layer"), .float32)
    let value = try cast(linear(f, "img_mlp.proj"), .float32)
    let product = cast(mul(mul(gateInput, g.sigmoid(with: gateInput, name: nil)), value))
    let output = try residual(y, linear(product, "img_mlp.out"), gate(3))
    return prefix == 0 ? [output, k, v] : [output]
  }
  func qHead(_ n: Int) throws -> [Node] {
    let x = normalized(input("x", [n, 4096], .float32), axes: [1], center: true)
    let y = mul(x, add(scalar(1), input("scale", [1, 4096], .float32)))
    return try [project32(y, "proj_out")]
  }
}

extension Pipeline {
  func qDenoise(
    _ noise: Tensor, _ conditioning: Tensor, _ schedule: Schedule, _ capture: Bool,
    _ forced: [Int: Prediction], _ trajectory: Bool, _ checkpoint: () throws -> Void,
    _ completed: (Double?) throws -> Void, _ whileRunning: () throws -> Void
  ) throws -> (Tensor, [String: Tensor]) {
    try stage("denoiser", "transformer") { w in
      let t = conditioning.shape[0]
      let n = geometry.n
      let dtype: MPSDataType = qWide ? .float32 : .bFloat16
      let positions = geometry.joint(t)
      var cache = [[Tensor]]()
      var outputs = [String: Tensor]()
      for _ in 0..<32 {
        cache.append(
          try [gpu.tensor([1, 32, t, 128], dtype), gpu.tensor([1, 32, t, 128], dtype)])
      }
      let scale = try gpu.tensor([1, 4096], .float32)
      let head = try block("qHead", w, "") { try $0.qHead(n) }
      func stream(_ text: Bool) throws -> (Tensor, Float, Tensor?, () throws -> Void, () throws -> Void) throws -> Void
      {
        let count = text ? t : n
        let key = text ? "prefix" : "image"
        let start = try block(key + "Start", w, "") {
          try $0.qStart(count, text, conditioning.type)
        }
        let layer = try block(key, w, "transformer_blocks.0.") {
          try $0.qBlock(count, text ? 0 : t)
        }
        var c = [Float]()
        var s = [Float]()
        let axes = [8, 28, 28].map { d in (0..<d).map { powf(10000, -Float($0) / Float(d)) } }
        for i in 0..<count {
          for axis in 0..<3 {
            let p = Float(positions[(i + (text ? 0 : t)) * 3 + axis])
            for f in axes[axis] {
              c.append(cosf(p * f))
              s.append(sinf(p * f))
            }
          }
        }
        let stateBytes = count * 4096 * 4
        let arena = try gpu.buffer(
          !text && trajectory
            ? QwenMemory(geometry.width, geometry.height).arena : 2 * stateBytes)
        if !text && trajectory { qScratch = arena }
        let pair = try [
          Tensor(arena, [count, 4096], .float32),
          Tensor(arena, [count, 4096], .float32, offset: stateBytes),
        ]
        let mods = try gpu.tensor([4, 4096], .float32)
        var args = try [
          "cos": gpu.tensor([count, 64, 1], .float32, bytes(c)),
          "sin": gpu.tensor([count, 64, 1], .float32, bytes(s)), "mods": mods,
        ]
        if text {
          let mask = (0..<t * t).map { $0 % t <= $0 / t ? Float(0) : -Float.infinity }
          args["mask"] = try gpu.tensor(
            [1, 1, t, t], dtype, qWide ? bytes(mask) : bytes(mask.map(bf)))
        }
        return { [self] input, time, out, check, prepare in
          let a = (0..<128).map { 1000 * time * expf(-logf(10000) * Float($0) / 128) }
          let values = a.map(cosf) + a.map(sinf)
          let features = try gpu.tensor([1, 256], .float32, bytes(values))
          var state = pair[0]
          try groups(32, checkpoint: check, whileRunning: prepare) { cb, i in
            if i == 0 {
              try start.encode(
                cb, ["time": features, "x": input], [pair[0], mods] + (text ? [] : [scale]),
                weight: w.get)
            }
            args["x"] = state
            state = pair[1 - i % 2]
            if !text {
              args["k"] = cache[i][0]
              args["v"] = cache[i][1]
            }
            try layer.encode(cb, args, [state] + (text ? cache[i] : [])) {
              try w.get("transformer_blocks.\(i)." + $0)
            }
            if i == 31, let out {
              try head.encode(cb, ["x": state, "scale": scale], [out], weight: w.get)
            }
          }
        }
      }
      let prefix = try stream(true)
      let image = try stream(false)
      finishReadAhead("denoiser")
      try checkpoint()
      try prefix(conditioning, 0, nil, checkpoint, {})
      func promote(_ t: Tensor) throws -> Tensor {
        if t.type == .float32 { return t }
        return try gpu.tensor(t.shape, .float32, bytes(floats(t.data(), "BF16")))
      }
      var x = try promote(noise)
      for i in schedule.times.indices where trajectory || forced[i] != nil {
        try checkpoint()
        let suffix = String(format: "%02d", i)
        if let f = forced[i] {
          let v = try gpu.tensor([n, 64], .float32)
          try image(promote(f.latent), wide(f.time), v, checkpoint, {})
          outputs["teacher_" + suffix] = v
        }
        if !trajectory { continue }
        let v = try gpu.tensor([n, 64], .float32)
        let next = try gpu.tensor([n, 64], .float32)
        try image(x, schedule.qTime(i), v, checkpoint) {
          if i == 0 { try whileRunning() }
        }
        #if Profiling
          let imageMS = lastDeviceMS
        #endif
        try submit {
          try gpu.dispatch(
            $0, "euler32", [x, v, next],
            [(schedule.sigmas[i + 1] - schedule.sigmas[i]).bitPattern], count: v.count)
        }
        if capture {
          outputs["denoiser_" + suffix] = v
          outputs["scheduler_" + suffix] = next
        }
        #if Diagnostics
          observeStep?(i, v, next)
        #endif
        x = next
        #if Profiling
          try completed(imageMS.flatMap { a in lastDeviceMS.map { a + $0 } })
        #else
          try completed(nil)
        #endif
      }
      return (x, outputs)
    }
  }
}
