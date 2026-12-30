import MetalPerformanceShadersGraph
import ResutMetal

// Both paths encode into the enclosing stage command buffer. The split path
// allocates its scratch once, outside the layer and diffusion step loops.
extension Pipeline {
  typealias Layer = (MPSCommandBuffer, [String: Tensor], Tensor, String) throws -> Void

  func jointLayer(_ w: Weights, _ n: Int) throws -> Layer {
    let prefix = "single_transformer_blocks.0.attn."
    if !precision.contains(.mpp) {
      let b = try block("joint", w, prefix) { try $0.joint(n) }
      return { cb, args, dst, key in try b.encode(cb, args, [dst]) { try w.get(key + $0) } }
    }
    let shape = [n, 3072]
    let before = try block("modulate", w, prefix) { g in
      [g.modulate(g.input("x", shape, g.precision.stream), 12)]
    }
    let middle = try block("features", w, prefix) { g in
      [try g.jointFeatures(g.input("z", [n, 27648]), n)]
    }
    let after = try block("gate", w, prefix) { g in
      [
        g.residual(
          g.input("x", shape, g.precision.stream), g.input("update", shape), g.modulation(14))
      ]
    }
    let tmp = try gpu.tensor(shape)
    let z = try gpu.tensor([n, 27648])
    let f = try gpu.tensor([n, 12288])
    return { [gpu] cb, args, dst, key in
      func weight(_ name: String) throws -> Tensor { try w.get(key + name) }
      try before.encode(cb, args, [tmp], weight: weight)
      try gpu.linear(cb, tmp, weight("to_qkv_mlp_proj.weight"), z)
      var feeds = args
      feeds["z"] = z
      try middle.encode(cb, feeds, [f], weight: weight)
      try gpu.linear(cb, f, weight("to_out.weight"), tmp)
      feeds["update"] = tmp
      try after.encode(cb, feeds, [dst], weight: weight)
    }
  }

  func textLayer(_ w: Weights) throws -> Layer {
    let prefix = "model.layers.0."
    if !precision.contains(.mpp) {
      let b = try block("qwen", w, prefix) { try $0.qwen() }
      return { cb, args, dst, key in try b.encode(cb, args, [dst]) { try w.get(key + $0) } }
    }
    let shape = [512, 2560]
    let mlp = [512, 9728]
    let norm = try block("textNorm", w, prefix) { g in
      [try g.rms(g.input("x", shape, g.precision.stream), "input_layernorm")]
    }
    let attention = try block("textAttention", w, prefix) { [try $0.qwenAttention(nil)] }
    let post = try block("textPost", w, prefix) { g in
      let y = g.residual(g.input("x", shape, g.precision.stream), g.input("update", shape))
      return [y, try g.rms(y, "post_attention_layernorm")]
    }
    let activation = try block("textActivation", w, prefix) { g in
      [g.mul(g.silu(g.input("gate", mlp)), g.input("up", mlp))]
    }
    let residual = try block("textResidual", w, prefix) { g in
      [g.residual(g.input("y", shape, g.precision.stream), g.input("update", shape))]
    }
    let tmp = try gpu.tensor(shape)
    let y = try gpu.tensor(shape, precision.stream)
    let update = try gpu.tensor(shape)
    let q = try gpu.tensor([512, 4096])
    let k = try gpu.tensor([512, 1024])
    let v = try gpu.tensor(k.shape)
    let context = try gpu.tensor(q.shape)
    let gate = try gpu.tensor(mlp)
    let up = try gpu.tensor(mlp)
    let ff = try gpu.tensor(mlp)
    return { [gpu] cb, args, dst, key in
      func weight(_ name: String) throws -> Tensor { try w.get(key + name) }
      try norm.encode(cb, args, [tmp], weight: weight)
      var feeds = args
      for (name, t) in [("q", q), ("k", k), ("v", v)] {
        try gpu.linear(cb, tmp, weight("self_attn." + name + "_proj.weight"), t)
        feeds[name] = t
      }
      try attention.encode(cb, feeds, [context], weight: weight)
      try gpu.linear(cb, context, weight("self_attn.o_proj.weight"), update)
      feeds["update"] = update
      try post.encode(cb, feeds, [y, tmp], weight: weight)
      try gpu.linear(cb, tmp, weight("mlp.gate_proj.weight"), gate)
      try gpu.linear(cb, tmp, weight("mlp.up_proj.weight"), up)
      try activation.encode(cb, ["gate": gate, "up": up], [ff], weight: weight)
      try gpu.linear(cb, ff, weight("mlp.down_proj.weight"), update)
      try residual.encode(cb, ["y": y, "update": update], [dst], weight: weight)
    }
  }
}
