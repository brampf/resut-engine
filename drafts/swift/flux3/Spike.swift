import Foundation
import MetalPerformanceShadersGraph
import ResutMetal
import Testing

@testable import ResutModels

private let env = ProcessInfo.processInfo.environment
private let d = 3072

extension FluxLayer {
  fileprivate func run(_ prefix: String) throws -> Double {
    try gpuMilliseconds(gpu.submit { try encode($0, prefix) })
  }
}
@Test(
  .enabled(if: env["RESUT_GPU_TESTS"] == "1" && env["RESUT_TEACHER_MODEL"] == "flux3-image-klein"))
func fluxBlock() throws {
  let name = try #require(env["RESUT_TEACHER_CASE"])
  let ref = try fluxReferences(URL(fileURLWithPath: #require(env["RESUT_REFERENCE"])), name)
  let sample = try #require(FluxFixtures.load().cases[name])
  let g = try Geometry(sample.inputs.width, sample.inputs.height)
  let snapshot = try Snapshot(URL(fileURLWithPath: #require(env["RESUT_SNAPSHOT"])))
  guard snapshot.catalog.bundle.flux3, g.n == 4096 else {
    throw Failure("expected pinned FLUX 3 and 1024²")
  }
  let model = try ResidentModel(snapshot)
  let gpu = model.gpu
  let w = try model.prepare("transformer")
  model.readAhead.finish()
  let shapes = w.tensors.mapValues(\.shape)
  func capture(_ key: String) throws -> Data { try ref.data(key + "_00", witness: true) }
  func start(text: Bool) throws -> (Tensor, Tensor, Tensor) {
    var initLayer = FluxLayer(arena: FluxArena(gpu), n: 1, mode: .reference)
    let stream = text ? "txt" : "image"
    let a = Graph(shapes)
    var args = [String: Tensor]()
    func embed(_ key: String, _ time: Float) throws -> Node {
      let angles = (0..<128).map { time * 1000 * expf(-logf(10000) * Float($0) / 128) }
      args[key] = try gpu.tensor([1, 256], .float32, bytes(angles.map(cosf) + angles.map(sinf)))
      let v = try a.project32(a.input(key, [1, 256], .float32), key + ".linear_1")
      return try a.project32(a.mul(v, a.g.sigmoid(with: v, name: nil)), key + ".linear_2")
    }
    let times = FluxSchedule().model
    let e = try a.add(
      embed("timestep_embedder", text ? 0 : times[0]), embed("target_timestep_embedder", times[1]))
    let act = a.mul(e, a.g.sigmoid(with: e, name: nil))
    let mods = try ["early", "single"].map {
      try a.project32(act, $0 + "_stream_modulations." + stream + ".linear")
    }
    let shape = text ? [sample.token_ids.count, 20480] : [g.n, 128]
    args["x"] = try gpu.tensor(
      shape, .float32,
      capture(text ? "denoiser_input_encoder_hidden_states" : "denoiser_input_hidden_states"))
    let x = try a.project32(
      a.input("x", shape, .float32), text ? "context_embedder" : "x_embedders.image")
    let out = try [
      gpu.tensor([shape[0], d], .float32), gpu.tensor([1, 3 * d], .float32),
      gpu.tensor([1, 3 * d], .float32),
    ]
    try initLayer.graph(a, args, [x] + mods, out, w)
    _ = try initLayer.run("")
    return (out[0], out[1], out[2])
  }

  func early(_ x: Tensor, _ mod: Tensor, _ positions: [Float], _ prefix: String) throws -> Tensor {
    var layer = FluxLayer(arena: FluxArena(gpu), n: x.shape[0], mode: .reference)
    let out = try layer.build(w, x, [mod], 0, positions)
    for i in 0..<5 {
      _ = try layer.run(prefix + "\(i).")
      memcpy(x.pointer, out.pointer, x.length)
    }
    return out
  }
  let image = try start(text: false)
  let text = try start(text: true)
  let ip = try floats(capture("denoiser_input_img_ids"), "F32")
  let tp = try floats(capture("denoiser_input_txt_ids"), "F32")
  let i = try early(image.0, image.1, ip, "mode_blocks.image.")
  let t = try early(text.0, text.1, tp, "txt_mode_blocks.")
  if env["RESUT_SWEEP"] == "large" {
    return try largeBlock(gpu, w, t, i, [text.2, image.2], tp)
  }
  let n = t.shape[0] + g.n
  let joint = try gpu.tensor([n, d], .float32, t.data() + i.data())
  let mods = [text.2, image.2]
  let coords = tp + ip
  var exact = FluxLayer(arena: FluxArena(gpu), n: n, mode: .reference, dump: true)
  let out = try exact.build(w, joint, mods, t.shape[0], coords)
  let arena = FluxArena(gpu)
  guard try arena.calibrated(.corrected) == .corrected else { throw Failure("strict fallback") }
  let gain = arena.gain
  let before = try arena.probe(3072, "positive", seed: 8128).relative
  let after = try arena.probe(3072, "positive", seed: 8128, gain: gain).relative
  try tuneRow(["gain": gain, "synthetic_before": before, "synthetic_after": after])
  #expect(after * 3 <= before && before > 0)
  for j in 0...27 {
    let prefix = "single_transformer_blocks.\(j)."
    _ = try exact.run(prefix)
    if j == 0 || j == 27 {
      let inputs = try ["rq", "rk", "rv", "z"].map { try exact.arena.tensor($0, [n, d]) }
      for g in [1, gain] {
        arena.gain = g
        var layer = FluxLayer(arena: arena, n: n, mode: .corrected)
        _ = try layer.build(w, joint, mods, t.shape[0], coords)
        try biasReport(layer, exact, inputs, j, prefix, w)
      }
    }
    memcpy(joint.pointer, out.pointer, out.length)
  }
}
