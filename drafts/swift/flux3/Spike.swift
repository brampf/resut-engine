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
  fileprivate func parts(_ prefix: String) throws -> [String: Double] {
    var times = [String: Double]()
    for (i, op) in work.enumerated() {
      let key =
        i == 0 || i == work.count - 1
        ? "residual"
        : i <= 3 || i == work.count - 5 ? "projections" : i < work.count - 5 ? "sdpa" : "ff"
      times[key, default: 0] += try gpuMilliseconds(gpu.submit { try op($0, prefix) })
    }
    return times
  }
}
@Test(
  .enabled(if: env["RESUT_GPU_TESTS"] == "1" && env["RESUT_TEACHER_MODEL"] == "flux3-image-klein"))
func fluxBlock() throws {
  let name = try #require(env["RESUT_TEACHER_CASE"])
  let mode = try #require(env["RESUT_SWEEP"])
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
    var initLayer = try FluxLayer(arena: FluxArena(gpu), n: 1, mode: FluxMode("fp32", 0))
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

  func evaluate(
    _ x: Tensor, _ mods: [Tensor], _ split: Int, _ coords: [Float], _ prefix: String, _ timed: Bool
  ) throws -> Tensor {
    var exact = try FluxLayer(arena: FluxArena(gpu), n: x.shape[0], mode: FluxMode("strict", 0))
    let ref = try exact.build(w, x, mods, split, coords)
    _ = try exact.run(prefix + "0.")
    if timed {
      let baseline = gpu.device.currentAllocatedSize
      var candidate = try FluxLayer(arena: FluxArena(gpu), n: x.shape[0], mode: FluxMode(mode, 0))
      let y = try candidate.build(w, x, mods, split, coords)
      _ = try candidate.run(prefix + "0.")
      let times = try (0..<3).map { _ in try candidate.run(prefix + "0.") }
      var row = try memory(gpu.device)
      row["candidate_metal_delta_bytes"] = gpu.device.currentAllocatedSize - baseline
      row["gpu_ms"] = times.sorted()[1]
      row["variant"] = mode
      row["case"] = name
      row["layer"] = prefix + "0"
      row["mapped_bytes"] = model.mappedBytes
      row["error"] = try metrics(
        floats(y.data(), "F32"), floats(ref.data(), "F32"), shape: x.shape, axis: 1, floor: 1e-12,
        mean: true)
      row["parts_gpu_ms"] = try candidate.parts(prefix + "0.")
      var errors = [String: Distances]()
      for (key, t) in candidate.observations {
        let expected = try #require(exact.observations[key])
        errors[key] = try metrics(
          floats(t.data(), "F32"), floats(expected.data(), "F32"), shape: t.shape, axis: 1,
          floor: 1e-12, mean: true)
      }
      // Feed the reference projection outputs to isolate SDPA and the output map.
      func restore(_ key: String) throws {
        let a = try #require(candidate.observations[key])
        let b = try #require(exact.observations[key])
        memcpy(a.pointer, b.pointer, a.length)
      }
      for key in ["q", "k", "v"] { try restore(key) }
      let projection = candidate.work.count - 5
      for (key, range) in [("sdpa", 4..<projection), ("attention", projection..<(projection + 1))] {
        _ = try gpu.submit { cb in
          for j in range { try candidate.work[j](cb, prefix + "0.") }
        }
        let a = try #require(candidate.observations[key])
        let b = try #require(exact.observations[key])
        errors[key + "_isolated"] = try metrics(
          floats(a.data(), "F32"), floats(b.data(), "F32"), shape: a.shape, axis: 1, floor: 1e-12,
          mean: true)
        try restore(key)
      }
      row["parts_error"] = errors
      try emit(row)
    }
    if split == 0 {
      for i in 1..<5 {
        memcpy(x.pointer, ref.pointer, x.length)
        _ = try exact.run(prefix + "\(i).")
      }
    }
    return ref
  }
  let image = try start(text: false)
  let text = try start(text: true)
  let ip = try floats(capture("denoiser_input_img_ids"), "F32")
  let tp = try floats(capture("denoiser_input_txt_ids"), "F32")
  let i = try evaluate(image.0, [image.1], 0, ip, "mode_blocks.image.", true)
  let t = try evaluate(text.0, [text.1], 0, tp, "txt_mode_blocks.", false)
  let joint = try gpu.tensor([t.shape[0] + g.n, d], .float32, t.data() + i.data())
  _ = try evaluate(
    joint, [text.2, image.2], t.shape[0], tp + ip, "single_transformer_blocks.", true)
}
