import Foundation
import ResutMetal
import struct ResutContracts.BundleSpec

struct QFixture: Decodable {
  struct Input: Decodable { let prompt: String, width, height: Int, seed: UInt64 }
  let inputs: Input, initial_noise_sha256, joint_positions_sha256: String
  let token_ids, position_ids, attention_mask: [Int64], retained: Int
  let sigmas, timesteps, model_times_bf16: [Float]
  func check(_ geo: Geometry, _ schedule: Schedule, _ tokens: Tokens) throws {
    let checks = [
      "sigmas": sigmas == schedule.sigmas, "timesteps": timesteps == schedule.times,
      "fp32_times": timesteps.map { Float(Double($0) / 1000).bitPattern }
        == schedule.times.indices.map { schedule.qTime($0).bitPattern },
      "times": model_times_bf16 == schedule.times.indices.map { wide(schedule.modelTime($0)) },
      "positions": position_ids == tokens.ids.indices.map(Int64.init),
      "token_ids": token_ids == tokens.ids, "mask": attention_mask == tokens.mask,
      "retained": try retained == tokens.retained(),
      "joint": digest(bytes(geo.joint(retained))) == joint_positions_sha256,
      "noise": digest(bytes(geo.qNoise(inputs.seed))) == initial_noise_sha256,
    ]
    let bad = checks.filter { !$0.value }.keys.sorted()
    guard bad.isEmpty else { throw Failure("Qwen exact mismatch: " + bad.joined(separator: ",")) }
  }
}
struct QFixtures: Decodable { let cases: [String: QFixture] }

func qReferences(_ bundle: BundleSpec, _ root: URL, _ name: String) throws -> References {
  let model = bundle.pipeline
  let turbo = bundle.steps == 8
  let dir = root.appendingPathComponent(model)
  let data = try Data(contentsOf: dir.appendingPathComponent("fixtures.json"))
  guard
    digest(data)
      == (turbo
        ? "951253bd0d79bf45bc3310836ee06e136aaaa78c280ae61e7ab15f6a1a7e5360"
        : "7baff73409d10b75aa8f024e18fca4d8e7017e3ddb9b2444e7e99bc6e1ef82ea"),
    let f = try JSONDecoder().decode(Fixtures.self, from: data).cases[name], f.steps == bundle.steps
  else { throw Failure("invalid Qwen fixture") }
  return try References(
    dir, f,
    qManifest: turbo
      ? "92bffa2e6117df9a6538494624a3fe600516a96237c26f9f6ff96bfd057b9730"
      : "f28c2904fc50f6954dc38f8d54ccc49b024fd9c26b74d96028ec00b66ed70614")
}

func qExact(
  _ snapshot: Snapshot, _ ref: References, _ name: String, _ selected: [Int], report: Bool
) throws {
  let bundle = snapshot.catalog.bundle
  let model = bundle.pipeline
  let cases = try JSONDecoder().decode(
    QFixtures.self,
    from: ref.varietyData ?? Data(contentsOf: fixtureRoot.appendingPathComponent(model + "-inputs.json")))
  guard let item = cases.cases[name] else { throw Failure("unknown Qwen case") }
  let g = try Geometry(item.inputs.width, item.inputs.height)
  let schedule = try Schedule(g, bundle.steps, qwen: true)
  let tokens = try snapshot.tokenizer().encode(item.inputs.prompt)
  try item.check(g, schedule, tokens)
  let t = item.retained
  var exact = [
    "token_ids": bytes(tokens.ids), "attention_mask": bytes(tokens.mask),
    "position_ids": bytes(item.position_ids), "initial_noise": bytes(g.qNoise(item.inputs.seed)),
    "joint_positions": bytes(g.joint(t)), "image_shape": bytes([Int64(1), Int64(g.h), Int64(g.w)]),
    "slot_mask": Data(repeating: 0, count: t) + Data(repeating: 1, count: g.n / 4),
    "sigmas": bytes(schedule.sigmas), "timesteps": bytes(schedule.times),
  ]
  for i in selected {
    exact[String(format: "model_time_%02d", i)] = bytes([schedule.modelTime(i)])
    exact[String(format: "scheduler_time_%02d", i)] = bytes([schedule.times[i]])
  }
  for key in exact.keys.sorted() {
    guard try ref.data(key) == exact[key] else { throw Failure("wrong " + key) }
  }
  let times = schedule.times.indices.map { schedule.qTime($0) }
  for i in selected {
    let key = String(format: "model_time_%02d", i)
    guard try ref.data(key, witness: true) == bytes([times[i]]) else {
      throw Failure("wrong FP32 " + key)
    }
  }
  if report {
    try emit(["case": name, "stage": "exact", "checks": exact.count + selected.count, "pass": true])
  }
}
