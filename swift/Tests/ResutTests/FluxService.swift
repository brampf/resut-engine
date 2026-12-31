import Foundation
import ResutContracts
import Testing

@testable import ResutEngine
@testable import ResutModels

// Keep the POSIX spelling for the service. Foundation can turn /private/var back into /var.
private func serviceImageRoot(_ parent: URL) throws -> String {
  let path = try #require(realpath(parent.path, nil))
  defer { free(path) }
  return String(cString: path) + "/" + UUID().uuidString
}

@Test func fluxServiceTemporaryRoot() throws {
  let fm = FileManager.default
  let parent = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  try fm.createDirectory(at: parent, withIntermediateDirectories: false)
  defer { try? fm.removeItem(at: parent) }
  let alias = parent.appendingPathComponent("alias")
  try fm.createSymbolicLink(atPath: alias.path, withDestinationPath: ".")
  let root = try serviceImageRoot(alias)
  _ = try History(root + "/data")
  #expect(fm.fileExists(atPath: root + "/data/objects"))
}

// The service reads only the pinned snapshot. Its store, receipts and history are temporary.
@Test(.enabled(if: ProcessInfo.processInfo.environment["RESUT_GPU_TESTS"] == "1"
  && ProcessInfo.processInfo.environment["RESUT_SNAPSHOT"]?.hasSuffix(BundleSpec.fluxThree.pin) == true))
func fluxServiceImage() throws {
  let b = BundleSpec.fluxThree
  let snapshot = URL(fileURLWithPath: try #require(ProcessInfo.processInfo.environment["RESUT_SNAPSHOT"]))
  let hub = snapshot.deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
  try #require(snapshot.path == hub.path + "/" + b.repository + "/snapshots/" + b.pin)
  let root = try #require(ProcessInfo.processInfo.environment["RESUT_REFERENCE"])
  let ref = try fluxReferences(URL(fileURLWithPath: root), "pear")
  let expected = try floats(ref.data("final_image", witness: true), "F32")
  let dir = try serviceImageRoot(FileManager.default.temporaryDirectory)
  defer { try? FileManager.default.removeItem(atPath: dir) }
  let env = ["RESUT_DATA_ROOT": dir + "/data", "RESUT_RUNTIME_ROOT": dir + "/run",
    "HF_HUB_CACHE": hub.path]
  struct Example: Decodable { let instance: Capabilities }
  let data = try Data(contentsOf: URL(fileURLWithPath: "schemas/fixtures/capabilities.json"))
  let first = try #require((JSONSerialization.jsonObject(with: data) as? [Any])?.first)
  let caps = try JSONDecoder().decode(Example.self, from: JSONSerialization.data(withJSONObject: first)).instance
  let service = try Service(ServiceConfig(env, caps), dir + "/data", profiles: [
    .fluxThree(counter: ImageGenerator.fluxCounter) { ImageGenerator($0) }
  ])
  let done = DispatchSemaphore(value: 0)
  Thread.detachNewThread { service.worker(); done.signal() }
  defer {
    service.shutdown()
    #expect(done.wait(timeout: .now() + 10) == .success)
  }
  var request = try GenerationRequest.read(URL(fileURLWithPath: "tests/fixtures/g5c/pear.json").path)
  request.model = b.model
  request.revision = b.pin
  request.parameters.steps = nil
  request.parameters.guidance = nil
  request.parameters.scheduler = nil
  var command = Command(.generate)
  command.request = request
  command.delivery = .events
  var events = [ResutContracts.Event]()
  try service.execute(command) { response in
    let reply = try Wire.decode(IpcResponse.self, Wire.encode(response)).reply
    if let event = reply.event { events.append(event.event) }
  }
  let outcome = try #require(events.last?.result?.outcome)
  try #require(outcome.state == .succeeded, "\(String(describing: outcome.error))")
  #expect(events.filter { $0.stage == "denoiser" }.compactMap { $0.progress?.completed } == Array(0...16))
  #expect(outcome.effective_settings?.steps == 16)
  #expect(outcome.effective_settings?.optimizations[EffectiveSettings.accelerated] == true)
  let image = try #require(outcome.outputs?.first)
  #expect(image.image?.width == 256 && image.image?.height == 256)
  #expect(image.media_type == "image/png" && image.size_bytes > 0)
  let png = try RGB(URL(fileURLWithPath: dir + "/data/objects/" + image.id + ".png"))
  try #require(expected.count == png.data.count)
  var square = 0.0
  for (byte, value) in zip(png.data, expected) {
    let delta = Double(byte) / 255 - Double(value)
    square += delta * delta
  }
  // Independent smoke bound, including PNG quantization. Qualification uses the full tensor.
  #expect(sqrt(square / Double(expected.count)) < 0.01)
  #expect(service.capabilities().models.first?.state == .resident)
}
