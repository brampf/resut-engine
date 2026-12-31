import Foundation
import ResutContracts
import Testing

@testable import ResutEngine

@Test func qwenWarmBindingTransition() throws {
  let profile = try ModelProfile.image(true, counter: { _ in { _ in 0 } }) { _ in
    throw Failure("unexpected load")
  }
  let slot = try Slot(profile)
  let choose = try #require(profile.bindings)
  let budget = 36 << 30
  let prompt = 32 * (768 << 10)
  var request = try Wire.decode(
    GenerationRequest.self, Data(contentsOf: URL(fileURLWithPath: "tests/fixtures/g5c/pear.json")))
  func dispatch(_ side: Int) throws -> Plan {
    request.width = side
    request.height = side
    let solo = try slot.plan(side, side, budget, .mappedOriginal, prompt)
    let placement = try solo.placement(
      other: 0, protected: 0, limit: 24 << 30, current: slot.residentBytes)
    let plan = choose(request, prompt, placement, budget, 24 << 30)
    slot.reserve(plan, staged: solo.resident_bytes)
    return plan
  }
  let first = try dispatch(512)
  #expect(first.bindings == .both)
  let second = try dispatch(1024)
  #expect(second.bindings == .staged)
  #expect(second.peak_bytes == first.resident_bytes)
  #expect(second.headroom_bytes == budget - first.resident_bytes)
  #expect(slot.releaseCharge() == first.resident_bytes - second.resident_bytes)
  #expect(try dispatch(1024).peak_bytes < second.peak_bytes)
}
