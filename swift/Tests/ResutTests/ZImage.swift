import Foundation
import MetalPerformanceShadersGraph
import Testing

import struct ResutEngine.Catalog

@testable import ResutModels

private final class ZGraphCheck: Graph {
  override func rotate(_ x: Node, _ n: Int, _ heads: Int) -> Node {
    #expect(x.dataType == .float32)
    let y = super.rotate(x, n, heads)
    #expect(y.dataType == .bFloat16)
    return y
  }
}

@Test func zImageGraphs() throws {
  let catalog = try Catalog(.z)
  let geo = try Geometry(304, 432)
  #expect(catalog.roles.count == 7)
  #expect(!catalog.used("text_encoder/model-00003-of-00003.safetensors"))
  func graph(_ prefix: String) -> Graph {
    var shapes = [String: [Int]]()
    for file in catalog.roles.values {
      for (k, v) in file where k.hasPrefix(prefix) && catalog.active.contains(k) {
        shapes[String(k.dropFirst(prefix.count))] = v.shape
      }
    }
    return ZGraphCheck(shapes)
  }
  let start = graph("")
  let outputs = try start.zStart(geo, 23)
  #expect(outputs.map { $0.shape?.map(\.intValue) } == [[544, 3840], [32, 3840], [1, 256]])
  #expect(outputs.allSatisfy { $0.dataType == .float32 })
  #expect(start.feeds["cap_pad_token"]?.dataType == .bFloat16)
  for (name, n) in [("context_refiner", 32), ("noise_refiner", 544), ("layers", 576)] {
    let layer = graph(name + ".0.")
    let state = try layer.zLayer(n, name != "context_refiner")
    #expect(state.first?.shape?.map(\.intValue) == [n, 3840])
    #expect(state.first?.dataType == .float32)
  }
  let final = try graph("").zLast(geo)
  #expect(final.first?.shape?.map(\.intValue) == geo.frame)
  #expect(final.first?.dataType == .bFloat16)
}

@Test func zImageSchedule() throws {
  let fixture = try Fixtures.load("z-image-turbo")
  #expect(Set(fixture.teacher_forced.keys) == Coverage.zTeacher)
  let bars = try Bars("z-image-turbo")
  #expect(bars.values.count == 43)
  for f in fixture.cases.values {
    let geo = try Geometry(f.inputs.width, f.inputs.height)
    let schedule = try Schedule(geo, f.steps, z: true)
    #expect(schedule.sigmas.suffix(2) == [0, 0])
    for (key, row) in try f.exact(nil) { #expect(digest(row.0) == f.stages[key]?.sha256) }
    let (c, s) = zPhases(geo, 23)
    #expect(c.count == (geo.n + 32) * 64)
    #expect(c[0] == Float(cos(33.0)))
    let angle = Float(33 * pow(256.0, -1.0 / 16))
    #expect(c[1] == cosf(angle) && s[1] == sinf(angle))
    #expect(s[geo.n * 64] == Float(sin(1.0)))
  }
}
