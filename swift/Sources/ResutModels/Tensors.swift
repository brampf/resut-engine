import Foundation
import MetalPerformanceShadersGraph
import ResutEngine
import ResutMetal

import struct ResutContracts.BundleSpec

struct Snapshot {
  let catalog: Catalog
  var z: Bool { catalog.bundle == .z }
  let asset: (String, AllocateWeights?) throws -> IsolatedFile
  let converted: Bool
  var active: Set<String> { catalog.active }
  var roles: [String: [String: Spec]] { catalog.roles }
  static let manifest = "crates/model-store/src/flux-assets.json"
  init(
    _ url: URL, receipts location: URL = URL(fileURLWithPath: "build/swift-receipts"),
    bundle: BundleSpec? = nil
  ) throws {
    converted = false
    catalog = try Catalog(
      bundle ?? BundleSpec.all.first { $0.pin == url.resolvingSymlinksInPath().lastPathComponent }
        ?? .klein)
    let source = try VerifiedSnapshot(url, receipts: location, catalog: catalog)
    asset = { try source.isolate($0, allocate: $1) }
  }
  init(_ files: ModelFiles) {
    catalog = files.catalog
    asset = files.isolate
    converted = files.converted
  }
  func tokenizer() throws -> Tokenizer {
    let file = try asset(catalog.bundle.tokenizer, nil)
    return try Tokenizer(data: file.read(0, file.size), thinking: z)
  }
  func files(_ component: String, allocate: AllocateWeights? = nil) throws -> [SafeFile] {
    try roles.keys.sorted().filter { $0.hasPrefix(component + "/") && catalog.used($0) }.map {
      path in
      try SafeFile(
        asset(path, allocate),
        expected: converted
          ? roles[path]?.filter { active.contains($0.key) }.mapValues {
            catalog.projected(path, $0)
          } : roles[path])
    }
  }
}
// Source and destination stay alive through the copy. Lanes write disjoint
// ranges, and inference waits for the entire group before binding any view.
private struct CastRange: @unchecked Sendable {
  let src, dst: Tensor
  func convert(_ first: Int, _ end: Int) {
    let a = src.pointer.assumingMemoryBound(to: Float.self)
    let b = dst.pointer.assumingMemoryBound(to: UInt16.self)
    for i in first..<end {
      b[i] = bf(a[i])
    }
  }
}
struct Weights {
  private let ready = DispatchGroup()
  func wait() { ready.wait() }
  var tensors = [String: Tensor]()
  var mapped = 0
  init(_ runtime: Runtime, _ snapshot: Snapshot, _ component: String, _ readAhead: ReadAhead) throws
  {

    let files = try snapshot.files(component, allocate: { MetalStorage(try runtime.buffer($0)) })
    let needsCast =
      snapshot.catalog.bundle.castComponent == component && !snapshot.converted
    let owned =
      try needsCast
      ? runtime.buffer(
        files.reduce(0) { sum, file in
          sum
            + file.entries.filter { snapshot.active.contains($0.key) }.values.reduce(0) {
              $0 + $1.length / 2
            }
        }) : nil
    var offset = 0
    var work = [CastRange]()
    for file in files {
      let active = file.entries.filter { snapshot.active.contains($0.key) }
      let ranges = active.values.map { $0.offset..<($0.offset + $0.length) }
      let buffer = try file.file.buffer(
        runtime, readAhead: needsCast ? nil : readAhead, ranges: ranges)
      if active.isEmpty { continue }
      if let out = owned {
        for (name, e) in active {
          let src = try Tensor(buffer, e.spec.shape, .float32, offset: e.offset)
          let dst = try Tensor(out, e.spec.shape, offset: offset)
          work.append(CastRange(src: src, dst: dst))
          tensors[name] = dst
          offset += dst.length
        }
        continue
      }
      if component != "vae" && file.file.clone != nil {
        mapped += file.size
      }
      for (name, e) in active {
        guard e.spec.dtype == "BF16" || e.spec.dtype == "F32" else {
          throw Failure("unsupported active coefficient")
        }
        if component == "vae" {
          let dst = try runtime.tensor(e.spec.shape, e.spec.dtype == "F32" ? .float32 : .bFloat16)
          memcpy(dst.pointer, buffer.contents().advanced(by: e.offset), e.length)
          tensors[name] = dst
        } else {
          guard e.offset % 4 == 0 else { throw Failure("unexpected weight alignment \(name)") }
          tensors[name] = try Tensor(
            buffer, e.spec.shape, e.spec.dtype == "F32" ? .float32 : .bFloat16, offset: e.offset)
        }
      }
    }
    if !work.isEmpty {
      let ranges = work
      let chunk = 1 << 20
      for lane in 0..<4 {
        DispatchQueue.global(qos: .userInitiated).async(group: ready) {
          for r in ranges {
            for i in stride(from: lane * chunk, to: r.src.count, by: 4 * chunk) {
              r.convert(i, min(r.src.count, i + chunk))
            }
          }
        }
      }
    }
  }
  func get(_ key: String) throws -> Tensor {
    guard let t = tensors[key] else { throw Failure("missing weight \(key)") }
    return t
  }
}
