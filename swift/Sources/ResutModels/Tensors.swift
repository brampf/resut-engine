import Foundation
import MetalPerformanceShadersGraph
import ResutEngine
import ResutMetal

import struct ResutContracts.BundleSpec

struct Snapshot {
  let catalog: Catalog
  var z: Bool { catalog.bundle == .z }
  var narrow = false
  let asset: (String, AllocateWeights?) throws -> IsolatedFile
  let converted: Bool
  var active: Set<String> { catalog.active }
  var roles: [String: [String: Spec]] { catalog.roles }
  static let manifest = "crates/model-store/src/flux-assets.json"
  init(
    _ url: URL, receipts location: URL = URL(fileURLWithPath: "build/swift-receipts"),
    bundle: BundleSpec? = nil, narrow: Bool = false
  ) throws {
    converted = false
    catalog = try Catalog(
      bundle ?? BundleSpec.all.first { $0.pin == url.resolvingSymlinksInPath().lastPathComponent }
        ?? .klein)
    self.narrow = narrow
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
struct Weights {
  var tensors = [String: Tensor]()
  var mapped = 0
  init(_ runtime: Runtime, _ snapshot: Snapshot, _ component: String, _ readAhead: ReadAhead) throws
  {

    let files = try snapshot.files(component, allocate: { MetalStorage(try runtime.buffer($0)) })
    let needsCast =
      snapshot.narrow && snapshot.catalog.bundle.castComponent == component && !snapshot.converted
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
    for file in files {
      let active = file.entries.filter { snapshot.active.contains($0.key) }
      let ranges = active.values.map { $0.offset..<($0.offset + $0.length) }
      let buffer = try file.file.buffer(runtime, readAhead: readAhead, ranges: ranges)
      if active.isEmpty { continue }
      if let out = owned {
        _ = try runtime.submit { cb in
          for (name, e) in active {
            let src = try Tensor(buffer, e.spec.shape, .float32, offset: e.offset)
            let dst = try Tensor(out, e.spec.shape, offset: offset)
            try runtime.dispatch(cb, "narrow", [src, dst], [0], count: dst.count)
            tensors[name] = dst
            offset += dst.length
          }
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
  }
  func get(_ key: String) throws -> Tensor {
    guard let t = tensors[key] else { throw Failure("missing weight \(key)") }
    return t
  }
}
