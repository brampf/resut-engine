import Foundation
import MetalPerformanceShadersGraph
import ResutEngine
import ResutMetal

struct Snapshot {
  let catalog: Catalog
  let asset: (String, AllocateWeights?) throws -> IsolatedFile
  let converted: Bool
  var active: Set<String> { catalog.active }
  var roles: [String: [String: Spec]] { catalog.roles }
  static let manifest = "crates/model-store/src/flux-assets.json"
  init(_ url: URL, receipts location: URL = URL(fileURLWithPath: "build/swift-receipts")) throws {
    converted = false
    catalog = try Catalog()
    let source = try VerifiedSnapshot(url, receipts: location, catalog: catalog)
    asset = { try source.isolate($0, allocate: $1) }
  }
  init(_ files: ModelFiles) {
    catalog = files.catalog
    asset = files.isolate
    converted = files.converted
  }
  func tokenizer() throws -> Tokenizer {
    let file = try asset("tokenizer/tokenizer.json", nil)
    return try Tokenizer(data: file.read(0, file.size))
  }
  func files(_ component: String, allocate: AllocateWeights? = nil) throws -> [SafeFile] {
    try roles.keys.sorted().filter { $0.hasPrefix(component + "/") }.map {
      try SafeFile(
        asset($0, allocate),
        expected: converted ? roles[$0]?.filter { active.contains($0.key) } : roles[$0])
    }
  }
}
struct Weights {
  var tensors = [String: Tensor]()
  var mapped = 0
  init(_ runtime: Runtime, _ snapshot: Snapshot, _ component: String, _ readAhead: ReadAhead) throws
  {

    for file in try snapshot.files(component, allocate: { MetalStorage(try runtime.buffer($0)) }) {
      let active = file.entries.filter { snapshot.active.contains($0.key) }
      let ranges = active.values.map { $0.offset..<($0.offset + $0.length) }
      let buffer = try file.file.buffer(runtime, readAhead: readAhead, ranges: ranges)
      if component != "vae" && file.file.clone != nil {
        mapped += file.size
      }
      for (name, e) in active {
        guard e.spec.dtype == "BF16" else { throw Failure("unsupported active coefficient") }
        if component == "vae" {
          let dst = try runtime.tensor(e.spec.shape)
          memcpy(dst.pointer, buffer.contents().advanced(by: e.offset), e.length)
          tensors[name] = dst
        } else {
          guard e.offset % 8 == 0 else { throw Failure("unexpected weight alignment \(name)") }
          tensors[name] = try Tensor(buffer, e.spec.shape, offset: e.offset)
        }
      }
    }
  }
  func get(_ key: String) throws -> Tensor {
    guard let t = tensors[key] else { throw Failure("missing weight \(key)") }
    return t
  }
}
