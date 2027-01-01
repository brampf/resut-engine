import Foundation
import MetalPerformanceShadersGraph
import ResutEngine
import ResutMetal
import Synchronization

import struct ResutContracts.BundleSpec

struct Snapshot {
  let catalog: Catalog
  var stagedMapping: Bool { qwen || catalog.bundle.flux3 }
  var qwen: Bool { catalog.bundle.qwen }
  var z: Bool { catalog.bundle == .z }
  let asset: (String, AllocateWeights?) throws -> IsolatedFile
  let converted: Bool
  var active: Set<String> { catalog.active }
  var roles: [String: [String: Spec]] { catalog.roles }
}

extension Snapshot {
  static func inferredBundle(_ url: URL) -> BundleSpec {
    let pin = url.resolvingSymlinksInPath().lastPathComponent
    return BundleSpec.all.first { $0.pin == pin } ?? .klein
  }

  init(
    _ url: URL, receipts location: URL = URL(fileURLWithPath: "build/swift-receipts"),
    bundle: BundleSpec? = nil
  ) throws {
    converted = false
    catalog = try Catalog(bundle ?? Self.inferredBundle(url))
    let source = try VerifiedSnapshot(url, receipts: location, catalog: catalog)
    asset = { try source.isolate($0, allocate: $1) }
  }
  init(_ files: ModelFiles) {
    catalog = files.catalog
    asset = { try files.isolate($0, $1) }
    converted = files.converted
  }
  func tokenizer() throws -> Tokenizer {
    let file = try asset(catalog.bundle.tokenizer, nil)
    return try Tokenizer(data: file.read(0, file.size), thinking: z, qwen: qwen)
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
// Use the checked buffer allowance when the volume cannot clone the source.
final class HostWeights: WeightStorage {
  let pointer: UnsafeMutableRawPointer
  init(_ n: Int) throws {
    guard let p = malloc(n) else { throw Failure("cannot allocate buffered weights") }
    pointer = p
  }
  deinit { free(pointer) }
}

// Each lane owns a contiguous quarter of each validated FP32 payload.
// The source and destination owners live until all their reads finish.
final class WeightCast: Sendable {
  private let ready = DispatchGroup()
  private let failure = Mutex<Error?>(nil)
  private struct Transfer: @unchecked Sendable {
    // Immutable isolated file, exclusively written output slices until wait().
    let file: IsolatedFile, out: any WeightStorage
    let start: Int, offset: Int
    func run(_ lane: Int, _ cancel: Cancellation?) throws {
      let count = (file.size - start) / 4
      let first = count * lane / 4
      let end = count * (lane + 1) / 4
      var dst = out.pointer.advanced(by: offset + first * 2)
      try ChunkReader(file).chunks((start + first * 4)..<(start + end * 4)) { bytes in
        try cancel?.check()
        let n = bytes.count / 4
        var i = 0
        while i + 8 <= n {
          let x = bytes.loadUnaligned(fromByteOffset: i * 4, as: SIMD8<UInt32>.self)
          let y = (x &+ 32767 &+ ((x &>> 16) & 1)) &>> 16
          dst.storeBytes(
            of: SIMD8<UInt16>(truncatingIfNeeded: y), toByteOffset: i * 2, as: SIMD8<UInt16>.self)
          i += 8
        }
        while i < n {
          dst.storeBytes(
            of: bf(bytes.loadUnaligned(fromByteOffset: i * 4, as: Float.self)), toByteOffset: i * 2,
            as: UInt16.self)
          i += 1
        }
        dst += n * 2
      }
    }
  }
  static func length(_ files: [SafeFile]) throws -> Int {
    try files.reduce(0) { total, file in
      guard file.entries.values.allSatisfy({ $0.spec.dtype == "F32" }) else {
        throw Failure("expected FP32 transformer")
      }
      return total + file.entries.values.reduce(0) { $0 + $1.length / 2 }
    }
  }
  init(_ files: [SafeFile], _ out: any WeightStorage, layout: (String, Entry, Int) throws -> Void)
    throws
  {
    var offset = 0
    var transfers = [Transfer]()
    for file in files {
      guard let start = file.entries.values.map(\.offset).min() else {
        throw Failure("empty shard")
      }
      for (key, e) in file.entries { try layout(key, e, offset + (e.offset - start) / 2) }
      transfers.append(Transfer(file: file.file, out: out, start: start, offset: offset))
      offset += (file.size - start) / 2
    }
    let cancel = Cancellation.loading
    for lane in 0..<4 {
      DispatchQueue.global(qos: .userInitiated).async(group: ready) { [transfers, self] in
        do { for t in transfers { try t.run(lane, cancel) } } catch {
          failure.withLock { $0 = error }
        }
      }
    }
  }
  func wait() throws {
    ready.wait()
    if let e = failure.withLock({ $0 }) { throw e }
  }
}

struct Weights {
  private var conversion: WeightCast?
  func wait() throws { try conversion?.wait() }
  var tensors = [String: Tensor]()
  var mapped = 0
  private var remap: [(Mapping, [String: Entry], Int)] = []
  // Metal wrappers can go away under pressure without recloning the files.
  mutating func releaseBindings() {
    for (_, entries, _) in remap {
      for key in entries.keys { tensors[key] = nil }
    }
    if !remap.isEmpty { mapped = 0 }
  }
  mutating func bind(_ runtime: Runtime) throws {
    guard mapped == 0 else { return }
    for (file, entries, size) in remap {
      let b = try file.buffer(runtime.device)
      for (key, e) in entries {
        tensors[key] = try Tensor(b, e.spec.shape, .bFloat16, offset: e.offset)
      }
      mapped += size
    }
  }
  init(_ runtime: Runtime, _ snapshot: Snapshot, _ component: String, _ readAhead: ReadAhead) throws
  {

    if snapshot.catalog.bundle.castComponent == component && !snapshot.converted {
      let files = try snapshot.files(component, allocate: HostWeights.init)
      let out = try runtime.buffer(WeightCast.length(files))
      conversion = try WeightCast(files, MetalStorage(out)) { key, e, offset in
        tensors[key] = try Tensor(out, e.spec.shape, offset: offset)
      }
      return
    }
    if snapshot.stagedMapping && component == "vae" {
      for file in try snapshot.files(component, allocate: HostWeights.init) {
        let reader = ChunkReader(file.file)
        for (name, e) in file.entries where snapshot.active.contains(name) {
          let dst = try runtime.tensor(e.spec.shape, .float32)
          var offset = 0
          try reader.chunks(e.offset..<(e.offset + e.length)) { raw in
            guard let src = raw.baseAddress else { return }
            if e.spec.dtype == "F32" {
              dst.pointer.advanced(by: offset).copyMemory(from: src, byteCount: raw.count)
              offset += raw.count
            } else {
              for i in stride(from: 0, to: raw.count, by: 2) {
                dst.pointer.storeBytes(
                  of: wide(raw.loadUnaligned(fromByteOffset: i, as: UInt16.self)),
                  toByteOffset: offset, as: Float.self)
                offset += 4
              }
            }
          }
          tensors[name] = dst
        }
      }
      return
    }
    let files = try snapshot.files(component, allocate: { MetalStorage(try runtime.buffer($0)) })
    for file in files {
      let active = file.entries.filter { snapshot.active.contains($0.key) }
      let ranges = active.values.map { $0.offset..<($0.offset + $0.length) }
      if active.isEmpty { continue }
      if snapshot.stagedMapping, let clone = file.file.clone {
        guard active.values.allSatisfy({ $0.spec.dtype == "BF16" && $0.offset % 4 == 0 }) else {
          throw Failure("unexpected Qwen mapped coefficient")
        }
        let mapping = try Mapping(clone.fileDescriptor, size: file.size)
        readAhead.start(mapping, ranges: ranges, text: component == "text_encoder") {
          [token = Cancellation.loading] in
          token?.requested == true
        }
        remap.append((mapping, active, file.size))
        continue
      }
      let buffer = try file.file.buffer(runtime, readAhead: readAhead, ranges: ranges)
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
    try bind(runtime)
  }
  func get(_ key: String) throws -> Tensor {
    guard let t = tensors[key] else { throw Failure("missing weight \(key)") }
    return t
  }
}
