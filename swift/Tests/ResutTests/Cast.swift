import Foundation
import ResutEngine
@testable import ResutMetal
import Testing

@testable import ResutModels

private func footprint() throws -> rusage_info_v4 {
  try #require(processUsage())
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["RESUT_CAST_TEST"] == "1"))
func transformerCast() throws {
  let snapshot = try Snapshot(URL(fileURLWithPath: try #require(snapshotPath)))
  try #require(snapshot.z)
  let before = try footprint()
  let start = milliseconds()
  let files = try snapshot.files("transformer")
  try #require(files.allSatisfy { $0.file.clone != nil })
  let bytes = try WeightCast.length(files)
  let storage = try HostWeights(bytes)
  let ready = milliseconds()
  let cast = try WeightCast(files, storage) { _, _, _ in }
  try cast.wait()
  let end = milliseconds()
  let after = try footprint()
  print(
    "cast_ms", end - ready, "total_ms", end - start, "bytes", bytes,
    "footprint_growth", Int(after.ri_phys_footprint) - Int(before.ri_phys_footprint),
    "peak_overhead",
    Int(after.ri_lifetime_max_phys_footprint) - Int(before.ri_phys_footprint) - bytes)
  var base = 0
  for f in files {
    let first = try #require(f.entries.values.map(\.offset).min())
    for entry in f.entries.values {
      let x = try f.file.read(entry.offset, 4).withUnsafeBytes { $0.loadUnaligned(as: Float.self) }
      #expect(
        storage.pointer.load(fromByteOffset: base + (entry.offset - first) / 2, as: UInt16.self)
          == bf(x))
    }
    base += (f.size - first) / 2
  }
  #expect(base == bytes)
}

@Test func castShards() throws {
  let path = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: path) }
  let x = (0..<79).map { Float(bitPattern: 0x3f00_8000 + UInt32($0) * 65536) }
  let h = Data(#"{"w":{"dtype":"F32","shape":[79],"data_offsets":[0,316]}}"#.utf8)
  try (bytes([UInt64(h.count)]) + h + bytes(x)).write(to: path)
  let a = try ResutEngine.SafeFile(path)
  let b = try ResutEngine.SafeFile(
    ResutEngine.IsolatedFile(path, buffered: true, allocate: HostWeights.init))
  let out = try HostWeights(WeightCast.length([a, b]))
  var offsets = [Int]()
  let cast = try WeightCast([a, b], out) { _, _, offset in offsets.append(offset) }
  try cast.wait()
  #expect(offsets == [0, 158])
  #expect(Data(bytes: out.pointer, count: 316) == bytes((x + x).map(bf)))
  let token = Cancellation()
  token.cancel()
  try Cancellation.$loading.withValue(token) {
    let cancelled = try WeightCast([a], out) { _, _, _ in }
    #expect(throws: (any Error).self) { try cancelled.wait() }
    #expect(throws: (any Error).self) {
      try ResutEngine.IsolatedFile(path, buffered: true, allocate: HostWeights.init)
    }
  }
  if let clone = a.file.clone {
    let empty = try FileHandle(forUpdating: path)
    try empty.truncate(atOffset: 0)
    try #require(dup2(empty.fileDescriptor, clone.fileDescriptor) >= 0)
    let broken = try WeightCast([a], out) { _, _, _ in }
    #expect(throws: (any Error).self) { try broken.wait() }
  }
}

// Compare direct reads and the product hints on the same ranges. Never purge the cache.
@Test(
  .enabled(
    if: ProcessInfo.processInfo.environment["RESUT_CAST_TEST"] == "1"
      && snapshotPath?.contains("Qwen") == true))
func qwenMappedReuse() throws {
  let root = URL(fileURLWithPath: try #require(snapshotPath))
  let snapshot = try Snapshot(root)
  let chunk = 8 << 20
  let scratch = UnsafeMutableRawPointer.allocate(byteCount: chunk, alignment: 64)
  defer { scratch.deallocate() }
  for component in ["text_encoder", "transformer"] {
    let path = try #require(
      snapshot.roles.keys.sorted().first {
        $0.hasPrefix(component + "/") && snapshot.catalog.used($0)
      })
    let original = try FileHandle(forReadingFrom: root.appendingPathComponent(path))
    let copy = try snapshot.asset(path, nil)
    let clone = try #require(copy.clone)
    let size = min(copy.size / chunk * chunk, 2048 << 20)
    let startOffset = copy.size / chunk * chunk - size
    func measure(_ label: String, _ operation: () throws -> Void) throws {
      let before = try footprint()
      let start = milliseconds()
      try operation()
      let after = try footprint()
      print(
        component, label, size, "ms", milliseconds() - start, "disk bytes",
        after.ri_diskio_bytesread - before.ri_diskio_bytesread)
    }
    func read(_ file: FileHandle, _ label: String) throws -> UInt64 {
      var sum: UInt64 = 0
      try measure(label) {
        for i in stride(from: 0, to: size, by: chunk) {
          try #require(pread(file.fileDescriptor, scratch, chunk, off_t(startOffset + i)) == chunk)
          sum &+= scratch.load(as: UInt64.self)
        }
      }
      return sum
    }
    try #require(fcntl(original.fileDescriptor, F_NOCACHE, 1) == 0)
    let expected = try read(original, "nocache")
    try #require(fcntl(original.fileDescriptor, F_NOCACHE, 0) == 0)
    for label in ["prime", "cached"] { #expect(try read(original, label) == expected) }
    #expect(try read(clone, "clone") == expected)
    let fresh = try snapshot.asset(path, nil)
    let file = try #require(fresh.clone)
    let mapping = try Mapping(file.fileDescriptor, size: copy.size)
    let hints = ReadAhead(foreground: true)
    try measure("fresh hints") {
      hints.start(mapping, ranges: [startOffset..<(startOffset + size)])
      hints.finish()
    }
    let p = mapping.base + startOffset
    defer { withExtendedLifetime(mapping) {} }
    func pass(_ label: String) throws -> UInt64 {
      var sum: UInt64 = 0
      try measure(label) {
        for i in stride(from: 0, to: size, by: Int(getpagesize())) {
          sum &+= p.load(fromByteOffset: i, as: UInt64.self)
        }
      }
      return sum
    }
    let first = try pass("after hints")
    #expect(try pass("reuse") == first)
  }
}
