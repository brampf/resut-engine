import Foundation
import ResutEngine
import ResutMetal
import Testing

@testable import ResutModels

private func footprint() throws -> rusage_info_v4 {
  var r = rusage_info_v4()
  let status = withUnsafeMutablePointer(to: &r) { p in
    p.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) {
      proc_pid_rusage(getpid(), RUSAGE_INFO_V4, $0)
    }
  }
  try #require(status == 0)
  return r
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
  if let clone = a.file.clone {
    let empty = try FileHandle(forUpdating: path)
    try empty.truncate(atOffset: 0)
    try #require(dup2(empty.fileDescriptor, clone.fileDescriptor) >= 0)
    let broken = try WeightCast([a], out) { _, _, _ in }
    #expect(throws: (any Error).self) { try broken.wait() }
  }
}
