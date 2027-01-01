import CryptoKit
import Foundation
import ResutContracts
import Testing

@testable import ResutEngine

private func token() -> Asset {
  Asset(
    path: "tokenizer/tokenizer.json", bytes: bytes.count, sha256: asset.sha256, blob: "abcd",
    role: .tokenizer, xet: nil)
}

@Test func failedPrivateRehash() throws {
  let t = Sandbox()
  defer { t.clean() }
  var store = try t.store()
  store.catalog = Catalog(testAssets: [token()])
  let entry = try t.dir(t.root).ensure("models").ensure(pipeline).ensure(pin)
  let manifest = try store.catalog.manifest()
  try entry.write(manifest)
  let path = "original/" + token().path
  try entry.file(path, O_CREAT | O_RDWR).write(contentsOf: Data(repeating: 1, count: bytes.count))
  var h = SHA256()
  h.update(data: try Wire.encode(manifest))
  for file in ["manifest.json", path] {
    h.update(data: Data(file.utf8))
    h.update(data: try fingerprint(entry.file(file).metadata()))
  }
  try #require(Receipt(t.root, t.root, shared: false)).record(Data(h.finalize()))
  _ = try store.run("inspect")
  #expect(throws: StructuredError.self) { try store.run("inspect", rehash: true) }
  #expect(throws: StructuredError.self) { try store.run("inspect") }
}

@Test func trailingTokenizerPreservesOriginals() throws {
  let t = Sandbox()
  defer { t.clean() }
  var store = try t.store()
  store.catalog = Catalog(testAssets: [token()])
  let entry = try t.dir(t.root).ensure("models").ensure(pipeline).ensure(pin)
  try entry.write(store.catalog.manifest())
  let path = "original/" + token().path
  try entry.file(path, O_CREAT | O_RDWR).write(contentsOf: bytes)
  try entry.file("runtime/" + token().path, O_CREAT | O_RDWR).write(contentsOf: bytes + Data([0]))
  #expect(throws: StructuredError.self) { try store.run("remove", removal: .originals) }
  #expect(try entry.file(path).readToEnd() == bytes)
}

private func shard(_ t: Sandbox) throws -> (ModelStore, Asset, Data) {
  let header = Data(#"{"weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#.utf8)
  let data =
    withUnsafeBytes(of: UInt64(header.count).littleEndian) { Data($0) } + header + Data([0, 63])
  let a = Asset(
    path: "transformer/model.safetensors", bytes: data.count, sha256: hex(SHA256.hash(data: data)),
    blob: "deadbeef", role: .transformer, xet: nil)
  var clock = 0.0
  var store = try t.store(
    ResutEngine.Operation(clock: {
      clock += 0.25
      return clock
    }))
  store.catalog = Catalog(
    testAssets: [a], roles: [a.path: ["weight": Spec(dtype: "BF16", shape: [1])]])
  return (store, a, data)
}

@Test func isolatedConversion() throws {
  let t = Sandbox()
  defer { t.clean() }
  let (store, a, data) = try shard(t)
  let entry = try t.dir(t.root).ensure("models").ensure(pipeline).ensure(pin)
  try entry.write(store.catalog.manifest())
  let input = try entry.file("original/" + a.path, O_CREAT | O_RDWR)
  try input.write(contentsOf: data)
  var changed = false
  store.op.report = { e in
    if e.event.phase == .convert && e.event.completed_bytes == UInt64(data.count) {
      try input.seek(toOffset: UInt64(data.count - 1))
      try input.write(contentsOf: Data([99]))
      changed = true
    }
  }
  var verified = [String: Data]()
  try store.convert(entry, verified: &verified)
  #expect(changed)
  let result = try #require(try entry.file("converted/" + a.path).readToEnd())
  #expect(result.suffix(2) == data.suffix(2))
  #expect(throws: StructuredError.self) { try store.run("inspect") }
}

@Test func publicationDoesNotRehash() throws {
  let t = Sandbox()
  defer { t.clean() }
  let (store, a, data) = try shard(t)
  try t.dir(t.hub).file(a.path, O_CREAT | O_RDWR).write(contentsOf: data)
  var phases = [ModelOperationPhase]()
  store.op.report = { if let phase = $0.event.phase { phases.append(phase) } }
  _ = try store.run("import", source: t.hub)
  _ = try store.run("convert")
  #expect(phases.contains(.import) && phases.contains(.convert))
  #expect(!phases.contains(.rehash))
  let inspection = try store.run("inspect", rehash: true)
  #expect(phases.contains(.rehash))
  let source = try ModelFiles(store, inspection, nil, identity: Data())
  #expect(source.kind == .converted && source.converted)
}

@Test func incompleteSnapshot() throws {
  let t = Sandbox()
  defer { t.clean() }
  var store = try t.store()
  store.catalog = Catalog(testAssets: [asset])
  #expect(try store.run("inspect").reply.model?.state == .absent)
  _ = try t.dir(store.snapshot)
  do {
    _ = try store.run("inspect")
    Issue.record("accepted incomplete snapshot")
  } catch let e as StructuredError { #expect(e.code == .integrity_failed) }
  #expect(try store.run("list").reply.models?.first?.state == .error)
}

@Test func competingPublisherClearsStage() throws {
  let t = Sandbox()
  defer { t.clean() }
  var store = try t.store()
  store.catalog = Catalog(testAssets: [asset])
  let stage = try t.dir(t.root).ensure("downloads").ensure(pipeline)
  try stage.ensure("files").file("0", O_CREAT | O_RDWR).write(contentsOf: bytes)
  try t.dir(store.snapshot).file(asset.path, O_CREAT | O_RDWR).write(contentsOf: bytes)
  try store.publishAssets(offline: true)
  #expect(try stage.child("files") == nil)
  _ = try VerifiedSnapshot(
    store.snapshot, t.root, t.hub, store.catalog, store.op, false, receiptOnly: true)
}

@Test func directorySyncFailures() throws {
  let t = Sandbox()
  defer { t.clean() }
  let d = try t.dir(t.root)
  _ = try d.ensure("remove")
  Dir.$syncDescriptor.withValue({ _ in
    errno = ENOSPC
    return -1
  }) {
    #expect(throws: StructuredError.self) { try d.ensure("new") }
    #expect(throws: StructuredError.self) { try d.discard("remove") }
  }
}
@Test func filesystemExitGroups() throws {
  for (n, code, exit) in [
    (EPERM, ErrorCode.permission_denied, 4), (EACCES, .permission_denied, 4),
    (ENOENT, .not_found, 4), (EDQUOT, .resource_refused, 7), (ENOSPC, .resource_refused, 7),
    (EIO, .execution_failed, 5), (ELOOP, .unsafe_path, 2), (ENOTDIR, .unsafe_path, 2),
  ] {
    let cause = NSError(domain: NSPOSIXErrorDomain, code: Int(n))
    let error = storeError(
      NSError(domain: NSCocoaErrorDomain, code: 0, userInfo: [NSUnderlyingErrorKey: cause]))
    #expect(error.code == code && error.code.exitCode == Int32(exit))
  }
}

@Test func progressiveDownloadDeadline() throws {
  var time = 0.0
  let op = ResutEngine.Operation(clock: { time })
  try op.transferring {
    for n in 1...4 {
      time += 600
      try op.progress(.download, asset, n)
    }
  }
  try op.check()
  time += 1801
  #expect(throws: StructuredError.self) { try op.check() }
}

@Test func linkSyncFailureKeepsStage() throws {
  let t = Sandbox()
  defer { t.clean() }
  var store = try t.store()
  store.catalog = Catalog(testAssets: [asset])
  let stage = try t.dir(t.root).ensure("downloads").ensure(pipeline)
  try stage.ensure("files").file("0", O_CREAT | O_RDWR).write(contentsOf: bytes)
  let parent = try t.dir(store.snapshot).ensure("config")
  let inode = try parent.handle.metadata().st_ino
  Dir.$syncDescriptor.withValue({ fd in
    var s = stat()
    if fstat(fd, &s) == 0 && s.st_ino == inode {
      errno = EIO
      return -1
    }
    return fsync(fd)
  }) {
    #expect(throws: StructuredError.self) { try store.publishAssets(offline: true) }
  }
  #expect(try stage.child("files") != nil)
  try store.publishAssets(offline: true)
  #expect(try stage.child("files") == nil)
}

@Test func malformedAssetPathExit() throws {
  let t = Sandbox()
  defer { t.clean() }
  let d = try t.dir(t.root)
  _ = try d.file("regular", O_CREAT | O_RDWR)
  #expect(symlinkat("regular", d.fd, "alias") == 0)
  do {
    _ = try d.file("alias")
    Issue.record("followed symlink")
  } catch let e as StructuredError { #expect(e.code == .unsafe_path && e.code.exitCode == 2) }
}

// A process lifetime peak cannot be isolated from concurrent tests in the same process.
@Test func boundedVerificationFootprint() async throws {
  let result = try await #require(processExitsWith: .success, observing: [\.standardOutputContent])
  {
    func peak() throws -> UInt64 {
      var usage = rusage_info_v4()
      let status = withUnsafeMutablePointer(to: &usage) {
        proc_pid_rusage(
          getpid(), RUSAGE_INFO_V4,
          UnsafeMutableRawPointer($0).assumingMemoryBound(to: rusage_info_t?.self))
      }
      guard status == 0 else { throw Failure("cannot measure process footprint") }
      return usage.ri_lifetime_max_phys_footprint
    }
    let t = Sandbox()
    defer { t.clean() }
    let file = Asset(
      path: "sparse", bytes: 256 << 20,
      sha256: "a6d72ac7690f53be6ae46ba88506bd97302a093f7108472bd9efc3cefda06484",
      blob: "unused", role: .tokenizer, xet: nil)
    try t.dir(t.hub).file(file.path, O_RDWR | O_CREAT).truncate(atOffset: UInt64(file.bytes))
    let start = try peak()
    _ = try autoreleasepool {
      try VerifiedSnapshot(
        t.hub, t.root, t.hub, Catalog(testAssets: [file]), ResutEngine.Operation(), true)
    }
    print(try peak() - start)
  }
  let growth = try #require(
    UInt64(
      String(decoding: result.standardOutputContent, as: UTF8.self)
        .trimmingCharacters(in: .whitespacesAndNewlines)))
  print("verification peak growth in bytes", growth)
  #expect(growth < 64 << 20)
}

@Test func parallelVerificationFailure() throws {
  let t = Sandbox()
  defer { t.clean() }
  let dir = try t.dir(t.hub)
  let large = Asset(
    path: "large", bytes: 64 << 20, sha256: asset.sha256, blob: "unused", role: .tokenizer, xet: nil
  )
  try dir.file(large.path, O_RDWR | O_CREAT).truncate(atOffset: UInt64(large.bytes))
  try dir.file(asset.path, O_RDWR | O_CREAT).write(
    contentsOf: Data(repeating: 1, count: bytes.count))
  let catalog = Catalog(testAssets: [large, asset])
  let a = DispatchSemaphore(value: 0)
  let b = DispatchSemaphore(value: 0)
  let entered = DispatchSemaphore(value: 0)
  do {
    try ResutEngine.Operation.$verifying.withValue({ path in
      entered.signal()
      let first = path == large.path
      (first ? a : b).signal()
      // Dispatch may run the lanes one after another when a small host has no free core.
      guard ProcessInfo.processInfo.activeProcessorCount > 4 else { return }
      #expect((first ? b : a).wait(timeout: .now() + 30) == .success)
    }) {
      _ = try VerifiedSnapshot(t.hub, t.root, t.hub, catalog, ResutEngine.Operation(), true)
    }
    Issue.record("accepted mismatched shard")
  } catch let e as StructuredError {
    #expect(e.code == .integrity_failed)
    #expect(e.context.field == large.path)
    for _ in 0..<2 { #expect(entered.wait(timeout: .now()) == .success) }
  }
  #expect(throws: StructuredError.self) {
    try VerifiedSnapshot(
      t.hub, t.root, t.hub, catalog, ResutEngine.Operation(), false, receiptOnly: true)
  }
}

@Test func tokenizerOnly() throws {
  let t = Sandbox()
  defer { t.clean() }
  var store = try t.store()
  let a = token()
  store.catalog = Catalog(testAssets: [a, asset])
  #expect { try store.tokenizerData() } throws: {
    ($0 as? StructuredError)?.code == .unavailable
  }
  // No other model files or receipts. Read even while a store writer holds the lock.
  let root = try t.dir(t.root)
  let lock = try root.lock(store.op)
  defer { withExtendedLifetime(lock) {} }
  store.op.cancellation.cancel()  // A regression into lock acquisition must fail without waiting.
  let snapshot = try t.dir(store.snapshot)
  let file = try snapshot.file(a.path, O_RDWR | O_CREAT)
  try file.write(contentsOf: bytes)
  #expect(try store.tokenizerData() == bytes)
  try file.seek(toOffset: 0)
  try file.write(contentsOf: Data(repeating: 1, count: bytes.count))
  #expect { try store.tokenizerData() } throws: {
    ($0 as? StructuredError)?.code == .integrity_failed
  }
  let entry = try root.ensure("models").ensure(pipeline).ensure(pin)
  try entry.file("runtime/" + a.path, O_RDWR | O_CREAT).write(contentsOf: bytes)
  #expect(try store.tokenizerData() == bytes)
  try entry.file("original/" + a.path, O_RDWR | O_CREAT).write(contentsOf: bytes + Data([0]))
  #expect { try store.tokenizerData() } throws: {
    ($0 as? StructuredError)?.code == .integrity_failed
  }
}
