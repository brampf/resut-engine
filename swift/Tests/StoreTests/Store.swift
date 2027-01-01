import CryptoKit
import Foundation
import ResutContracts
import Testing

@testable import ResutEngine

let pipeline = BundleSpec.klein.pipeline
let pin = BundleSpec.klein.pin
let repository = BundleSpec.klein.repository
struct Sandbox {
  // Keep the full UUID compact so nested checkouts leave room for sockaddr_un.
  let base: URL
  init(parent: String = FileManager.default.currentDirectoryPath + "/build") {
    let name = withUnsafeBytes(of: UUID().uuid) { bytes in
      Data(bytes).base64EncodedString().replacingOccurrences(of: "/", with: "_")
    }
    base = URL(fileURLWithPath: parent).appendingPathComponent(name)
  }
  var root: String { base.path + "/data" }
  var hub: String { base.path + "/hub" }
  var env: [String: String] {
    ["RESUT_DATA_ROOT": root, "RESUT_RUNTIME_ROOT": base.path + "/r", "HF_HUB_CACHE": hub]
  }
  func store(_ op: ResutEngine.Operation = ResutEngine.Operation()) throws -> ModelStore {
    try check(root)
    try check(hub)
    return try ModelStore(root: nil, readOnly: false, operation: op, environment: env)
  }
  func clean() { try? FileManager.default.removeItem(at: base) }
  func check(_ path: String) throws {
    guard path.hasPrefix(base.path + "/") else { throw Failure("test path escapes sandbox") }
    // Walk existing components without following links. Missing children are allowed.
    do { _ = try Dir.root(path, privateRoot: false) }
    catch { throw Failure("test path escapes sandbox") }
  }
  func dir(_ path: String) throws -> Dir {
    try check(path)
    return try #require(try Dir.root(path, create: true))
  }
}
let bytes = Data("synthetic file".utf8)
let asset = Asset(
  path: "config/test", bytes: bytes.count, sha256: hex(SHA256.hash(data: bytes)), blob: "deadbeef",
  role: .tokenizer, xet: nil)

@Test func isolatedReceipt() throws {
  let t = Sandbox()
  defer { t.clean() }
  let dir = try t.dir(t.hub)
  let f = try dir.file(asset.path, O_RDWR | O_CREAT)
  try f.write(contentsOf: bytes)
  let catalog = Catalog(testAssets: [asset])
  func verified() throws -> VerifiedSnapshot {
    try VerifiedSnapshot(t.hub, t.root, t.hub, catalog, ResutEngine.Operation(), false)
  }
  let snapshot = try verified()
  #expect(try snapshot.isolate(asset.path).hash() == asset.sha256)
  let other = Data(repeating: 32, count: bytes.count)
  try f.seek(toOffset: 0)
  try f.write(contentsOf: other)
  #expect(throws: StructuredError.self) { try verified() }
  // Simulate a receipt hit despite changed bytes. Owned memory is always hashed.
  var h = SHA256()
  h.update(data: Data((pin + asset.path + asset.sha256).utf8))
  h.update(data: fingerprint(try f.metadata()))
  try #require(Receipt(t.root, t.hub, shared: true)).record(Data(h.finalize()))
  let hit = try verified()
  #expect(throws: StructuredError.self) { try hit.isolate(asset.path, buffered: true) }
  #expect(throws: StructuredError.self) {
    try VerifiedSnapshot(t.hub, t.root, t.hub, catalog, ResutEngine.Operation(), true)
  }
  #expect(throws: StructuredError.self) { try verified() }
}
@Test func scopedRemoval() throws {
  let t = Sandbox()
  defer { t.clean() }
  let d = try t.dir(t.root)
  let cache = try t.dir(t.hub)
  let file = try cache.file("outside", O_CREAT | O_RDWR)
  try file.write(contentsOf: bytes)
  let p = try d.ensure("models").ensure(pipeline)
  let entry = try p.ensure(pin)
  let other = try p.ensure("unrelated")
  let slot = try entry.ensure("converted-q4")
  #expect(symlinkat(t.hub, slot.fd, "nested") == 0)
  #expect(linkat(cache.fd, "outside", slot.fd, "hard", 0) == 0)
  #expect(symlinkat(t.hub, entry.fd, "converted-q8") == 0)
  let store = try t.store()
  #expect(throws: StructuredError.self) { try store.run("remove", removal: .precision(.u8)) }
  _ = try store.run("remove")
  #expect(try cache.file("outside").readToEnd() == bytes)
  #expect(try p.child(pin) == nil)
  #expect(try p.child("unrelated")?.fd != nil)
  #expect(try other.walk() == 0)
  #expect(symlinkat(t.hub, p.fd, pin) == 0)
  #expect(throws: StructuredError.self) { try store.run("remove") }
  #expect(try cache.file("outside").readToEnd() == bytes)
}
@Test func recoverPartial() throws {
  let t = Sandbox()
  defer { t.clean() }
  let root = try t.dir(t.root)
  let stage = try root.ensure("downloads").ensure(pipeline)
  let files = try stage.ensure("files")
  let f = try files.file("0", O_CREAT | O_WRONLY)
  try f.write(contentsOf: bytes)
  let store = try t.store()
  guard case .plan(let plan) = try store.acquire(defaulted: true, planOnly: true, offline: false)
  else {
    Issue.record("expected plan")
    return
  }
  #expect(plan.staged_bytes == bytes.count)
  #expect(plan.transfer_bytes + plan.staged_bytes == 15_980_131_745)
  _ = try store.run("remove", removal: .partial)
  #expect(try stage.child("files") == nil)
  #expect(try stage.file("store.lock").metadata().st_size == 0)
}

@Test func publishAndRecover() throws {
  let t = Sandbox()
  defer { t.clean() }
  var store = try t.store()
  store.catalog = Catalog(testAssets: [asset])
  let files = try t.dir(t.root).ensure("downloads").ensure(pipeline).ensure("files")
  let staged = try files.file("0", O_CREAT | O_RDWR)
  try staged.write(contentsOf: bytes)
  let repo = try t.dir(t.hub).ensure(repository)
  let blobs = try repo.ensure("blobs")
  let abandoned = asset.blob + ".resutenginev1.incomplete"
  try blobs.file(abandoned, O_CREAT | O_WRONLY).write(contentsOf: Data([0]))
  try blobs.file("other.incomplete", O_CREAT | O_WRONLY).write(contentsOf: bytes)
  try store.publishAssets(offline: true)
  #expect(throws: StructuredError.self) { try blobs.file(abandoned) }
  #expect(try blobs.file("other.incomplete").readToEnd() == bytes)
  let source = try SnapshotFiles(store.snapshot)
  #expect(try source.open(asset).readToEnd() == bytes)
  let (parent, leaf) = try source.snapshot.parent(asset.path, secure: false)
  // Restart between blob publication and creating the snapshot link.
  #expect(unlinkat(parent.fd, leaf, 0) == 0)
  try store.publishAssets(offline: true)
  #expect(try source.open(asset).readToEnd() == bytes)
  _ = try store.run("remove")
  #expect(try source.open(asset).readToEnd() == bytes)
  #expect(unlinkat(parent.fd, leaf, 0) == 0)
  #expect(symlinkat(asset.link + "other.incomplete", parent.fd, leaf) == 0)
  #expect(throws: StructuredError.self) { try store.publishAssets(offline: true) }
  #expect(SnapshotFiles.link(parent, leaf) == asset.link + "other.incomplete")
  #expect(try blobs.file(asset.blob).readToEnd() == bytes)
}
@Test func retiredInventoryAndGuard() throws {
  let t = Sandbox()
  defer { t.clean() }
  let store = try t.store()
  let entry = try t.dir(t.root).ensure("models").ensure(pipeline).ensure(pin)
  try entry.write(store.catalog.manifest())
  for slot in ["converted-q4", "converted-q8"] {
    try entry.ensure(slot).file("payload", O_CREAT | O_WRONLY).write(contentsOf: bytes)
  }
  let m = try store.run("inspect").reply.model
  #expect(m?.state == .error)
  #expect(m?.installed_precisions?.map(\.precision) == [.u8, .u4])
  let lock = try t.dir(store.runtime).lock(store.op, "daemon.lock")
  #expect(throws: StructuredError.self) { try store.run("remove") }
  try lock.close()
  let remaining = try store.run("remove", removal: .precision(.u8)).reply.model
  #expect(remaining?.installed_precisions?.map(\.precision) == [.u4])
  #expect(remaining?.store_bytes == bytes.count)
}

@Test func sharedLeaseBlocksMutation() throws {
  let t = Sandbox()
  defer { t.clean() }
  let store = try t.store()
  let reader = try t.dir(t.root).lock(store.op, shared: true)
  defer { withExtendedLifetime(reader) {} }
  do {
    _ = try store.run("remove")
    Issue.record("removed leased model")
  } catch let e as StructuredError {
    #expect(e.code == .unavailable)
    #expect(e.context.resource == "store_in_use")
  }
}

@Test func refuseExternalTestRoots() throws {
  let t = Sandbox()
  defer { t.clean() }
  _ = try t.dir(t.root)
  try FileManager.default.createSymbolicLink(atPath: t.hub, withDestinationPath: "..")
  #expect(throws: Failure.self) { try t.store() }
}

@Test func physicalTemporaryRoots() throws {
  let parent = try #require(realpath(NSTemporaryDirectory(), nil))
  defer { free(parent) }
  let t = Sandbox(parent: String(cString: parent))
  defer { t.clean() }
  let catalog = Catalog(testAssets: [asset])
  func checkOverlap() {
    for (privatePath, cache) in [(t.root, t.root + "/nested/hub"), (t.root + "/nested/store", t.root)] {
      var env = t.env
      env["HF_HUB_CACHE"] = cache
      for key in ["RESUT_DATA_ROOT", "RESUT_MODEL_STORE_ROOT", "RESUT_RUNTIME_ROOT"] {
        var roots = env
        roots["RESUT_DATA_ROOT"] = t.base.path + "/separate"
        roots[key] = privatePath
        #expect(throws: StructuredError.self) {
          try ModelStore(root: nil, readOnly: true, operation: .init(), environment: roots, catalog: catalog)
        }
      }
    }
  }
  checkOverlap()
  _ = try Dir.root(t.root, create: true)
  checkOverlap()
  _ = try t.store()
  try t.check(t.hub + "/missing")
  #expect(throws: Failure.self) { try t.check(t.base.path + "-other") }
  #expect(throws: Failure.self) { try t.check(t.root + "/../../outside") }
  let snapshot = try t.dir(t.hub)
  try snapshot.file(asset.path, O_RDWR | O_CREAT).write(contentsOf: bytes)
  _ = try VerifiedSnapshot(
    URL(fileURLWithPath: t.hub), receipts: t.base.appendingPathComponent("receipts"), catalog: catalog)
  _ = try t.dir(t.root + "/nested/hub")
  _ = try t.dir(t.root + "/nested/store")
  checkOverlap()
}

@Test func combinedResidency() throws {
  let solo = try Plan.fit(100, 50, 400)
  let both = try solo.placement(other: 120, protected: 0, limit: 270, current: 0)
  #expect(both.resident_bytes == 220 && both.headroom_bytes == 130)
  let switched = try solo.placement(other: 200, protected: 0, limit: 250, current: 0)
  #expect(switched.resident_bytes == 100 && switched.peak_bytes == 200)
  #expect(throws: StructuredError.self) {
    try solo.placement(other: 120, protected: 120, limit: 250, current: 0)
  }
}

@Test func zProjection() throws {
  let t = Sandbox()
  defer { t.clean() }
  let dir = try t.dir(t.root)
  var header = Data(#"{"v":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#.utf8)
  header.append(Data(repeating: 32, count: (64 - (8 + header.count) % 64) % 64))
  let f = try dir.file("src", O_CREAT | O_RDWR)
  try f.write(contentsOf: withUnsafeBytes(of: UInt64(header.count)) { Data($0) })
  try f.write(contentsOf: header)
  try f.write(
    contentsOf: [UInt32(0x3f80_8000), 0x3f81_8000, 0xbf80_8000, 0x7f80_0001].withUnsafeBytes {
      Data($0)
    })
  let src = try SafeFile(t.base.appendingPathComponent("data/src"))
  let dst = try dir.file("dst", O_CREAT | O_RDWR)
  _ = try project(src, ["v"], dst, ResutEngine.Operation(), cast: true)
  let result = try SafeFile(t.base.appendingPathComponent("data/dst"))
  #expect(result.entries["v"]?.spec.dtype == "BF16")
  let data = try result.read("v")
  #expect(
    data.withUnsafeBytes { Array($0.bindMemory(to: UInt16.self)) } == [
      0x3f80, 0x3f82, 0xbf80, 0x7fc0,
    ])
  #expect(try result.file.read(0, result.size).range(of: Data("F32->BF16".utf8)) != nil)
}

@Test func zBufferedCastPeak() throws {
  let profile = try ModelProfile.z { _ in throw Failure("unexpected load") }
  let mapped = try profile.plan(512, 512, 40 << 30, .mappedOriginal)
  let converted = try profile.plan(512, 512, 40 << 30, .converted)
  #expect(converted.resident_bytes < 21_000_000_000)
  #expect(mapped.peak_bytes == converted.peak_bytes + (32 << 20))
  #expect(throws: StructuredError.self) { try profile.plan(512, 512, 40 << 30, .bufferedOriginal) }
  let owned = try profile.plan(512, 512, Int.max, .bufferedOriginal)
  #expect(owned.activation_bytes > 24_619_000_000)
}

@Test func localOnlyResolutionAndAcquisition() throws {
  let t = Sandbox()
  defer { t.clean() }
  var b = BundleSpec.klein
  b.localOnly = true
  let url = "https://huggingface.co/" + b.model + "/tree/" + b.pin
  #expect(try resolveBundle(url, in: [b]).0 == b)
  #expect(try resolveBundle(b.model, in: [b]).1)
  var store = try t.store()
  store.catalog = Catalog(testAssets: [asset], bundle: b)
  guard case .plan(let plan) = try store.acquire(defaulted: false, planOnly: true, offline: false)
  else {
    Issue.record("missing local plan")
    return
  }
  #expect(
    !plan.supported && plan.transfer_bytes == 0 && plan.original_bytes_needed == UInt64(bytes.count)
  )
  do {
    _ = try store.acquire(defaulted: false, planOnly: false, offline: true)
    Issue.record("accepted missing local files")
  } catch let e as StructuredError {
    #expect(e.context.resource == "download_required" && e.message.contains(b.license))
  }
  try t.dir(store.snapshot).file(asset.path, O_CREAT | O_RDWR).write(contentsOf: bytes)
  _ = try store.acquire(defaulted: false, planOnly: false, offline: true)
  do {
    _ = try store.acquire(defaulted: false, planOnly: false, offline: false)
    Issue.record("accepted online local-only request")
  } catch let e as StructuredError { #expect(e.code == .unsupported_capability) }
}

@Test func delayedChangeTimeRechecksShard() throws {
  let t = Sandbox()
  defer { t.clean() }
  let dir = try t.dir(t.hub)
  let f = try dir.file(asset.path, O_CREAT | O_RDWR)
  try f.write(contentsOf: bytes)
  let verified = try VerifiedSnapshot(
    t.hub, t.root, t.hub, Catalog(testAssets: [asset]), ResutEngine.Operation(), false)
  let old = try f.metadata()
  #expect(fchmod(f.fileDescriptor, 0o400) == 0)
  let changed = try f.metadata()
  #expect(old.st_mtimespec.tv_nsec == changed.st_mtimespec.tv_nsec)
  #expect(fingerprint(old) != fingerprint(changed))
  #expect(try verified.isolate(asset.path).hash() == asset.sha256)
  try f.seek(toOffset: 0)
  try f.write(contentsOf: Data(repeating: 0, count: bytes.count))
  #expect(throws: StructuredError.self) { try verified.isolate(asset.path) }
}

@Test func qwenStagedAdmission() throws {
  for turbo in [true, false] {
    let profile = try ModelProfile.image(turbo, counter: { _ in { _ in 0 } }) { _ in
      throw Failure("unexpected load")
    }
    let catalog = profile.catalog
    #expect(catalog.assets.count == (turbo ? 18 : 27))
    #expect(catalog.assets.filter { catalog.runtime($0.path) }.count == (turbo ? 12 : 17))
    #expect(catalog.bundle.localOnly && catalog.bundle.conversion == 3)
    let weights = QwenWeights(catalog)
    #expect(weights.text + weights.transformer + weights.vae == (turbo ? 32_776_906_928 : 32_776_905_832))
    let prompt = 32 * (768 << 10)
    for (w, h) in [(512, 512), (1024, 1024), (2560, 1440)] {
      let m = QwenMemory(w, h)
      let staged = try profile.plan(w, h, (24 << 30) - prompt, .mappedOriginal)
      #expect(staged.resident_bytes == weights.text + weights.vae)
      #expect(staged.peak_bytes >= weights.transformer + weights.vae + m.arena + (4 << 30))
      let buffered = try profile.plan(w, h, 24 << 30, .bufferedOriginal)
      #expect(buffered.peak_bytes == staged.peak_bytes)
      #expect(throws: StructuredError.self) {
        try profile.plan(w, h, staged.peak_bytes - 1, .mappedOriginal)
      }
    }
    #expect(profile.worstPromptBytes == 8191 * (768 << 10))
  }
}

@Test func qwenBandBudget() {
  #expect(QwenMemory(512, 512).band == 128)
  #expect(QwenMemory(1024, 1024).window(0).count <= 64)
  #expect(QwenMemory(2560, 1440).band == 72)
  for w in stride(from: 256, through: 2560, by: 32) {
    for h in stride(from: 256, through: min(2560, 4_194_304 / w), by: 32) {
      let m = QwenMemory(w, h)
      let tile = w * min(h / 4, m.band + 24)
      #expect(m.band > 0 && m.decoder <= 3 << 30)
      for i in stride(from: 0, to: m.rows, by: m.band) {
        let window = m.window(i)
        #expect(window.count == m.window(0).count)
        #expect(
          window.lowerBound <= max(0, i - 12) && window.upperBound >= min(m.rows, i + m.band + 12))
      }
      #expect(m.slots == [4608, 2304, 1152].map { max(w * h * 72, tile * $0) })
      #expect(m.plane == w * h * 288 && m.rgba == w * h * 16)
    }
  }
}
