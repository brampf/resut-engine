import Foundation
import ResutContracts

package func validID(_ s: String) -> Bool {
  s.count <= 256
    && s.range(
      of: #"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*\z"#, options: .regularExpression)
      != nil
}
package func resolveBundle(_ source: String, in bundles: [BundleSpec] = BundleSpec.all) throws -> (
  BundleSpec, Bool
) {
  let bad = StructuredError(
    .invalid_input, "expected owner/name or an https://huggingface.co model URL", field: "/source")
  let prefix = "https://huggingface.co/"
  let url = source.hasPrefix(prefix)
  var path = url ? String(source.dropFirst(prefix.count).prefix { $0 != "?" && $0 != "#" }) : source
  if url && path.hasSuffix("/") { path.removeLast() }
  let parts = path.components(separatedBy: "/")
  guard parts.count >= 2,
    parts.allSatisfy({
      $0 != "." && $0 != ".."
        && $0.range(of: #"^[A-Za-z0-9_.-]+\z"#, options: .regularExpression) != nil
    })
  else { throw bad }
  let model = parts.prefix(2).joined(separator: "/")
  guard validID(model),
    parts.count == 2
      || (url
        && ((parts.count == 4 && parts[2] == "tree")
          || (parts.count >= 5 && ["blob", "resolve"].contains(parts[2]))))
  else { throw bad }
  let defaulted = parts.count == 2 || parts[3] == "main"
  guard
    let bundle = bundles.first(where: { $0.model == model && (defaulted || parts[3] == $0.pin) })
  else {
    var e = StructuredError(
      .unsupported_capability, "repository or revision is outside the pinned model catalog",
      field: "/source")
    e.context.supported_models = bundles.map {
      .init($0.model, $0.pin)
    }
    throw e
  }
  return (bundle, defaulted)
}

private func volume(_ path: String) throws -> (device: dev_t, free: UInt64) {
  var url = URL(fileURLWithPath: path)
  while url.path != "/" {
    if let d = try Dir.root(url.path, privateRoot: false) {
      var s = statfs()
      guard fstatfs(d.fd, &s) == 0 else {
        throw storeIO("check disk space")
      }
      return (try d.handle.metadata().st_dev, s.f_bavail * UInt64(s.f_bsize))
    }
    url.deleteLastPathComponent()
  }
  throw failure(.unsafe_path, "no usable store volume")
}
private func missing(_ a: Asset) -> StructuredError {
  failure(.unavailable, "no verified local copy of " + a.path, "download_required", field: a.path)
}
extension Operation {
  func matches(_ file: FileHandle?, _ a: Asset) throws -> Bool {
    guard let file, try file.metadata().st_size == a.bytes else { return false }
    return try hash(file, a) == a.sha256
  }
}
extension ModelStore {
  package func acquire(defaulted: Bool, planOnly: Bool, offline: Bool) throws -> ModelOutput {
    let bundle = catalog.bundle
    if bundle.localOnly && !planOnly && !offline {
      throw failure(
        .unsupported_capability,
        "Network download is disabled. A complete authorized local snapshot is required. "
          + bundle.importHelp, field: "/source")
    }
    let base = try Dir.root(root)
    let stage = try downloads(base, false)?.child("files")
    let entry = try privateEntry(base)
    let store = try volume(root)
    var plan = try DownloadPlan(catalog.manifest(), defaulted: defaulted, free: store.free)
    let converted = try entry?.slots().contains { $0.1 == .bf16 } == true
    let original = try entry?.child("original") != nil
    var complete = false
    if !converted {
      do {
        _ = try shared()
        complete = true
      } catch let e as StructuredError where e.code == .cancelled || e.code == .deadline_exceeded {
        throw e
      } catch {}
    }
    let need = !converted && (!original || complete)
    if !need && !converted {
      plan.conversion_bytes_needed = 1 << 20
      for (path, roles) in catalog.roles where catalog.used(path) {
        plan.conversion_bytes_needed += 1 << 20
        for (k, v) in roles where catalog.active.contains(k) {
          plan.conversion_bytes_needed += UInt64(try catalog.projected(path, v).byteCount())
        }
      }
    }
    let source = try? SnapshotFiles(snapshot, catalog.bundle)
    let cache = try? Dir.root(hub, privateRoot: false)
    var publish = false
    for (i, a) in catalog.assets.enumerated() {
      try op.check()
      let size = UInt64(a.bytes)
      var cached: UInt64 = 0
      var staged: UInt64 = 0
      var transfer: UInt64 = 0
      if need {
        if try complete || op.matches(try? source?.open(a), a) {
          cached = size
        } else if bundle.localOnly {
          if offline {
            throw failure(
              .unavailable, "no verified local copy of " + a.path + ". " + bundle.importHelp,
              "download_required", field: a.path)
          }
          plan.supported = false
          plan.original_bytes_needed += size
        } else {
          publish = true
          let partial = try? stage?.file(String(i))
          if let cache, try op.matches(try? SnapshotFiles.blob(cache, a, catalog.bundle), a) {
            cached = size
          } else {
            if try op.matches(partial, a) {
              staged = size
            } else if offline {
              throw missing(a)
            } else if let partial {
              let n = UInt64(try partial.metadata().st_size)
              if n < size { staged = n }
            }
            transfer = size - staged
            plan.original_bytes_needed += size
          }
        }
      }
      plan.add(a.path, size, a.sha256, cache: cached, staged: staged, transfer: transfer)
    }
    plan.required_free_bytes = plan.conversion_bytes_needed + plan.transfer_bytes
    if publish {
      let target = try volume(hub)
      if target.device != store.device {
        plan.free_bytes = min(plan.free_bytes, target.free)
        plan.required_free_bytes = max(plan.required_free_bytes, plan.original_bytes_needed)
      }
    }
    if planOnly { return .plan(plan) }
    if publish, plan.free_bytes < plan.required_free_bytes, let cache,
      let blobs = try cache.child(repository, secure: false)?.child("blobs", secure: false),
      let locks = try cache.child(".locks", secure: false)?.child(repository, secure: false)
    {
      for a in catalog.assets {
        let lock = try locks.lock(op, a.blob + ".lock", hub: true)
        try withExtendedLifetime(lock) { try blobs.reclaim(a) }
      }
      plan.free_bytes = try min(volume(root).free, volume(hub).free)
    }
    guard plan.free_bytes >= plan.required_free_bytes else {
      throw failure(
        .resource_refused, "insufficient disk space for download and conversions", "disk_space")
    }
    if publish { try publishAssets(offline: offline) }
    let response = try run(
      plan.conversion_bytes_needed > 0 && plan.cache_bytes == 0 && plan.original_bytes_needed == 0
        ? "convert" : "inspect")
    guard response.reply.model?.state == .available else {
      throw StructuredError(
        .unavailable,
        "The verified BF16 source disappeared. Check the pinned snapshot in the shared Hugging Face cache."
      )
    }
    return plan.result(response)
  }
  func publishAssets(offline: Bool, testPort: Int? = nil) throws {
    guard let stage = try downloads(Dir.root(root, create: true), true),
      let cache = try Dir.root(hub, create: true, privateRoot: false)
    else { throw Failure("missing download directory") }
    let stageLock = try stage.lock(op)
    defer { withExtendedLifetime(stageLock) {} }
    let files = try stage.ensure("files")
    let locks = try cache.ensure(".locks", secure: false).ensure(repository, secure: false)
    let repo = try cache.ensure(repository, secure: false)
    let blobs = try repo.ensure("blobs", secure: false)
    let dest = try repo.ensure("snapshots", secure: false).ensure(pin, secure: false)
    let source = try SnapshotFiles(snapshot, catalog.bundle)
    for (i, a) in catalog.assets.enumerated() {
      let lock = try locks.lock(op, a.blob + ".lock", hub: true)
      defer { withExtendedLifetime(lock) {} }
      try op.check()
      try blobs.reclaim(a)
      let conflict = corrupt(
        a.path,
        "an existing shared cache entry conflicts with the pin. Repair it with your cache manager")
      if let existing = try? source.open(a) {
        guard try op.matches(existing, a) else { throw conflict }
        continue
      }
      if let blob = try? SnapshotFiles.blob(cache, a, catalog.bundle) {
        guard try op.matches(blob, a) else { throw conflict }
      } else {
        var s = stat()
        guard fstatat(blobs.fd, a.blob, &s, AT_SYMLINK_NOFOLLOW) != 0, errno == ENOENT else {
          throw conflict
        }
        let index = String(i)
        let f: FileHandle
        if let staged = try? files.file(index), try op.matches(staged, a) {
          f = staged
        } else {
          if offline { throw missing(a) }
          f = try op.fetch(files, index, a, bundle: catalog.bundle, testPort: testPort)
        }
        try f.synchronize()
        try op.check()
        let before = try f.metadata()
        guard fstatat(files.fd, index, &s, AT_SYMLINK_NOFOLLOW) == 0,
          fingerprint(s) == fingerprint(before)
        else { throw conflict }
        if before.st_dev == (try blobs.handle.metadata()).st_dev {
          try files.publish(index, to: blobs, as: a.blob)
        } else {
          let temp = a.blob + ".resutenginev1.incomplete"
          let out = try blobs.file(temp, O_WRONLY | O_CREAT | O_EXCL)
          defer { unlinkat(blobs.fd, temp, 0) }
          try a.check(op.hash(f, a, copy: out))
          try out.synchronize()
          try op.check()
          try blobs.publish(temp, to: blobs, as: a.blob)
          try files.unlink(index)
        }
      }
      try op.check()
      let (parent, leaf) = try dest.parent(a.path, create: true, secure: false)
      if symlinkat(a.link + a.blob, parent.fd, leaf) != 0 {
        guard errno == EEXIST else { throw storeIO("publish " + a.path) }
        guard try op.matches(try? source.open(a), a) else { throw conflict }
      }
      try parent.sync()
    }
    _ = try shared()
    try stage.discard("files")
  }
}
extension Dir {
  func reclaim(_ a: Asset) throws {
    let name = a.blob + ".resutenginev1.incomplete"
    var s = stat()
    if fstatat(fd, name, &s, AT_SYMLINK_NOFOLLOW) != 0 {
      if errno == ENOENT { return }
      throw storeIO("check abandoned Engine copy", field: a.path)
    }
    _ = try file(name)
    try unlink(name)
  }
}
