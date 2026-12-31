import CryptoKit
import Foundation
import ResutContracts
import Synchronization

func failure(_ code: ErrorCode, _ message: String, _ resource: String? = nil, field: String? = nil)
  -> StructuredError
{
  var e = StructuredError(code, message, field: field)
  e.retryable = code == .unavailable || code == .deadline_exceeded
  e.context.resource = resource
  return e
}
func storeIO(_ action: String, _ number: Int32 = errno, field: String? = nil) -> StructuredError {
  let code: ErrorCode
  switch number {
  case ENOENT: code = .not_found
  case EPERM, EACCES: code = .permission_denied
  case ENOSPC, EDQUOT: code = .resource_refused
  case ELOOP, ENOTDIR: code = .unsafe_path
  default: code = .execution_failed
  }
  return failure(
    code, action + ": " + String(cString: strerror(number)) + " (os error " + String(number) + ")",
    field: field)
}

package func storeError(_ error: Error) -> StructuredError {
  if let e = error as? StructuredError { return e }
  let e = error as NSError
  if let cause = e.userInfo[NSUnderlyingErrorKey] as? NSError { return storeError(cause) }
  if e.domain == NSPOSIXErrorDomain { return storeIO("model store", Int32(clamping: e.code)) }
  if e.domain == NSCocoaErrorDomain {
    switch e.code {
    case NSFileWriteOutOfSpaceError: return storeIO("model store", ENOSPC)
    case NSFileReadNoPermissionError, NSFileWriteNoPermissionError:
      return storeIO("model store", EACCES)
    case NSFileNoSuchFileError, NSFileReadNoSuchFileError: return storeIO("model store", ENOENT)
    default: break
    }
  }
  return failure(.execution_failed, String(describing: error))
}
func corrupt(_ path: String, _ reason: String) -> StructuredError {
  failure(.integrity_failed, path + ": " + reason, field: path)
}
func hex(_ hash: SHA256.Digest) -> String { hash.map { String(format: "%02x", $0) }.joined() }
func fingerprint(_ s: stat) -> Data {
  let m = s.st_mtimespec
  let c = s.st_ctimespec
  let values: [UInt64] = [
    UInt64(UInt32(bitPattern: s.st_dev)), s.st_ino, UInt64(s.st_size),
    UInt64(truncatingIfNeeded: m.tv_sec), UInt64(m.tv_nsec), UInt64(truncatingIfNeeded: c.tv_sec),
    UInt64(c.tv_nsec), UInt64(s.st_mode),
  ]
  return values.withUnsafeBytes { Data($0) }
}
extension FileHandle {
  func metadata() throws -> stat {
    var s = stat()
    guard fstat(fileDescriptor, &s) == 0 else {
      throw storeIO("stat file")
    }
    return s
  }
  var localAPFS: Bool {
    var s = statfs()
    return fstatfs(fileDescriptor, &s) == 0 && s.f_flags & UInt32(MNT_LOCAL) != 0
      && withUnsafeBytes(of: s.f_fstypename) { $0.prefix(5).elementsEqual("apfs\0".utf8) }
  }
}
package final class Cancellation: Sendable {
  @TaskLocal package static var loading: Cancellation?
  package func check() throws {
    if requested { throw failure(.cancelled, "model load cancelled") }
  }
  package init() {}
  private let flag = Atomic(false)
  package func cancel() { flag.store(true, ordering: .relaxed) }
  package var requested: Bool { flag.load(ordering: .relaxed) }
}
package final class Operation {
  package let cancellation: Cancellation
  package var report: ((ModelOperationEvent) throws -> Void)?
  private var last = -Double.infinity
  private let clock: () -> Double
  private var deadline: Double
  package init(
    cancellation: Cancellation = Cancellation(),
    clock: @escaping () -> Double = { ProcessInfo.processInfo.systemUptime }
  ) {
    self.cancellation = cancellation
    self.clock = clock
    deadline = clock() + 1800
  }
  // URLSession and the speed monitor bound each request. Resume a bounded
  // verification/lock window once the network attempt has ended.
  func transferring(_ body: () throws -> Void) rethrows {
    deadline = .infinity
    defer { deadline = clock() + 1800 }
    try body()
  }
  func check() throws {
    if clock() >= deadline {
      throw failure(.deadline_exceeded, "model operation exceeded 30 minutes")
    }
    if cancellation.requested { throw failure(.cancelled, "model operation cancelled") }
  }
  func progress(_ phase: ModelOperationPhase, _ asset: Asset, _ done: Int) throws {
    try check()
    let now = clock()
    if let report, now - last >= 0.2 {
      try autoreleasepool { try report(.init(phase, asset.path, done, asset.bytes)) }
      last = now
    }
  }
  // Keep progress callbacks ordered. For bulk verification, start the largest
  // shards first and report the first failure in catalog order.
  @TaskLocal static var verifying: (@Sendable (String) -> Void)?
  func verify(_ inputs: [(FileHandle, Asset)]) throws {
    try check()
    guard report == nil, inputs.count > 1, inputs.contains(where: { $0.1.bytes >= 64 << 20 }) else {
      for (file, asset) in inputs { try asset.check(hash(file, asset)) }
      return
    }
    let order = inputs.indices.sorted { inputs[$0].1.bytes > inputs[$1].1.bytes }
    let width = min(3, order.count)
    let first = Mutex<(Int, any Error)?>(nil)
    let until = uptime() + (deadline - clock())
    let observe = Self.verifying
    DispatchQueue.concurrentPerform(iterations: width) { [cancellation] lane in
      let worker = Operation(cancellation: cancellation)
      worker.deadline = until
      for i in stride(from: lane, to: order.count, by: width) {
        let index = order[i]
        let (file, asset) = inputs[index]
        observe?(asset.path)
        do { try asset.check(worker.hash(file, asset)) } catch {
          first.withLock { if index < ($0?.0 ?? Int.max) { $0 = (index, error) } }
        }
      }
    }
    if let error = first.withLock({ $0?.1 }) { throw error }
    try check()
  }

  // The descriptor stays open from verification through publication or isolation.
  func hash(
    _ input: FileHandle, _ asset: Asset, _ phase: ModelOperationPhase = .rehash,
    copy: FileHandle? = nil
  ) throws -> String {
    guard try input.metadata().st_size == asset.bytes else {
      throw corrupt(asset.path, "size mismatch")
    }
    var h = SHA256()
    var n = 0
    try progress(phase, asset, 0)
    try ChunkReader(input).chunks(0..<asset.bytes) { bytes in
      h.update(bufferPointer: bytes)
      try copy?.writeAll(bytes)
      n += bytes.count
      try progress(phase, asset, n)
    }
    guard try input.metadata().st_size == asset.bytes else {
      throw corrupt(asset.path, "size changed")
    }
    return hex(h.finalize())
  }
}

private let unsafe = failure(
  .unsafe_path, "store directories must be owned by the effective user with mode 0700")
private let noFollow = O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK
// All descendants are opened relative to held directory descriptors. The
// only symlinks interpreted are exact Hub spellings checked by SnapshotFiles.
struct Dir {
  let handle: FileHandle
  var fd: Int32 { handle.fileDescriptor }
  @TaskLocal static var syncDescriptor: @Sendable (Int32) -> Int32 = { fsync($0) }
  func sync() throws {
    guard Self.syncDescriptor(fd) == 0 else { throw storeIO("sync directory") }
  }
  func unlink(_ name: String) throws {
    guard unlinkat(fd, name, 0) == 0 || errno == ENOENT else { throw storeIO("remove " + name) }
    try sync()
  }
  static func root(_ path: String, create: Bool = false, privateRoot: Bool = true) throws -> Dir? {
    guard validPath(path), !path.split(separator: "/").contains("..") else {
      throw failure(.unsafe_path, "expected an absolute UTF-8 path without parent traversal")
    }
    let f = open("/", O_DIRECTORY | O_CLOEXEC)
    guard f >= 0 else { throw storeIO("open root") }
    var d = Dir(handle: FileHandle(fileDescriptor: f, closeOnDealloc: true))
    for part in path.split(separator: "/") where part != "." {
      guard let next = try d.child(String(part), create: create, secure: false) else { return nil }
      d = next
    }
    if privateRoot { try d.requirePrivate() }
    return d
  }
  func requirePrivate() throws {
    let s = try handle.metadata()
    guard s.st_uid == geteuid(), s.st_mode & 0o7777 == 0o700 else { throw unsafe }
  }
  func child(_ name: String, create: Bool = false, secure: Bool = true) throws -> Dir? {
    guard !name.isEmpty, !name.contains("/"), name != ".", name != ".." else { throw unsafe }
    var f = openat(fd, name, O_DIRECTORY | noFollow)
    if f < 0 && errno == ENOENT && create {
      if mkdirat(fd, name, 0o700) == 0 {
        try sync()
      } else if errno != EEXIST {
        throw storeIO("create directory " + name)
      }
      f = openat(fd, name, O_DIRECTORY | noFollow)
    }
    if f < 0 && errno == ENOENT && !create { return nil }
    guard f >= 0 else { throw storeIO("open directory " + name) }
    let child = Dir(handle: FileHandle(fileDescriptor: f, closeOnDealloc: true))
    if secure { try child.requirePrivate() }
    return child
  }
  func ensure(_ name: String, secure: Bool = true) throws -> Dir {
    guard let child = try child(name, create: true, secure: secure) else { throw unsafe }
    return child
  }
  func parent(_ path: String, create: Bool = false, secure: Bool = true) throws -> (Dir, String) {
    var parts = path.components(separatedBy: "/")
    var d = self
    let name = parts.removeLast()
    guard !name.isEmpty, name != ".", name != ".." else { throw unsafe }
    for part in parts {
      guard let next = try d.child(part, create: create, secure: secure) else {
        throw corrupt(path, "required file is missing")
      }
      d = next
    }
    return (d, name)
  }
  func file(_ path: String, _ flags: Int32 = O_RDONLY, secure: Bool = true) throws -> FileHandle {
    let (d, name) = try parent(path, create: flags & O_CREAT != 0, secure: secure)
    defer { withExtendedLifetime(d) {} }
    let f = openat(d.fd, name, flags | noFollow, 0o600)
    guard f >= 0 else {
      if errno == ENOENT { throw corrupt(path, "required file is missing") }
      throw storeIO("read " + path, field: path)
    }
    let h = FileHandle(fileDescriptor: f, closeOnDealloc: true)
    let s = try h.metadata()
    guard s.st_mode & S_IFMT == S_IFREG,
      !secure
        || (s.st_uid == geteuid() && s.st_nlink == 1
          && [0o400, 0o600].contains(s.st_mode & 0o7777))
    else { throw unsafe }
    return h
  }
  func lock(_ op: Operation, _ name: String = "store.lock", shared: Bool = false, hub: Bool = false)
    throws -> FileHandle
  {
    while true {
      try op.check()
      let h = try file(
        name, (shared && name == "store.lock" ? O_RDONLY : O_RDWR) | O_CREAT, secure: !hub)
      while flock(h.fileDescriptor, (shared ? LOCK_SH : LOCK_EX) | LOCK_NB) != 0 {
        if errno == EINTR { continue }
        guard errno == EWOULDBLOCK else { throw storeIO("acquire lock") }
        if name == "daemon.lock" {
          throw failure(
            .unavailable, "stop the daemon before changing the model store", "daemon_running")
        }
        try op.check()
        if !shared && !hub && flock(h.fileDescriptor, LOCK_SH | LOCK_NB) == 0 {
          throw failure(
            .unavailable,
            "model store is leased for reading; stop the daemon or retry after inspection",
            "store_in_use")
        }
        usleep(50000)
      }
      let held = try h.metadata()
      var current = stat()
      if fstatat(fd, name, &current, AT_SYMLINK_NOFOLLOW) == 0, held.st_dev == current.st_dev,
        held.st_ino == current.st_ino
      {
        return h
      }
      try op.check()
    }
  }
  func publish(_ name: String, to target: Dir, as final: String) throws {
    guard renameatx_np(fd, name, target.fd, final, UInt32(RENAME_EXCL)) == 0 else {
      throw storeIO("publish " + final)
    }
    try target.sync()
    if fd != target.fd { try sync() }
  }
  func discard(_ name: String) throws {
    guard let dir = try child(name) else { return }
    _ = try dir.walk(removing: true)
    guard unlinkat(fd, name, AT_REMOVEDIR) == 0 else { throw storeIO("remove directory " + name) }
    try sync()
  }
  func walk(removing: Bool = false) throws -> Int {
    guard let stream = fdopendir(openat(fd, ".", O_DIRECTORY | O_CLOEXEC)) else {
      throw storeIO("open directory stream")
    }
    defer { closedir(stream) }
    var bytes = 0
    while true {
      errno = 0
      guard let ent = readdir(stream) else {
        if errno != 0 { throw storeIO("read directory") }
        break
      }
      guard
        let name = withUnsafeBytes(
          of: ent.pointee.d_name, { String(bytes: $0.prefix { $0 != 0 }, encoding: .utf8) })
      else { throw unsafe }
      if name == "." || name == ".." || (!removing && name == "store.lock") { continue }
      var s = stat()
      guard fstatat(fd, name, &s, AT_SYMLINK_NOFOLLOW) == 0 else {
        if errno == ENOENT { continue }
        throw storeIO("stat " + name)
      }
      if s.st_mode & S_IFMT == S_IFDIR {
        if removing { try discard(name) } else { bytes += try child(name)?.walk() ?? 0 }
      } else if removing {
        guard unlinkat(fd, name, 0) == 0 else { throw storeIO("remove " + name) }
      } else if s.st_mode & S_IFMT == S_IFREG {
        bytes += Int(s.st_size)
      }
    }
    if removing { try sync() }
    return bytes
  }
}

// One scratch allocation per reader, reused across all projected tensor ranges.
// In-memory isolates are consumed directly, including shared Metal storage.
package final class ChunkReader {
  private static let capacity = 4 << 20
  private let file: FileHandle?
  private let memory: IsolatedFile?
  private let scratch: UnsafeMutableRawPointer?

  init(_ file: FileHandle) {
    self.file = file
    memory = nil
    scratch = .allocate(byteCount: Self.capacity, alignment: 64)
  }
  package init(_ source: IsolatedFile) {
    file = source.clone
    memory = source
    scratch = file == nil ? nil : .allocate(byteCount: Self.capacity, alignment: 64)
  }
  deinit { scratch?.deallocate() }

  static func readInto(
    _ fd: Int32, _ start: Int, _ count: Int, _ p: UnsafeMutableRawPointer
  ) throws {
    var i = 0
    while i < count {
      try Cancellation.loading?.check()
      let n = pread(fd, p + i, min(count - i, 8 << 20), off_t(start + i))
      if n < 0 && errno == EINTR { continue }
      if n < 0 { throw storeIO("read file") }
      guard n > 0 else { throw failure(.integrity_failed, "short file read") }
      i += n
    }
  }

  package func chunks(_ range: Range<Int>, _ consume: (UnsafeRawBufferPointer) throws -> Void)
    throws
  {
    defer { withExtendedLifetime(self) {} }
    guard range.lowerBound >= 0, range.upperBound <= (memory?.size ?? Int.max) else {
      throw Failure("invalid file range")
    }
    for start in stride(from: range.lowerBound, to: range.upperBound, by: Self.capacity) {
      try Cancellation.loading?.check()
      let count = min(Self.capacity, range.upperBound - start)
      if let file, let scratch {
        try Self.readInto(file.fileDescriptor, start, count, scratch)
        try consume(.init(start: scratch, count: count))
      } else if let storage = memory?.storage {
        try consume(.init(start: storage.pointer + start, count: count))
      } else if let owned = memory?.owned {
        try owned.withUnsafeBytes { try consume(.init(rebasing: $0[start..<(start + count)])) }
      } else {
        throw Failure("missing backing")
      }
    }
  }
}

extension FileHandle {
  func writeAll(_ bytes: UnsafeRawBufferPointer) throws {
    try writeAll(bytes) { storeIO("write file", $0) }
  }
  func writeAll(_ bytes: UnsafeRawBufferPointer, onError: (Int32) -> StructuredError) throws {
    defer { withExtendedLifetime(self) {} }
    guard let base = bytes.baseAddress else { return }
    var i = 0
    while i < bytes.count {
      let n = Darwin.write(fileDescriptor, base + i, bytes.count - i)
      if n < 0 && errno == EINTR { continue }
      guard n > 0 else { throw onError(n == 0 ? EIO : errno) }
      i += n
    }
  }
}
