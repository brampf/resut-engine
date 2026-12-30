import CryptoKit
import Foundation
import Metal
import ResutMetal

// Only an unlinked clone may be mapped. On volumes without cloning, finish
// reading into owned memory before parsing, hashing or exposing any bytes.
struct IsolatedFile {
  let clone: FileHandle?
  private let owned: Data?
  let size: Int
  let identity: String
  let canReuse: Bool
  init(_ url: URL, expectedSize: Int? = nil, buffered: Bool = false) throws {
    let source = try FileHandle(forReadingFrom: url)
    let fd = source.fileDescriptor
    defer { try? source.close() }
    func stamp() throws -> (size: Int, stable: String, change: String) {
      var s = stat()
      guard fstat(fd, &s) == 0, (s.st_mode & S_IFMT) == S_IFREG,
        s.st_size > 0, s.st_size < Int.max - 65536,
        expectedSize == nil || expectedSize == Int(s.st_size)
      else { throw Failure("invalid size or file type for " + url.lastPathComponent) }
      let m = s.st_mtimespec
      let c = s.st_ctimespec
      let b = s.st_birthtimespec
      return (
        Int(s.st_size),
        "\(s.st_dev):\(s.st_ino):\(s.st_gen):\(s.st_size):\(b.tv_sec):\(b.tv_nsec):\(m.tv_sec):\(m.tv_nsec)",
        "\(c.tv_sec):\(c.tv_nsec)"
      )
    }
    var before = try stamp()
    var volume = statfs()
    let local = fstatfs(fd, &volume) == 0 && volume.f_flags & UInt32(MNT_LOCAL) != 0
    let apfs = withUnsafeBytes(of: volume.f_fstypename) {
      $0.prefix(5).elementsEqual("apfs\0".utf8)
    }
    for attempt in 0...1 {
      let copy = try buffered ? nil : Self.isolate(fd)
      let data = try copy == nil ? Self.read(fd, 0, before.size) : nil
      let after = try stamp()
      guard before.stable == after.stable else { break }
      if before.change != after.change {
        // A metadata-only change gets one fresh isolation, never a receipt hit.
        before = after
        continue
      }
      if let copy, try copy.seekToEnd() != UInt64(before.size) { throw Failure("short clone") }
      clone = copy
      owned = data
      size = before.size
      identity = before.stable + ":" + before.change
      canReuse = attempt == 0 && copy != nil && local && apfs
      return
    }
    throw Failure("file changed while isolating " + url.lastPathComponent)
  }

  private static func isolate(_ fd: Int32) throws -> FileHandle? {
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    guard mkdir(folder.path, 0o700) == 0 else {
      throw Failure("cannot create private clone directory")
    }
    defer { rmdir(folder.path) }
    let dir = open(folder.path, O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)
    guard dir >= 0 else { throw Failure("cannot open clone directory") }
    defer { close(dir) }
    guard fclonefileat(fd, dir, "asset", 0) == 0 else {
      if [EXDEV, ENOTSUP, ENOSYS, EINVAL, EPERM, EACCES].contains(errno) { return nil }
      throw Failure("clone failed (errno \(errno))")
    }
    let copy = openat(dir, "asset", O_RDONLY | O_NOFOLLOW | O_CLOEXEC)
    guard unlinkat(dir, "asset", 0) == 0, copy >= 0 else {
      if copy >= 0 { close(copy) }
      throw Failure("cannot open and unlink clone")
    }
    return FileHandle(fileDescriptor: copy, closeOnDealloc: true)
  }
  private static func read(_ fd: Int32, _ start: Int, _ count: Int) throws -> Data {
    var data = Data(count: count)
    try data.withUnsafeMutableBytes { raw in
      guard let p = raw.baseAddress else { throw Failure("empty read") }
      var i = 0
      while i < count {
        let n = pread(fd, p + i, min(count - i, 8 << 20), off_t(start + i))
        if n < 0 && errno == EINTR { continue }
        guard n > 0 else { throw Failure("short file read") }
        i += n
      }
    }
    return data
  }
  func read(_ start: Int, _ count: Int) throws -> Data {
    guard start >= 0, count > 0, start <= size, count <= size - start else {
      throw Failure("invalid file range")
    }
    if let owned { return owned.subdata(in: start..<(start + count)) }
    guard let clone else { throw Failure("missing backing") }
    return try Self.read(clone.fileDescriptor, start, count)
  }
  func hash() throws -> String {
    if let owned { return digest(owned) }
    var h = SHA256()
    for i in stride(from: 0, to: size, by: 8 << 20) {
      h.update(data: try read(i, min(size - i, 8 << 20)))
    }
    return h.finalize().map { String(format: "%02x", $0) }.joined()
  }
  func buffer(_ gpu: Runtime, readAhead: ReadAhead? = nil, ranges: [Range<Int>] = []) throws
    -> MTLBuffer
  {
    if let clone {
      let file = try Mapping(clone.fileDescriptor, size: size)
      readAhead?.start(file, ranges: ranges)
      return try file.buffer(gpu.device)
    }
    guard let owned else { throw Failure("missing backing") }
    let b = try gpu.buffer(size)
    owned.copyBytes(to: b.contents().assumingMemoryBound(to: UInt8.self), count: size)
    return b
  }
}

struct Asset: Decodable {
  let path: String, bytes: Int, sha256: String
}

// The cache is shared. Only trust receipts in our own private directory.
// One atomic record per pinned digest, keyed by the original descriptor's
// identity on both sides of isolation. Never cache a pathname alone.
struct Receipts {
  private let directory: FileHandle
  init(_ url: URL, snapshot: URL) throws {
    // Resolve the existing parent too, since the receipt directory may be new.
    func canonical(_ path: URL) throws -> URL {
      guard let resolved = realpath(path.path, nil) else {
        throw Failure("cannot resolve directory")
      }
      defer { free(resolved) }
      return URL(fileURLWithPath: String(cString: resolved), isDirectory: true)
    }
    let leaf = url.lastPathComponent
    guard !["", "/", ".", ".."].contains(leaf) else { throw Failure("invalid receipt directory") }
    let parent = try canonical(url.deletingLastPathComponent())
    let target = parent.appendingPathComponent(leaf, isDirectory: true)
    let a = target.pathComponents.map { $0.lowercased() }
    func exclude(_ cache: URL) throws {
      let b = cache.pathComponents.map { $0.lowercased() }
      guard !a.starts(with: b), !b.starts(with: a) else {
        throw Failure("receipts must be outside the model cache")
      }
    }
    try exclude(canonical(snapshot))
    // realpath alone loses intermediate aliases such as current -> snapshots/pin
    // -> external. Walk the link expansions, checking each cache boundary.
    var pending = Array(snapshot.pathComponents.reversed())
    var cursor = URL(fileURLWithPath: "/", isDirectory: true)
    var links = 0
    while let part = pending.popLast() {
      if part == "/" {
        cursor = URL(fileURLWithPath: "/", isDirectory: true)
        continue
      }
      if part == "." { continue }
      if part == ".." {
        cursor.deleteLastPathComponent()
        continue
      }
      let next = cursor.appendingPathComponent(part, isDirectory: true)
      if part.lowercased().hasPrefix("models--") {
        try exclude(cursor)
      }
      var info = stat()
      guard lstat(next.path, &info) == 0 else { throw Failure("cannot inspect snapshot") }
      if info.st_mode & S_IFMT == S_IFLNK {
        links += 1
        guard links <= 40 else { throw Failure("too many snapshot links") }
        let link = try FileManager.default.destinationOfSymbolicLink(atPath: next.path)
        pending.append(contentsOf: (link as NSString).pathComponents.reversed())
      } else {
        cursor = next
      }
    }
    let path = target.path
    if mkdir(path, 0o700) != 0 && errno != EEXIST {
      throw Failure("cannot create receipt directory")
    }
    let fd = open(path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW_ANY | O_CLOEXEC)
    guard fd >= 0 else { throw Failure("cannot open receipt directory") }
    directory = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
    var s = stat()
    guard fstat(fd, &s) == 0, s.st_uid == geteuid(), s.st_mode & 0o077 == 0 else {
      throw Failure("receipt directory must be private")
    }
  }
  @discardableResult
  func authenticate(_ file: IsolatedFile, _ asset: Asset) throws -> Bool {
    defer { withExtendedLifetime(directory) {} }
    let dir = directory.fileDescriptor
    let key = asset.sha256
    guard file.size == asset.bytes, key.count == 64, key.allSatisfy({ $0.isHexDigit }) else {
      throw Failure("invalid asset")
    }
    guard file.canReuse else {
      guard try file.hash() == key else { throw Failure("wrong SHA-256 for " + asset.path) }
      return false
    }
    let name = "klein-" + key + ".receipt"
    let record = Data(("v1 " + key + " " + file.identity).utf8)
    let fd = openat(dir, name, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK)
    if fd >= 0 {
      defer { close(fd) }
      var s = stat()
      if fstat(fd, &s) == 0, s.st_uid == geteuid(), s.st_mode & S_IFMT == S_IFREG,
        s.st_mode & 0o077 == 0,
        s.st_nlink == 1, s.st_size == record.count,
        try FileHandle(fileDescriptor: fd, closeOnDealloc: false).read(upToCount: record.count)
          == record
      {
        return true
      }
    }
    guard try file.hash() == key else { throw Failure("wrong SHA-256 for " + asset.path) }
    let temp = UUID().uuidString
    let out = openat(dir, temp, O_WRONLY | O_CLOEXEC | O_CREAT | O_EXCL, 0o600)
    guard out >= 0 else { throw Failure("cannot create receipt") }
    defer {
      close(out)
      unlinkat(dir, temp, 0)
    }
    try FileHandle(fileDescriptor: out, closeOnDealloc: false).write(contentsOf: record)
    guard renameat(dir, temp, dir, name) == 0 else { throw Failure("cannot publish receipt") }
    return false
  }
}
