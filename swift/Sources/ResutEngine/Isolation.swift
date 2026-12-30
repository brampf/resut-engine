import CryptoKit
import Foundation
import ResutContracts

typealias Failure = WireError

// Only an unlinked clone may be mapped. On volumes without cloning, finish
// reading into owned memory before parsing, hashing or exposing any bytes.
package protocol WeightStorage: AnyObject {
  var pointer: UnsafeMutableRawPointer { get }
}
package typealias AllocateWeights = (Int) throws -> any WeightStorage
package struct IsolatedFile {
  package let storage: (any WeightStorage)?
  package let clone: FileHandle?
  package let owned: Data?
  package let size: Int
  let identity: Data
  let canReuse: Bool
  package init(
    _ url: URL, expectedSize: Int? = nil, buffered: Bool = false, allocate: AllocateWeights? = nil
  ) throws {
    let source = try FileHandle(forReadingFrom: url)
    try self.init(
      source, url.lastPathComponent, expectedSize: expectedSize, buffered: buffered,
      allocate: allocate)
  }
  init(
    _ source: FileHandle, _ label: String, expectedSize: Int? = nil, buffered: Bool = false,
    allocate: AllocateWeights? = nil
  )
    throws
  {
    let fd = source.fileDescriptor
    defer { withExtendedLifetime(source) {} }
    func stamp() throws -> (size: Int, stable: String, change: String, id: Data) {
      var s = stat()
      guard fstat(fd, &s) == 0 else { throw storeIO("stat asset") }
      guard (s.st_mode & S_IFMT) == S_IFREG,
        s.st_size > 0, s.st_size < Int.max - 65536,
        expectedSize == nil || expectedSize == Int(s.st_size)
      else { throw Failure("invalid size or file type for " + label) }
      let m = s.st_mtimespec
      let c = s.st_ctimespec
      let b = s.st_birthtimespec
      return (
        Int(s.st_size),
        "\(s.st_dev):\(s.st_ino):\(s.st_gen):\(s.st_size):\(b.tv_sec):\(b.tv_nsec):\(m.tv_sec):\(m.tv_nsec)",
        "\(c.tv_sec):\(c.tv_nsec)", fingerprint(s)
      )
    }
    var before = try stamp()
    for attempt in 0...1 {
      let copy = try buffered ? nil : Self.isolate(fd)
      let buffer = try copy == nil ? allocate?(before.size) : nil
      if let buffer { try Self.readInto(fd, 0, before.size, buffer.pointer) }
      let data = try copy == nil && buffer == nil ? Self.read(fd, 0, before.size) : nil
      let after = try stamp()
      guard before.stable == after.stable else { break }
      if before.change != after.change {
        // A metadata-only change gets one fresh isolation, never a receipt hit.
        before = after
        continue
      }
      if let copy, try copy.seekToEnd() != UInt64(before.size) { throw Failure("short clone") }
      clone = copy
      storage = buffer
      owned = data
      size = before.size
      identity = before.id
      canReuse = attempt == 0 && copy != nil && source.localAPFS
      return
    }
    throw Failure("file changed while isolating " + label)
  }

  static func canClone(_ file: FileHandle) throws -> Bool {
    try withExtendedLifetime(file) { try isolate(file.fileDescriptor) != nil }
  }
  private static func isolate(_ fd: Int32) throws -> FileHandle? {
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    guard mkdir(folder.path, 0o700) == 0 else {
      throw storeIO("create private clone directory")
    }
    defer { rmdir(folder.path) }
    let dir = open(folder.path, O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)
    guard dir >= 0 else { throw storeIO("open clone directory") }
    defer { close(dir) }
    guard fclonefileat(fd, dir, "asset", 0) == 0 else {
      if [EXDEV, ENOTSUP, ENOSYS, EINVAL, EPERM, EACCES].contains(errno) { return nil }
      throw storeIO("clone file")
    }
    let copy = openat(dir, "asset", O_RDONLY | O_NOFOLLOW | O_CLOEXEC)
    let openError = errno
    guard unlinkat(dir, "asset", 0) == 0 else {
      let error = storeIO("unlink private clone")
      if copy >= 0 { close(copy) }
      throw error
    }
    guard copy >= 0 else { throw storeIO("open private clone", openError) }
    return FileHandle(fileDescriptor: copy, closeOnDealloc: true)
  }
  private static func read(_ fd: Int32, _ start: Int, _ count: Int) throws -> Data {
    var data = Data(count: count)
    try data.withUnsafeMutableBytes { raw in
      guard let p = raw.baseAddress else { throw Failure("empty read") }
      try readInto(fd, start, count, p)
    }
    return data
  }
  private static func readInto(
    _ fd: Int32, _ start: Int, _ count: Int, _ p: UnsafeMutableRawPointer
  ) throws {
    var i = 0
    while i < count {
      let n = pread(fd, p + i, min(count - i, 8 << 20), off_t(start + i))
      if n < 0 && errno == EINTR { continue }
      if n < 0 { throw storeIO("read file") }
      guard n > 0 else { throw Failure("short file read") }
      i += n
    }
  }
  package func read(_ start: Int, _ count: Int) throws -> Data {
    guard start >= 0, count > 0, start <= size, count <= size - start else {
      throw Failure("invalid file range")
    }
    if let storage { return Data(bytes: storage.pointer + start, count: count) }
    if let owned { return owned.subdata(in: start..<(start + count)) }
    guard let clone else { throw Failure("missing backing") }
    return try Self.read(clone.fileDescriptor, start, count)
  }
  package func hash(progress: (Int) throws -> Void = { _ in }) throws -> String {
    var h = SHA256()
    for i in stride(from: 0, to: size, by: 8 << 20) {
      try progress(i)
      let count = min(size - i, 8 << 20)
      if let storage {
        h.update(bufferPointer: UnsafeRawBufferPointer(start: storage.pointer + i, count: count))
      } else {
        h.update(data: try read(i, count))
      }
    }
    try progress(size)
    return hex(h.finalize())
  }
}

// The cache is shared. Only trust receipts in our own private directory.
// One atomic record per pinned digest, keyed by the original descriptor's
// identity on both sides of isolation. Never cache a pathname alone.
package struct Receipts {
  let root: String
  package init(_ url: URL, snapshot: URL) throws {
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
    root = path
    if mkdir(path, 0o700) != 0 && errno != EEXIST {
      throw Failure("cannot create receipt directory")
    }
    let fd = open(path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW_ANY | O_CLOEXEC)
    guard fd >= 0 else { throw Failure("cannot open receipt directory") }
    defer { close(fd) }
    var s = stat()
    guard fstat(fd, &s) == 0, s.st_uid == geteuid(), s.st_mode & 0o077 == 0 else {
      throw Failure("receipt directory must be private")
    }
  }
}
