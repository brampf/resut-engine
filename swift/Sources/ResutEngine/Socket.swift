import Foundation
import ResutContracts

func uptime() -> Double { ProcessInfo.processInfo.systemUptime }
private func transport(_ reason: String, _ code: ErrorCode = .unavailable) -> StructuredError {
  StructuredError(code, "local daemon connection: " + reason)
}
private func systemError(_ n: Int32 = errno) -> StructuredError {
  transport(
    "\(String(cString:strerror(n))) (os error \(n))",
    n == EACCES || n == EPERM ? .permission_denied : .unavailable)
}
let stoppedError = StructuredError(.unavailable, "daemon is stopped; run resut start")
private let denied = transport(
  "Engine paths require private, user-owned directories and files without symlinks",
  .permission_denied)

struct Channel: Sendable {
  let file: FileHandle
  var fd: Int32 { file.fileDescriptor }
  init(_ file: FileHandle) throws {
    self.file = file
    var uid: uid_t = 0
    var gid: gid_t = 0
    guard getpeereid(fd, &uid, &gid) == 0, uid == geteuid() else {
      throw transport("socket peer has a different effective UID", .permission_denied)
    }
    var one: Int32 = 1
    guard setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, 4) == 0,
      fcntl(fd, F_SETFL, O_NONBLOCK) == 0
    else { throw systemError() }
  }
  func waitForClose(until deadline: Double? = nil) throws {
    var byte: UInt8 = 0
    while true {
      if recv(fd, &byte, 1, 0) >= 0 || errno == ECONNRESET { return }
      if errno == EINTR { continue }
      guard errno == EWOULDBLOCK else { throw systemError() }
      let ms = deadline.map { Int32(max(0, ceil(($0 - uptime()) * 1000))) } ?? -1
      if ms == 0 { return }
      var p = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)
      if poll(&p, 1, ms) < 0 && errno != EINTR { throw systemError() }
    }
  }
  var closed: Bool {
    var p = pollfd(fd: fd, events: 0, revents: 0)
    return poll(&p, 1, 0) > 0 && p.revents & Int16(POLLHUP | POLLERR | POLLNVAL) != 0
  }
  private func transfer(_ raw: UnsafeMutableRawBufferPointer, _ writing: Bool, _ end: inout Double)
    throws
  {
    guard let base = raw.baseAddress else { return }
    var i = 0
    while i < raw.count {
      let remaining = end - uptime()
      guard remaining > 0 else { throw transport("frame deadline exceeded", .deadline_exceeded) }
      let n =
        writing ? Darwin.send(fd, base + i, raw.count - i, 0) : recv(fd, base + i, raw.count - i, 0)
      if n > 0 {
        if i == 0 && !writing { end = min(end, uptime() + 5) }
        i += n
      } else if n == 0 {
        throw transport("peer closed before sending a frame")
      } else if errno == EINTR {
        continue
      } else if errno == EWOULDBLOCK {
        var p = pollfd(fd: fd, events: Int16(writing ? POLLOUT : POLLIN), revents: 0)
        if poll(&p, 1, Int32(min(remaining * 1000 + 1, Double(Int32.max)))) < 0 && errno != EINTR {
          throw systemError()
        }
      } else {
        throw systemError()
      }
    }
  }
  func read(limit: Int = 1 << 20, until: Double) throws -> Data {
    var end = until
    var n: UInt32 = 0
    try withUnsafeMutableBytes(of: &n) { try transfer($0, false, &end) }
    let count = Int(n.bigEndian)
    guard count > 0, count <= limit else {
      throw StructuredError(.size_limit_exceeded, "frame length outside protocol limit")
    }
    var data = Data(count: count)
    try data.withUnsafeMutableBytes { try transfer($0, false, &end) }
    return data
  }
  func send<T: Contract>(_ doc: T, until: Double = uptime() + 5) throws {
    let payload = try Wire.encode(doc)
    if let reply = doc as? IpcResponse, reply.reply.kind == .event, payload.count > 65536 {
      throw StructuredError(.size_limit_exceeded, "frame length outside protocol limit")
    }
    var data = withUnsafeBytes(of: UInt32(payload.count).bigEndian) { Data($0) }
    data.append(payload)
    var end = until
    try data.withUnsafeMutableBytes { try transfer($0, true, &end) }
  }
}
extension Dir {
  // Unlike imported weights, service files must be writable and private.
  func serviceFile(_ path: String, _ flags: Int32 = O_RDONLY) throws -> FileHandle {
    let h: FileHandle
    do { h = try file(path, flags) } catch let e as StructuredError where e.code == .unsafe_path {
      throw denied
    }
    guard try h.metadata().st_mode & 0o7777 == 0o600 else { throw denied }
    return h
  }
}
struct Endpoint: Sendable {
  let runtime: String, data: String
  var path: String { runtime + "/s" }
  init(_ env: [String: String] = ProcessInfo.processInfo.environment) throws {
    if let r = env["RESUT_RUNTIME_ROOT"] {
      runtime = r
    } else {
      var temp = [CChar](repeating: 0, count: Int(PATH_MAX))
      guard confstr(_CS_DARWIN_USER_TEMP_DIR, &temp, temp.count) > 1, let p = realpath(temp, nil)
      else { throw denied }
      defer { free(p) }
      runtime = String(cString: p) + "/de.brampf.resut.engine"
    }
    guard env["RESUT_DATA_ROOT"] != nil || env["HOME"]?.hasPrefix("/") == true else { throw denied }
    data =
      env["RESUT_DATA_ROOT"] ?? (env["HOME"] ?? "")
      + "/Library/Application Support/de.brampf.resut.engine"
    guard path.utf8.count < MemoryLayout.size(ofValue: sockaddr_un().sun_path) else {
      throw transport(
        "runtime socket path does not fit sockaddr_un; use a shorter absolute runtime root")
    }
  }
  func dataDirectory() throws -> Dir {
    do {
      guard let dir = try Dir.root(data, create: true) else { throw denied }
      return dir
    } catch { throw denied }
  }
  func directory(_ create: Bool) throws -> Dir? {
    do { return try Dir.root(runtime, create: create) } catch { throw denied }
  }
  private func socketFile() throws -> FileHandle {
    let f = socket(AF_UNIX, SOCK_STREAM, 0)
    guard f >= 0 else { throw systemError() }
    _ = fcntl(f, F_SETFD, FD_CLOEXEC)
    return FileHandle(fileDescriptor: f, closeOnDealloc: true)
  }
  private func address(_ body: (UnsafePointer<sockaddr>, socklen_t) -> Int32) -> Int32 {
    var addr = sockaddr_un()
    addr.sun_family = sa_family_t(AF_UNIX)
    addr.sun_len = UInt8(MemoryLayout<sockaddr_un>.size)
    withUnsafeMutableBytes(of: &addr.sun_path) { $0.copyBytes(from: path.utf8) }
    return withUnsafePointer(to: &addr) { p in
      p.withMemoryRebound(to: sockaddr.self, capacity: 1) {
        body($0, socklen_t(MemoryLayout<sockaddr_un>.size))
      }
    }
  }
  private func existing(_ dir: Dir) throws -> Bool {
    var s = stat()
    if fstatat(dir.fd, "s", &s, AT_SYMLINK_NOFOLLOW) != 0 {
      if errno == ENOENT { return false }
      throw systemError()
    }
    guard s.st_uid == geteuid(), s.st_mode & S_IFMT == S_IFSOCK, s.st_mode & 0o7777 == 0o600 else {
      throw denied
    }
    return true
  }
  func connect() throws -> Channel? {
    guard let dir = try directory(false), try existing(dir) else { return nil }
    let file = try socketFile()
    guard fcntl(file.fileDescriptor, F_SETFL, O_NONBLOCK) == 0 else { throw systemError() }
    if address({ Darwin.connect(file.fileDescriptor, $0, $1) }) != 0 {
      if errno == ENOENT || errno == ECONNREFUSED { return nil }
      guard errno == EINPROGRESS else { throw systemError() }
      var p = pollfd(fd: file.fileDescriptor, events: Int16(POLLOUT), revents: 0)
      guard poll(&p, 1, 5000) > 0 else {
        throw transport("connection deadline exceeded", .deadline_exceeded)
      }
      var error: Int32 = 0
      var len: socklen_t = 4
      guard getsockopt(p.fd, SOL_SOCKET, SO_ERROR, &error, &len) == 0 else { throw systemError() }
      if error == ECONNREFUSED { return nil }
      guard error == 0 else { throw systemError(error) }
    }
    return try Channel(file)
  }
  func measurementGuard() throws -> FileHandle {
    guard let dir = try directory(true) else { throw denied }
    let file = try dir.serviceFile("measurement.lock", O_RDWR | O_CREAT)
    guard flock(file.fileDescriptor, LOCK_EX | LOCK_NB) == 0 else {
      if errno == EWOULDBLOCK {
        throw failure(.unavailable, "model store maintenance is in progress")
      }
      throw failure(.execution_failed, String(cString: strerror(errno)))
    }
    return file
  }
  func held() throws -> Bool {
    guard let dir = try directory(false) else { return false }
    let f = try dir.serviceFile("daemon.lock", O_CREAT | O_RDWR)
    if flock(f.fileDescriptor, LOCK_SH | LOCK_NB) == 0 { return false }
    guard errno == EWOULDBLOCK else { throw systemError() }
    return true
  }
  func listen(_ run: (Int32) throws -> Void) throws {
    guard let dir = try directory(true) else { throw denied }
    let lock = try dir.serviceFile("daemon.lock", O_CREAT | O_RDWR)
    guard flock(lock.fileDescriptor, LOCK_EX | LOCK_NB) == 0 else {
      throw transport("daemon lock is held")
    }
    defer { withExtendedLifetime(lock) {} }
    if try existing(dir) {
      guard try connect() == nil, unlinkat(dir.fd, "s", 0) == 0 else { throw denied }
    }
    let file = try socketFile()
    let fd = file.fileDescriptor
    defer { withExtendedLifetime(file) {} }
    guard address({ Darwin.bind(fd, $0, $1) }) == 0 else { throw systemError() }
    var s = stat()
    guard fstatat(dir.fd, "s", &s, AT_SYMLINK_NOFOLLOW) == 0, s.st_mode & S_IFMT == S_IFSOCK else {
      throw denied
    }
    defer {
      var now = stat()
      if fstatat(dir.fd, "s", &now, AT_SYMLINK_NOFOLLOW) == 0, now.st_ino == s.st_ino,
        now.st_dev == s.st_dev
      {
        unlinkat(dir.fd, "s", 0)
      }
    }
    guard fchmodat(dir.fd, "s", 0o600, AT_SYMLINK_NOFOLLOW) == 0, Darwin.listen(fd, 64) == 0,
      fcntl(fd, F_SETFL, O_NONBLOCK) == 0
    else { throw systemError() }
    try run(fd)
  }
}
