import CryptoKit
import Foundation
import ResutContracts

func verifiedPNG(_ a: Artifact, _ file: FileHandle) throws -> Data {
  guard (1...64 << 20).contains(a.size_bytes), try file.metadata().st_size == a.size_bytes,
    let data = try file.read(upToCount: a.size_bytes + 1), data.count == a.size_bytes,
    hex(SHA256.hash(data: data)) == a.sha256
  else {
    throw StructuredError(.integrity_failed, "managed artifact length or SHA-256 mismatch")
  }
  return data
}
func removeStage(_ stage: Dir, from parent: Dir, name: String) {
  var current = stat()
  guard let opened = try? stage.handle.metadata(),
    fstatat(parent.fd, name, &current, AT_SYMLINK_NOFOLLOW) == 0,
    current.st_dev == opened.st_dev, current.st_ino == opened.st_ino
  else { return }
  unlinkat(parent.fd, name, AT_REMOVEDIR)
}
func exportPNG(_ a: Artifact, _ file: FileHandle, _ path: String) throws -> IpcResponse {
  func problem(_ code: ErrorCode, _ key: String, _ reason: String) -> StructuredError {
    failure(code, reason, "export_" + key, field: "/command/directory")
  }
  func io(_ code: Int32 = errno) -> StructuredError {
    if [EPERM, EACCES, EROFS].contains(code) {
      return problem(
        .permission_denied, "destination_not_writable",
        "cannot access or write the export destination")
    }
    return problem(
      .execution_failed, "destination_io",
      "export destination I/O failed: " + String(cString: strerror(code)) + " (os error "
        + String(code) + ")")
  }
  func directory(_ parent: Dir, _ name: String) throws -> Dir {
    let fd = openat(parent.fd, name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)
    guard fd >= 0 else { throw io() }
    return Dir(handle: FileHandle(fileDescriptor: fd, closeOnDealloc: true))
  }
  func metadata(_ dir: Dir) throws -> stat {
    var s = stat()
    guard fstat(dir.fd, &s) == 0 else { throw io() }
    return s
  }
  guard path.hasPrefix("/") else {
    throw problem(.unsafe_path, "destination_invalid", "invalid export destination")
  }
  let root = open("/", O_DIRECTORY | O_CLOEXEC)
  guard root >= 0 else { throw io() }
  var d = Dir(handle: FileHandle(fileDescriptor: root, closeOnDealloc: true))
  for part in path.split(separator: "/").map(String.init) {
    guard part != ".", part != ".." else {
      throw problem(
        .unsafe_path, "destination_traversal", "export destination must not contain dot components")
    }
    var s = stat()
    guard fstatat(d.fd, part, &s, AT_SYMLINK_NOFOLLOW) == 0 else {
      if errno == ENOENT {
        throw problem(
          .not_found, "destination_missing", "export destination directory does not exist")
      }
      if errno == ENAMETOOLONG {
        throw problem(
          .unsafe_path, "destination_invalid",
          "export destination path contains an oversized component")
      }
      throw io()
    }
    if s.st_mode & S_IFMT == S_IFLNK {
      throw problem(
        .unsafe_path, "destination_symlink", "export destination path contains a symlink")
    }
    guard s.st_mode & S_IFMT == S_IFDIR else {
      throw problem(
        .unsafe_path, "destination_not_directory",
        "export destination path contains a non-directory component")
    }
    d = try directory(d, part)
  }
  guard try metadata(d).st_uid == geteuid() else {
    throw problem(
      .permission_denied, "destination_not_owned",
      "export destination directory must be owned by the calling user")
  }
  let bytes: Data
  do { bytes = try verifiedPNG(a, file) } catch {
    throw failure(.integrity_failed, "cannot verify the source artifact length and SHA-256", a.id)
  }
  let name = a.sha256 + ".png"
  let temp = ".resut-export-" + UUID().uuidString.lowercased()
  guard mkdirat(d.fd, temp, 0o700) == 0 else {
    throw io()
  }
  let stage = try directory(d, temp)
  defer { removeStage(stage, from: d, name: temp) }
  let metadata = try metadata(stage)
  guard metadata.st_uid == geteuid(), metadata.st_mode & 0o7777 == 0o700 else {
    throw problem(
      .permission_denied, "staging_not_private", "cannot create a private export staging directory")
  }
  if let acl = acl_get_fd_np(stage.fd, ACL_TYPE_EXTENDED) {
    acl_free(UnsafeMutableRawPointer(acl))
    throw problem(
      .permission_denied, "staging_not_private", "cannot create a private export staging directory")
  }
  guard errno == ENOENT || errno == ENOTSUP else { throw io() }
  let fd = openat(stage.fd, "png", O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0o600)
  guard fd >= 0 else { throw io() }
  let f = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
  defer { unlinkat(stage.fd, "png", 0) }
  try bytes.withUnsafeBytes { try f.writeAll($0, onError: io) }
  guard Dir.syncDescriptor(fd) == 0 else { throw io() }
  do {
    try f.seek(toOffset: 0)
    _ = try verifiedPNG(a, f)
  } catch {
    throw failure(.integrity_failed, "cannot verify the written artifact length and SHA-256", a.id)
  }
  guard renameatx_np(stage.fd, "png", d.fd, name, UInt32(RENAME_EXCL)) == 0 else {
    if errno == EEXIST {
      throw problem(.invalid_input, "target_exists", "export target already exists")
    }
    throw io()
  }
  guard fsync(d.fd) == 0 else { throw io() }
  var r = IpcResponse(.artifact_export)
  r.reply.artifact = a
  r.reply.path = name
  return r
}
