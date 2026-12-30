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
func exportPNG(_ a: Artifact, _ file: FileHandle, _ path: String) throws -> IpcResponse {
  func problem(_ code: ErrorCode, _ key: String, _ reason: String) -> StructuredError {
    failure(code, reason, "export_" + key, field: "/command/directory")
  }
  guard path.hasPrefix("/") else {
    throw problem(.unsafe_path, "destination_invalid", "invalid export destination")
  }
  let root = open("/", O_DIRECTORY | O_CLOEXEC)
  guard root >= 0 else { throw Failure("cannot open root") }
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
      throw problem(
        .permission_denied, "destination_not_writable",
        "cannot access or write the export destination")
    }
    if s.st_mode & S_IFMT == S_IFLNK {
      throw problem(
        .unsafe_path, "destination_symlink", "export destination path contains a symlink")
    }
    guard let next = try? d.child(part, secure: false) else {
      throw problem(
        .unsafe_path, "destination_not_directory",
        "export destination path contains a non-directory component")
    }
    d = next
  }
  guard try d.handle.metadata().st_uid == geteuid() else {
    throw problem(
      .permission_denied, "destination_not_owned",
      "export destination directory must be owned by the calling user")
  }
  let bytes = try verifiedPNG(a, file)
  let name = a.sha256 + ".png"
  let temp = ".resut-export-" + UUID().uuidString.lowercased()
  guard mkdirat(d.fd, temp, 0o700) == 0 else {
    throw problem(
      .permission_denied, "destination_not_writable",
      "cannot access or write the export destination")
  }
  defer { unlinkat(d.fd, temp, AT_REMOVEDIR) }
  guard let stage = try d.child(temp) else { throw Failure("missing export stage") }
  if let acl = acl_get_fd_np(stage.fd, ACL_TYPE_EXTENDED) {
    acl_free(UnsafeMutableRawPointer(acl))
    throw problem(
      .unsafe_path, "staging_not_private", "cannot create a private export staging directory")
  }
  guard errno == ENOENT || errno == ENOTSUP else { throw Failure("cannot check export ACL") }
  let f = try stage.file("png", O_RDWR | O_CREAT | O_EXCL)
  defer { unlinkat(stage.fd, "png", 0) }
  try f.write(contentsOf: bytes)
  try f.synchronize()
  try f.seek(toOffset: 0)
  _ = try verifiedPNG(a, f)
  guard renameatx_np(stage.fd, "png", d.fd, name, UInt32(RENAME_EXCL)) == 0 else {
    if errno == EEXIST {
      throw problem(.invalid_input, "target_exists", "export target already exists")
    }
    throw problem(.execution_failed, "destination_io", "export destination I/O failed")
  }
  guard fsync(d.fd) == 0 else { throw Failure("cannot sync export directory") }
  var r = IpcResponse(.artifact_export)
  r.reply.artifact = a
  r.reply.path = name
  return r
}
