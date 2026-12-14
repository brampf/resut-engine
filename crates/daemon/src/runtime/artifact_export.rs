use std::{
    fs::File,
    io::{self, Read, Seek},
    os::fd::AsRawFd,
    os::unix::fs::MetadataExt,
};

use resut_contracts::{
    AbsolutePath, Artifact, ErrorCode, Message, PortablePath, Reply, StructuredError,
};
use rustix::{
    fs::{self as at, AtFlags, FileType, Mode, OFlags, RenameFlags},
    io::Errno,
    process::geteuid,
};

use super::{
    jobs::Api,
    store::{filename, verify},
};
use crate::{failure, id, local::DIRECTORY};

pub(super) fn export(artifact: Artifact, mut source: File, path: &AbsolutePath) -> Api<Reply> {
    let name = filename(&artifact.id);
    let path_in_reply = PortablePath::new(name.clone())
        .map_err(|_| integrity(&artifact, "indexed artifact has an invalid export filename"))?;

    // Socket authentication requires the peer's effective UID to equal ours.
    let uid = geteuid().as_raw();
    let destination = open_destination(path, uid)?;
    verify(&mut source, &artifact)
        .and_then(|()| source.rewind())
        .map_err(|_| {
            integrity(
                &artifact,
                "cannot verify the source artifact length and SHA-256",
            )
        })?;

    let stage = Stage::create(&destination, uid)?;
    write_and_publish(&stage, &mut source, &artifact, &name)?;
    drop(stage);
    destination.sync_all().map_err(destination_io)?;
    Ok(Reply::ArtifactExport {
        artifact,
        path: path_in_reply,
    })
}

fn open_destination(path: &AbsolutePath, uid: u32) -> Api<File> {
    let mut parent = File::from(at::open("/", DIRECTORY, Mode::empty()).map_err(directory_error)?);
    for name in path.as_str().split('/').filter(|name| !name.is_empty()) {
        if matches!(name, "." | "..") {
            return Err(destination_error(
                ErrorCode::UnsafePath,
                "export_destination_traversal",
                "export destination must not contain dot components",
            ));
        }
        let next = at::openat(&parent, name, DIRECTORY, Mode::empty()).map_err(|error| {
            // Darwin can report ENOTDIR for a symlink with O_DIRECTORY.
            if error == Errno::LOOP
                || (error == Errno::NOTDIR
                    && at::statat(&parent, name, AtFlags::SYMLINK_NOFOLLOW).is_ok_and(|stat| {
                        FileType::from_raw_mode(stat.st_mode) == FileType::Symlink
                    }))
            {
                return destination_error(
                    ErrorCode::UnsafePath,
                    "export_destination_symlink",
                    "export destination path contains a symlink",
                );
            }
            directory_error(error)
        })?;
        parent = next.into();
    }
    let metadata = parent.metadata().map_err(destination_io)?;
    if metadata.uid() != uid {
        return Err(destination_error(
            ErrorCode::PermissionDenied,
            "export_destination_not_owned",
            "export destination directory must be owned by the calling user",
        ));
    }
    Ok(parent)
}

fn directory_error(error: Errno) -> Box<StructuredError> {
    match error {
        Errno::NOENT => destination_error(
            ErrorCode::NotFound,
            "export_destination_missing",
            "export destination directory does not exist",
        ),
        Errno::NOTDIR => destination_error(
            ErrorCode::UnsafePath,
            "export_destination_not_directory",
            "export destination path contains a non-directory component",
        ),
        Errno::NAMETOOLONG => destination_error(
            ErrorCode::UnsafePath,
            "export_destination_invalid",
            "export destination path contains an oversized component",
        ),
        _ => destination_io(error.into()),
    }
}

fn destination_io(error: io::Error) -> Box<StructuredError> {
    if error.kind() == io::ErrorKind::PermissionDenied || error.raw_os_error() == Some(libc::EROFS)
    {
        destination_error(
            ErrorCode::PermissionDenied,
            "export_destination_not_writable",
            "cannot access or write the export destination",
        )
    } else {
        destination_error(
            ErrorCode::ExecutionFailed,
            "export_destination_io",
            &format!("export destination I/O failed: {error}"),
        )
    }
}

fn destination_error(code: ErrorCode, resource: &str, message: &str) -> Box<StructuredError> {
    let mut error = failure(code, message);
    error.context.field = Some(Message::new("/command/directory".into()).unwrap());
    error.context.resource = Some(id(resource));
    Box::new(error)
}

fn integrity(artifact: &Artifact, message: &str) -> Box<StructuredError> {
    let mut error = failure(ErrorCode::IntegrityFailed, message);
    error.context.resource = Some(artifact.id.clone());
    Box::new(error)
}

// The private stage keeps the verified source name out of reach of other users
// even when the caller's destination allows them to create or rename entries.
struct Stage<'a> {
    destination: &'a File,
    name: String,
    directory: File,
}

impl<'a> Stage<'a> {
    fn create(destination: &'a File, uid: u32) -> Api<Self> {
        let mut random = [0; 16];
        // The buffer is writable for exactly the requested length.
        unsafe { libc::arc4random_buf(random.as_mut_ptr().cast(), random.len()) };
        let name = format!(".resut-export-{:032x}", u128::from_ne_bytes(random));
        at::mkdirat(destination, &name, Mode::from_bits_truncate(0o700))
            .map_err(|error| destination_io(error.into()))?;
        let directory = File::from(
            at::openat(destination, &name, DIRECTORY, Mode::empty())
                .map_err(|error| destination_io(error.into()))?,
        );
        let stage = Self {
            destination,
            name,
            directory,
        };
        let meta = stage.directory.metadata().map_err(destination_io)?;
        if meta.uid() != uid
            || meta.mode() & 0o7777 != 0o700
            || has_acl(&stage.directory).map_err(destination_io)?
        {
            return Err(destination_error(
                ErrorCode::PermissionDenied,
                "export_staging_not_private",
                "cannot create a private export staging directory",
            ));
        }
        Ok(stage)
    }
}

impl Drop for Stage<'_> {
    fn drop(&mut self) {
        if self.directory.metadata().is_ok_and(|opened| {
            at::statat(self.destination, &self.name, AtFlags::SYMLINK_NOFOLLOW).is_ok_and(|named| {
                opened.ino() == named.st_ino && opened.dev() == named.st_dev as u64
            })
        }) {
            let _ = at::unlinkat(self.destination, &self.name, AtFlags::REMOVEDIR);
        }
    }
}

fn has_acl(directory: &File) -> io::Result<bool> {
    // Darwin's extended ACL can grant access despite mode 0700.
    const ACL_TYPE_EXTENDED: libc::c_uint = 0x100;
    unsafe extern "C" {
        fn acl_get_fd_np(fd: libc::c_int, kind: libc::c_uint) -> *mut libc::c_void;
        fn acl_free(acl: *mut libc::c_void) -> libc::c_int;
    }
    // The descriptor stays open and any ACL returned belongs to this call.
    let acl = unsafe { acl_get_fd_np(directory.as_raw_fd(), ACL_TYPE_EXTENDED) };
    if acl.is_null() {
        let error = io::Error::last_os_error();
        return match error.raw_os_error() {
            Some(libc::ENOENT | libc::EOPNOTSUPP) => Ok(false),
            _ => Err(error),
        };
    }
    unsafe { acl_free(acl) };
    Ok(true)
}

fn write_and_publish(
    stage: &Stage<'_>,
    source: &mut File,
    artifact: &Artifact,
    name: &str,
) -> Api<()> {
    let flags = OFlags::RDWR | OFlags::CREATE | OFlags::EXCL | OFlags::NOFOLLOW | OFlags::CLOEXEC;
    let mut output = File::from(
        at::openat(
            &stage.directory,
            "png",
            flags,
            Mode::from_bits_truncate(0o600),
        )
        .map_err(|error| destination_io(error.into()))?,
    );
    let result = (|| {
        io::copy(&mut source.take(artifact.size_bytes.get() + 1), &mut output)
            .and_then(|_| output.sync_all())
            .map_err(destination_io)?;
        verify(&mut output, artifact).map_err(|_| {
            integrity(
                artifact,
                "cannot verify the written artifact length and SHA-256",
            )
        })?;
        at::renameat_with(
            &stage.directory,
            "png",
            stage.destination,
            name,
            RenameFlags::NOREPLACE,
        )
        .map_err(|error| {
            if error == Errno::EXIST {
                destination_error(
                    ErrorCode::InvalidInput,
                    "export_target_exists",
                    "export target already exists",
                )
            } else {
                destination_io(error.into())
            }
        })?;
        Ok(())
    })();
    if result.is_err() {
        let _ = at::unlinkat(&stage.directory, "png", AtFlags::empty());
    }
    result
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        os::unix::fs::{PermissionsExt, symlink},
        path::Path,
        process::Command,
    };

    use resut_contracts::MimeType;

    use super::*;
    use crate::{count, digest};

    fn temp() -> tempfile::TempDir {
        let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../build");
        fs::create_dir_all(&base).unwrap();
        tempfile::tempdir_in(base.canonicalize().unwrap()).unwrap()
    }

    fn absolute(path: &Path) -> AbsolutePath {
        AbsolutePath::new(path.to_str().unwrap().into()).unwrap()
    }

    fn example() -> Artifact {
        Artifact {
            id: id("artifact-fixture"),
            media_type: MimeType::new("image/png".into()).unwrap(),
            size_bytes: count(3),
            sha256: digest(b"png"),
            image: None,
        }
    }

    fn assert_error(error: &StructuredError, code: ErrorCode, resource: &str) {
        assert_eq!(error.code, code, "{error:?}");
        assert_eq!(error.context.resource.as_ref().unwrap().as_str(), resource);
    }

    #[test]
    fn destination_authorization() {
        let root = temp();
        let path = root.path();
        let uid = geteuid().as_raw();
        fs::create_dir(path.join("directory")).unwrap();
        fs::write(path.join("file"), b"").unwrap();
        symlink(path, path.join("link")).unwrap();
        symlink("missing", path.join("dangling")).unwrap();
        for (name, code, reason) in [
            (
                "missing/child",
                ErrorCode::NotFound,
                "export_destination_missing",
            ),
            (
                "file",
                ErrorCode::UnsafePath,
                "export_destination_not_directory",
            ),
            (
                "file/child",
                ErrorCode::UnsafePath,
                "export_destination_not_directory",
            ),
            ("link", ErrorCode::UnsafePath, "export_destination_symlink"),
            (
                "link/directory",
                ErrorCode::UnsafePath,
                "export_destination_symlink",
            ),
            (
                "dangling",
                ErrorCode::UnsafePath,
                "export_destination_symlink",
            ),
            (
                "directory/../directory",
                ErrorCode::UnsafePath,
                "export_destination_traversal",
            ),
            (
                "directory/.",
                ErrorCode::UnsafePath,
                "export_destination_traversal",
            ),
        ] {
            let error = open_destination(&absolute(&path.join(name)), uid).unwrap_err();
            assert_error(&error, code, reason);
        }

        let error = open_destination(&absolute(path), uid ^ 1).unwrap_err();
        assert_error(
            &error,
            ErrorCode::PermissionDenied,
            "export_destination_not_owned",
        );

        let output = path.join("directory");
        let source = path.join("source");
        fs::write(&source, b"png").unwrap();
        fs::set_permissions(&output, fs::Permissions::from_mode(0o500)).unwrap();
        let error = export(example(), File::open(source).unwrap(), &absolute(&output)).unwrap_err();
        assert_error(
            &error,
            ErrorCode::PermissionDenied,
            "export_destination_not_writable",
        );
        assert_eq!(fs::read_dir(output).unwrap().count(), 0);
    }

    #[test]
    fn inherited_acl_cannot_expose_staging() {
        let root = temp();
        let source = root.path().join("source");
        let destination = root.path().join("destination");
        fs::write(&source, b"png").unwrap();
        fs::create_dir(&destination).unwrap();
        assert!(
            Command::new("/bin/chmod")
                .args([
                    "+a",
                    "everyone allow list,search,add_file,delete_child,directory_inherit"
                ])
                .arg(&destination)
                .status()
                .unwrap()
                .success()
        );
        let error = export(
            example(),
            File::open(source).unwrap(),
            &absolute(&destination),
        )
        .unwrap_err();
        assert_error(
            &error,
            ErrorCode::PermissionDenied,
            "export_staging_not_private",
        );
        assert_eq!(fs::read_dir(destination).unwrap().count(), 0);
    }

    #[test]
    fn rejects_source_and_written_integrity_failures() {
        let root = temp();
        let source = root.path().join("source");
        let destination = root.path().join("destination");
        fs::create_dir(&destination).unwrap();
        let path = absolute(&destination);
        let uid = geteuid().as_raw();
        let directory = open_destination(&path, uid).unwrap();
        let artifact = example();
        let name = filename(&artifact.id);

        for bytes in [b"too long".as_slice(), b"bad", b""] {
            fs::write(&source, bytes).unwrap();
            let error = export(artifact.clone(), File::open(&source).unwrap(), &path).unwrap_err();
            assert_error(&error, ErrorCode::IntegrityFailed, artifact.id.as_str());

            // Exercise the post-write check independently of the source check.
            let stage = Stage::create(&directory, uid).unwrap();
            let error =
                write_and_publish(&stage, &mut File::open(&source).unwrap(), &artifact, &name)
                    .unwrap_err();
            assert_error(&error, ErrorCode::IntegrityFailed, artifact.id.as_str());
            drop(stage);
            assert_eq!(fs::read_dir(&destination).unwrap().count(), 0);
        }
    }

    #[test]
    fn exports_once_and_preserves_every_existing_target() {
        let root = temp();
        let source = root.path().join("source");
        fs::write(&source, b"png").unwrap();
        let destination = root.path().join("literal ; dollar $");
        fs::create_dir(&destination).unwrap();
        let path = absolute(&destination);
        let artifact = example();
        let name = filename(&artifact.id);
        let target = destination.join(&name);
        let export_once = || export(artifact.clone(), File::open(&source).unwrap(), &path);
        std::thread::scope(|scope| {
            let concurrent = scope.spawn(export_once);
            let one = export_once();
            let two = concurrent.join().unwrap();
            let (reply, error) = match (one, two) {
                (Ok(reply), Err(error)) | (Err(error), Ok(reply)) => (reply, error),
                other => panic!("expected exactly one successful export: {other:?}"),
            };
            assert_eq!(
                reply,
                Reply::ArtifactExport {
                    path: PortablePath::new(name.clone()).unwrap(),
                    artifact: artifact.clone(),
                }
            );
            assert_error(&error, ErrorCode::InvalidInput, "export_target_exists");
        });
        assert_eq!(fs::read(&target).unwrap(), b"png");
        assert_eq!(fs::read_dir(&destination).unwrap().count(), 1);
        fs::remove_file(&target).unwrap();
        symlink("missing", &target).unwrap();
        assert_error(
            &export_once().unwrap_err(),
            ErrorCode::InvalidInput,
            "export_target_exists",
        );
        assert_eq!(fs::read_link(&target).unwrap(), Path::new("missing"));
        fs::remove_file(&target).unwrap();
        fs::create_dir(&target).unwrap();
        assert_error(
            &export_once().unwrap_err(),
            ErrorCode::InvalidInput,
            "export_target_exists",
        );
        assert!(target.is_dir());
        assert_eq!(fs::read_dir(destination).unwrap().count(), 1);
    }
}
