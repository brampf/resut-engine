use std::{
    env,
    fs::{self, File, TryLockError},
    io, mem,
    os::{
        fd::AsRawFd,
        unix::{
            ffi::{OsStrExt, OsStringExt},
            fs::{FileTypeExt, MetadataExt, PermissionsExt},
            net::{UnixListener, UnixStream},
        },
    },
    path::{Component, Path, PathBuf},
};

use rustix::{
    fs::{self as at, Mode, OFlags},
    process::geteuid,
};

const NAMESPACE: &str = "de.brampf.resut.engine";
pub(crate) const DIRECTORY: OFlags = OFlags::RDONLY
    .union(OFlags::DIRECTORY)
    .union(OFlags::NOFOLLOW)
    .union(OFlags::CLOEXEC);
pub(crate) const READ: OFlags = OFlags::RDONLY
    .union(OFlags::NOFOLLOW)
    .union(OFlags::CLOEXEC)
    .union(OFlags::NONBLOCK);

fn unsafe_path() -> io::Error {
    io::Error::new(
        io::ErrorKind::PermissionDenied,
        "Engine paths require private, user-owned directories and files without symlinks",
    )
}

pub(crate) fn directory(path: &Path, create: bool) -> io::Result<File> {
    if !path.is_absolute() || path.to_str().is_none() {
        return Err(unsafe_path());
    }
    let mut parent: File = at::open("/", DIRECTORY, Mode::empty())?.into();
    for component in path.components() {
        let name = match component {
            Component::RootDir => continue,
            Component::Normal(name) => name,
            _ => return Err(unsafe_path()),
        };
        let open = || {
            at::openat(&parent, name, DIRECTORY, Mode::empty()).map_err(|error| match error {
                rustix::io::Errno::NOTDIR | rustix::io::Errno::LOOP => unsafe_path(),
                error => error.into(),
            })
        };
        let next = match open() {
            Err(error) if error.kind() == io::ErrorKind::NotFound && create => {
                match at::mkdirat(&parent, name, Mode::from_bits_truncate(0o700)) {
                    Ok(()) => parent.sync_all()?,
                    Err(rustix::io::Errno::EXIST) => {}
                    Err(error) => return Err(error.into()),
                }
                open()?
            }
            result => result?,
        };
        parent = next.into();
    }
    private(&parent.metadata()?, 0o700)?;
    Ok(parent)
}

fn private(metadata: &fs::Metadata, mode: u32) -> io::Result<()> {
    if metadata.uid() != geteuid().as_raw() || metadata.mode() & 0o7777 != mode {
        return Err(unsafe_path());
    }
    Ok(())
}

pub(crate) fn private_file(file: &File) -> io::Result<()> {
    let metadata = file.metadata()?;
    if !metadata.is_file() || metadata.nlink() != 1 {
        return Err(unsafe_path());
    }
    private(&metadata, 0o600)
}

fn socket_type(path: &Path) -> io::Result<()> {
    let metadata = fs::symlink_metadata(path)?;
    if !metadata.file_type().is_socket() {
        return Err(unsafe_path());
    }
    private(&metadata, 0o600)
}

fn user_temp() -> io::Result<PathBuf> {
    let mut bytes = vec![0; libc::PATH_MAX as usize];
    // confstr writes at most the length of the supplied buffer, including NUL.
    let length = unsafe {
        libc::confstr(
            libc::_CS_DARWIN_USER_TEMP_DIR,
            bytes.as_mut_ptr().cast(),
            bytes.len(),
        )
    };
    if length <= 1 || length > bytes.len() || bytes[length - 1] != 0 {
        return Err(io::Error::other(
            "cannot resolve the macOS per-user temporary directory",
        ));
    }
    bytes.truncate(length - 1);
    Ok(fs::canonicalize(PathBuf::from(std::ffi::OsString::from_vec(bytes)))?.join(NAMESPACE))
}

pub(crate) fn data_root() -> io::Result<PathBuf> {
    if let Some(path) = env::var_os("RESUT_DATA_ROOT") {
        return Ok(path.into());
    }
    let home = env::var_os("HOME")
        .filter(|p| Path::new(p).is_absolute())
        .ok_or_else(|| io::Error::other("HOME must be absolute"))?;
    Ok(resut_model_store::default_root(Path::new(&home)))
}

pub(crate) struct Endpoint(PathBuf);

impl Endpoint {
    pub fn from_env() -> io::Result<Self> {
        let root = match env::var_os("RESUT_RUNTIME_ROOT") {
            Some(path) => PathBuf::from(path),
            None => user_temp()?,
        };
        // sockaddr_un is a C structure whose all-zero representation is valid.
        let address: libc::sockaddr_un = unsafe { mem::zeroed() };
        if root.join("s").as_os_str().as_bytes().len() >= address.sun_path.len() {
            return Err(io::Error::other(
                "runtime socket path does not fit sockaddr_un; use a shorter absolute runtime root",
            ));
        }
        Ok(Self(root))
    }

    pub fn validate_root(&self) -> io::Result<()> {
        match directory(&self.0, false) {
            Ok(_) => Ok(()),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(error),
        }
    }

    pub fn connect(&self) -> io::Result<UnixStream> {
        directory(&self.0, false)?;
        let path = self.0.join("s");
        socket_type(&path)?;
        let stream = UnixStream::connect(path)?;
        authenticate(&stream)?;
        Ok(stream)
    }

    pub fn measurement_guard(&self, exclusive: bool) -> io::Result<File> {
        let dir = directory(&self.0, true)?;
        let flags =
            OFlags::RDWR | OFlags::CREATE | OFlags::NOFOLLOW | OFlags::CLOEXEC | OFlags::NONBLOCK;
        let file = File::from(at::openat(
            &dir,
            "measurement.lock",
            flags,
            Mode::from_bits_truncate(0o600),
        )?);
        private_file(&file)?;
        let result = if exclusive {
            file.try_lock()
        } else {
            file.try_lock_shared()
        };
        result.map_err(io::Error::from)?;
        Ok(file)
    }

    pub fn daemon_guard(&self, exclusive: bool) -> io::Result<File> {
        let dir = directory(&self.0, true)?;
        let flags =
            OFlags::RDWR | OFlags::CREATE | OFlags::NOFOLLOW | OFlags::CLOEXEC | OFlags::NONBLOCK;
        let lock: File =
            at::openat(&dir, "daemon.lock", flags, Mode::from_bits_truncate(0o600))?.into();
        private_file(&lock)?;
        let result = if exclusive {
            lock.try_lock()
        } else {
            lock.try_lock_shared()
        };
        result.map_err(|error| match error {
            TryLockError::WouldBlock => {
                io::Error::new(io::ErrorKind::AddrInUse, "daemon lock is held")
            }
            TryLockError::Error(error) => error,
        })?;
        Ok(lock)
    }

    pub fn listen(&self) -> io::Result<Listener> {
        let lock = self.daemon_guard(true)?;
        let dir = directory(&self.0, false)?;
        let path = self.0.join("s");
        match self.connect() {
            Ok(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::AddrInUse,
                    "trusted daemon is already listening",
                ));
            }
            Err(error) if error.kind() == io::ErrorKind::ConnectionRefused => {
                socket_type(&path)?;
                at::unlinkat(&dir, "s", at::AtFlags::empty())?;
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
        let socket = UnixListener::bind(&path)?;
        let listener = Listener {
            socket,
            dir,
            _lock: lock,
        };
        fs::set_permissions(path, fs::Permissions::from_mode(0o600))?;
        listener.socket.set_nonblocking(true)?;
        Ok(listener)
    }
}

pub(crate) struct Listener {
    pub socket: UnixListener,
    dir: File,
    _lock: File,
}

impl Drop for Listener {
    fn drop(&mut self) {
        let _ = at::unlinkat(&self.dir, "s", at::AtFlags::empty());
    }
}

pub(crate) fn authenticate(stream: &UnixStream) -> io::Result<()> {
    let (mut uid, mut gid) = (0, 0);
    // Peer credential outputs are valid writable scalars and the socket is live.
    if unsafe { libc::getpeereid(stream.as_raw_fd(), &mut uid, &mut gid) } != 0 {
        return Err(io::Error::last_os_error());
    }
    if uid != geteuid().as_raw() {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "socket peer has a different effective UID",
        ));
    }
    Ok(())
}

pub(crate) fn closed(stream: &UnixStream) -> bool {
    let mut fd = libc::pollfd {
        fd: stream.as_raw_fd(),
        events: 0,
        revents: 0,
    };
    // poll observes hangup without consuming data or treating the client half-close as a command.
    unsafe {
        libc::poll(&mut fd, 1, 0);
    }
    fd.revents & (libc::POLLHUP | libc::POLLERR | libc::POLLNVAL) != 0
}

pub(crate) fn sysctl<const N: usize>(name: &std::ffi::CStr) -> io::Result<[u8; N]> {
    let mut value = [0; N];
    let mut size = N;
    // Only integer scalars and byte buffers are passed by callers.
    let result = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            value.as_mut_ptr().cast(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if result != 0 {
        return Err(io::Error::last_os_error());
    }
    if size > N {
        return Err(io::Error::other("sysctl returned an invalid size"));
    }
    Ok(value)
}

pub(crate) fn daemon_log() -> io::Result<File> {
    let dir = directory(&data_root()?, true)?;
    let flags = OFlags::CREATE
        | OFlags::APPEND
        | OFlags::WRONLY
        | OFlags::NOFOLLOW
        | OFlags::CLOEXEC
        | OFlags::NONBLOCK;
    let file = File::from(at::openat(
        &dir,
        "daemon.log",
        flags,
        Mode::from_bits_truncate(0o600),
    )?);
    private_file(&file)?;
    Ok(file)
}

pub(crate) fn startup_pending(endpoint: &Endpoint) -> io::Result<bool> {
    let check = || -> io::Result<bool> {
        let dir = directory(&endpoint.0, false)?;
        let file = File::from(at::openat(&dir, "daemon.lock", READ, Mode::empty())?);
        private_file(&file)?;
        match file.try_lock_shared() {
            Ok(()) => Ok(false),
            Err(TryLockError::WouldBlock) => Ok(true),
            Err(TryLockError::Error(error)) => Err(error),
        }
    };
    match check() {
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        result => result,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offline_mutations_share_the_stopped_endpoint_guard() {
        let temp = tempfile::tempdir().unwrap();
        let endpoint = Endpoint(temp.path().canonicalize().unwrap().join("r"));
        let first = endpoint.daemon_guard(false).unwrap();
        let second = endpoint.daemon_guard(false).unwrap();
        assert_eq!(
            endpoint.daemon_guard(true).unwrap_err().kind(),
            io::ErrorKind::AddrInUse
        );
        drop((first, second));
        let running = endpoint.daemon_guard(true).unwrap();
        assert_eq!(
            endpoint.daemon_guard(false).unwrap_err().kind(),
            io::ErrorKind::AddrInUse
        );
        drop(running);
        assert!(endpoint.daemon_guard(false).is_ok());
    }
}
