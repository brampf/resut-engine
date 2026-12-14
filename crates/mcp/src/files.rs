use std::{
    fs::File,
    io::{self, Read},
    os::unix::{ffi::OsStrExt, fs::MetadataExt},
    path::Path,
};

use resut_contracts::Artifact;
use rustix::{
    fs::{self, Mode, OFlags},
    process::geteuid,
};
use sha2::{Digest, Sha256};

const READ: OFlags = OFlags::RDONLY
    .union(OFlags::CLOEXEC)
    .union(OFlags::NOFOLLOW)
    .union(OFlags::NONBLOCK);
const DIRECTORY: OFlags = READ.union(OFlags::DIRECTORY);

fn denied() -> io::Error {
    io::ErrorKind::PermissionDenied.into()
}

fn owned(file: &File, regular: bool) -> io::Result<()> {
    let info = file.metadata()?;
    // An open snapshot may have zero links after an atomic replacement.
    if info.uid() != geteuid().as_raw()
        || info.mode() & 0o022 != 0
        || (regular && (!info.is_file() || info.nlink() > 1))
    {
        return Err(denied());
    }
    Ok(())
}

pub fn root(path: &Path) -> io::Result<File> {
    let bytes = path.as_os_str().as_bytes();
    if path.to_str().is_none() || !path.is_absolute() || bytes.len() < 2 {
        return Err(denied());
    }
    let mut parent = File::from(fs::open("/", DIRECTORY, Mode::empty())?);
    for name in bytes[1..].split(|byte| *byte == b'/') {
        if matches!(name, b"" | b"." | b"..") {
            return Err(denied());
        }
        parent = fs::openat(
            &parent,
            std::ffi::OsStr::from_bytes(name),
            DIRECTORY,
            Mode::empty(),
        )?
        .into();
    }
    owned(&parent, false)?;
    Ok(parent)
}

pub fn directory(parent: &File, name: &str) -> io::Result<File> {
    let file = File::from(fs::openat(parent, name, DIRECTORY, Mode::empty())?);
    owned(&file, false)?;
    Ok(file)
}

fn file(parent: &File, name: &str) -> io::Result<File> {
    let file = File::from(fs::openat(parent, name, READ, Mode::empty())?);
    owned(&file, true)?;
    Ok(file)
}

pub fn read(parent: &File, name: &str, max: usize) -> io::Result<Vec<u8>> {
    let file = file(parent, name)?;
    let mut bytes = Vec::new();
    file.take(max as u64 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > max {
        return Err(io::ErrorKind::FileTooLarge.into());
    }
    Ok(bytes)
}

// The caller has validated the portable path and authorizes this exact
// manifest entry. No file contents or host filenames leave this function.
pub fn verify(parent: &File, path: &str, artifact: &Artifact) -> io::Result<()> {
    let mut current = parent.try_clone()?;
    let mut components = path.split('/').peekable();
    while let Some(name) = components.next() {
        if components.peek().is_some() {
            current = directory(&current, name)?;
            continue;
        }
        let file = file(&current, name)?;
        let size = artifact.size_bytes.get();
        if file.metadata()?.len() != size {
            break;
        }
        let mut digest = Sha256::new();
        let mut reader = file.take(size + 1);
        let mut buffer = [0; 32 * 1024];
        let mut count = 0;
        loop {
            let read = reader.read(&mut buffer)?;
            if read == 0 {
                break;
            }
            digest.update(&buffer[..read]);
            count += read as u64;
        }
        let hash: String = digest
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        if count == size && hash == artifact.sha256.as_str() {
            return Ok(());
        }
    }
    Err(io::ErrorKind::InvalidData.into())
}
