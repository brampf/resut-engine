use std::{fs::File, os::unix::fs::MetadataExt};

use crate::{Failure, Result};

pub(crate) struct Volume {
    pub free_bytes: u64,
    pub device: u64,
}

impl Volume {
    pub fn read(directory: &File) -> Result<Self> {
        let stat = rustix::fs::fstatvfs(directory)
            .map_err(|error| Failure::io("check free disk space", error))?;
        let device = directory
            .metadata()
            .map_err(|error| Failure::io("identify model store volume", error))?
            .dev();
        Ok(Self {
            free_bytes: stat.f_bavail.saturating_mul(stat.f_frsize),
            device,
        })
    }
}
