use std::{fs::File, os::unix::fs::MetadataExt};

use crate::{Failure, Result};

pub(crate) struct Volume {
    pub free_bytes: u64,
    device: u64,
    clones: bool,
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
            clones: supports_clones(directory),
        })
    }

    pub fn copies_from(&self, source: Option<&File>) -> Result<bool> {
        // A missing source here will be downloaded into store staging.
        let device = match source {
            Some(file) => file
                .metadata()
                .map_err(|error| Failure::io("identify model asset volume", error))?
                .dev(),
            None => self.device,
        };
        Ok(self.needs_copy(device))
    }

    fn needs_copy(&self, device: u64) -> bool {
        !self.clones || device != self.device
    }
}

#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
fn supports_clones(directory: &File) -> bool {
    use std::{mem::size_of, os::fd::AsRawFd};

    #[repr(C)]
    struct VolumeCapabilities {
        length: u32,
        attrs: libc::vol_capabilities_attr_t,
    }

    let mut request = libc::attrlist {
        bitmapcount: libc::ATTR_BIT_MAP_COUNT,
        reserved: 0,
        commonattr: 0,
        volattr: libc::ATTR_VOL_INFO | libc::ATTR_VOL_CAPABILITIES,
        dirattr: 0,
        fileattr: 0,
        forkattr: 0,
    };
    let mut response = VolumeCapabilities {
        length: 0,
        attrs: libc::vol_capabilities_attr_t {
            capabilities: [0; 4],
            valid: [0; 4],
        },
    };
    // SAFETY: The live directory descriptor and both buffers remain valid for
    // the call. The reply contains the length and the one requested attribute.
    let result = unsafe {
        libc::fgetattrlist(
            directory.as_raw_fd(),
            (&raw mut request).cast(),
            (&raw mut response).cast(),
            size_of::<VolumeCapabilities>(),
            0,
        )
    };
    let index = libc::VOL_CAPABILITIES_INTERFACES;
    result == 0
        && response.length as usize == size_of::<VolumeCapabilities>()
        && response.attrs.valid[index]
            & response.attrs.capabilities[index]
            & libc::VOL_CAP_INT_CLONE
            != 0
}

#[cfg(not(target_os = "macos"))]
fn supports_clones(_: &File) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copies_are_needed_across_devices_or_on_volumes_without_clones() {
        let mut volume = Volume {
            free_bytes: 0,
            device: 1,
            clones: true,
        };
        assert!(!volume.needs_copy(1));
        assert!(volume.needs_copy(2));
        volume.clones = false;
        assert!(volume.needs_copy(1));
    }
}
