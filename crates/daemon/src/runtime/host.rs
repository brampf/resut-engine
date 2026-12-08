use std::io;

use crate::{id, local::sysctl, message, positive};
use resut_contracts::*;

pub(super) fn environment() -> io::Result<Environment> {
    fn name<const N: usize>(key: &std::ffi::CStr) -> io::Result<String> {
        let bytes = sysctl::<N>(key)?;
        Ok(
            String::from_utf8_lossy(&bytes[..bytes.iter().position(|&b| b == 0).unwrap_or(N)])
                .into_owned(),
        )
    }
    Ok(Environment {
        os: id("macos"),
        os_version: id(&name::<64>(c"kern.osproductversion")?),
        architecture: id(std::env::consts::ARCH),
        hardware: message(&name::<128>(c"machdep.cpu.brand_string")?),
        memory_bytes: positive(u64::from_ne_bytes(sysctl(c"hw.memsize")?)),
    })
}

pub(super) fn os_memory() -> io::Result<(u32, u64)> {
    let pressure = u32::from_ne_bytes(sysctl(c"kern.memorystatus_vm_pressure_level")?);
    // Darwin xsw_usage begins with total, available and used unsigned 64-bit byte counts.
    let swap = sysctl::<32>(c"vm.swapusage")?;
    Ok((
        pressure,
        u64::from_ne_bytes(swap[16..24].try_into().unwrap()),
    ))
}

pub(super) fn check_pressure() -> Result<(), String> {
    match os_memory() {
        Ok((1, _)) => Ok(()),
        Ok((level, _)) => Err(format!(
            "macOS unified-memory pressure level {level}; free memory and retry"
        )),
        Err(error) => Err(format!(
            "cannot check macOS unified-memory pressure: {error}"
        )),
    }
}

#[cfg(feature = "telemetry")]
pub(super) fn measurements() -> io::Result<Vec<Measurement>> {
    let (pressure, swap) = os_memory()?;
    Ok([
        ("os_memory_pressure_level", Unit::Count, u64::from(pressure)),
        ("os_swap_used_bytes", Unit::Bytes, swap),
    ]
    .into_iter()
    .map(|(metric, unit, value)| Measurement {
        metric: id(metric),
        source: id("macos_sysctl"),
        unit,
        stage: None,
        observation: Observation::Measured {
            value: FiniteNumber::new(value as f64).unwrap(),
            method: MeasurementMethod::Instant {
                clock: Clock::HostMonotonic,
            },
        },
    })
    .collect())
}

#[cfg(feature = "telemetry")]
pub(super) fn process_peak() -> io::Result<u64> {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
    // getrusage writes a complete structure on success. Darwin reports
    // ru_maxrss in bytes, over the lifetime of the calling process.
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } != 0 {
        return Err(io::Error::last_os_error());
    }
    u64::try_from(unsafe { usage.assume_init() }.ru_maxrss).map_err(io::Error::other)
}
