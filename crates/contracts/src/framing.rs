//! Length-prefixed message boundaries for the local socket.

use std::io::{self, Read, Write};

pub const REQUEST_BYTES: u32 = 64 * 1024;
pub const RESPONSE_BYTES: u32 = 1024 * 1024;
pub const EVENT_BYTES: u32 = 64 * 1024;
pub const CLIENT_HELLO_BYTES: u32 = REQUEST_BYTES;
pub const SERVER_HELLO_BYTES: u32 = RESPONSE_BYTES;

pub const DEFAULT_WAITING_JOBS: u64 = 16;
pub const DEFAULT_CONCURRENT_CONNECTIONS: u64 = 32;
pub const HANDSHAKE_TIMEOUT_MS: u64 = 5_000;
pub const FRAME_TIMEOUT_MS: u64 = 5_000;
pub const RPC_TIMEOUT_MS: u64 = 30_000;
pub const STARTUP_TIMEOUT_MS: u64 = 30_000;
pub const QUEUE_TIMEOUT_MS: u64 = 3_600_000;
pub const JOB_TIMEOUT_MS: u64 = 1_800_000;
pub const DRAIN_TIMEOUT_MS: u64 = 60_000;

/// Returns `None` on clean EOF between frames. A partial frame is an error.
/// The transport owns its deadlines. Discard the connection after a framing error.
pub fn read_frame(reader: &mut impl Read, limit: u32) -> io::Result<Option<Vec<u8>>> {
    let mut prefix = [0; 4];
    loop {
        match reader.read(&mut prefix[..1]) {
            Ok(0) => return Ok(None),
            Ok(_) => break,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        }
    }
    reader.read_exact(&mut prefix[1..])?;
    let size = u32::from_be_bytes(prefix);
    check_length(size, limit)?;
    let mut payload = vec![0; size as usize];
    reader.read_exact(&mut payload)?;
    Ok(Some(payload))
}

pub fn write_frame(writer: &mut impl Write, payload: &[u8], limit: u32) -> io::Result<()> {
    let size = u32::try_from(payload.len()).map_err(|_| invalid_length())?;
    check_length(size, limit)?;
    writer.write_all(&size.to_be_bytes())?;
    writer.write_all(payload)
}

fn check_length(size: u32, limit: u32) -> io::Result<()> {
    if size == 0 || size > limit {
        return Err(invalid_length());
    }
    Ok(())
}

fn invalid_length() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "frame length outside protocol limit",
    )
}

impl Default for crate::ProtocolLimits {
    fn default() -> Self {
        use crate::Positive;
        fn positive(value: u64) -> Positive {
            Positive::new(value).expect("protocol defaults are positive safe integers")
        }

        Self {
            request_bytes: positive(REQUEST_BYTES.into()),
            response_bytes: positive(RESPONSE_BYTES.into()),
            event_bytes: positive(EVENT_BYTES.into()),
            waiting_jobs: positive(DEFAULT_WAITING_JOBS),
            concurrent_connections: positive(DEFAULT_CONCURRENT_CONNECTIONS),
            handshake_timeout_ms: positive(HANDSHAKE_TIMEOUT_MS),
            frame_timeout_ms: positive(FRAME_TIMEOUT_MS),
            rpc_timeout_ms: positive(RPC_TIMEOUT_MS),
            startup_timeout_ms: positive(STARTUP_TIMEOUT_MS),
            queue_timeout_ms: positive(QUEUE_TIMEOUT_MS),
            job_timeout_ms: positive(JOB_TIMEOUT_MS),
            drain_timeout_ms: positive(DRAIN_TIMEOUT_MS),
        }
    }
}
