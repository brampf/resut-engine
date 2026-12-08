use std::{
    io::{self, Read, Write},
    os::{fd::AsRawFd, unix::net::UnixStream},
    time::{Duration, Instant},
};

use resut_contracts::{framing, json::decode_object};
use serde::{Serialize, de::DeserializeOwned};

pub(crate) fn after(ms: u64) -> Instant {
    Instant::now() + Duration::from_millis(ms)
}

struct Timed<'a> {
    stream: &'a UnixStream,
    deadline: Option<Instant>,
    started: bool,
}

impl Timed<'_> {
    fn check(&self) -> io::Result<()> {
        self.remaining().map(|_| ())
    }

    fn remaining(&self) -> io::Result<Option<Duration>> {
        self.deadline
            .map(|deadline| {
                deadline
                    .checked_duration_since(Instant::now())
                    .filter(|t| !t.is_zero())
                    .ok_or_else(|| {
                        io::Error::new(io::ErrorKind::TimedOut, "frame deadline exceeded")
                    })
            })
            .transpose()
    }

    fn wait(&self, events: i16) -> io::Result<()> {
        let mut fd = libc::pollfd {
            fd: self.stream.as_raw_fd(),
            events,
            revents: 0,
        };
        loop {
            let timeout = self.remaining()?.map_or(-1, |remaining| {
                remaining
                    .as_millis()
                    .saturating_add(1)
                    .min(i32::MAX as u128) as i32
            });
            // poll observes readiness on this live descriptor. Subsequent
            // nonblocking I/O distinguishes EOF and connection errors.
            match unsafe { libc::poll(&mut fd, 1, timeout) } {
                n if n > 0 => return Ok(()),
                0 => continue,
                _ => {
                    let error = io::Error::last_os_error();
                    if error.kind() != io::ErrorKind::Interrupted {
                        return Err(error);
                    }
                }
            }
        }
    }
}

impl Read for Timed<'_> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        loop {
            self.check()?;
            match self.stream.read(bytes) {
                Ok(n) => {
                    if n > 0 && !self.started {
                        let frame = after(framing::FRAME_TIMEOUT_MS);
                        self.deadline =
                            Some(self.deadline.map_or(frame, |deadline| deadline.min(frame)));
                        self.started = true;
                    }
                    return Ok(n);
                }
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                    self.wait(libc::POLLIN)?
                }
                Err(error) => return Err(error),
            }
        }
    }
}

impl Write for Timed<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        loop {
            self.check()?;
            match self.stream.write(bytes) {
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                    self.wait(libc::POLLOUT)?
                }
                result => return result,
            }
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

pub(crate) fn read<T: DeserializeOwned + Serialize>(
    stream: &UnixStream,
    limit: u32,
    deadline: Option<Instant>,
) -> io::Result<T> {
    stream.set_nonblocking(true)?;
    let bytes = framing::read_frame(
        &mut Timed {
            stream,
            deadline,
            started: false,
        },
        limit,
    )?
    .ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "peer closed before sending a frame",
        )
    })?;
    decode_object(&bytes).map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error))
}

pub(crate) fn write(
    stream: &UnixStream,
    value: &impl Serialize,
    limit: u32,
    deadline: Instant,
) -> io::Result<()> {
    stream.set_nonblocking(true)?;
    framing::write_frame(
        &mut Timed {
            stream,
            deadline: Some(deadline),
            started: true,
        },
        &serde_json::to_vec(value)?,
        limit,
    )
}

/// Lease connections stay open without sending another request. A byte or
/// write-side close ends the ownership, as does the optional deadline.
pub(crate) fn wait_for_close(stream: &UnixStream, deadline: Option<Instant>) -> io::Result<()> {
    match (Timed {
        stream,
        deadline,
        started: true,
    })
    .read(&mut [0; 1])
    {
        Ok(_) => Ok(()),
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::TimedOut | io::ErrorKind::ConnectionReset
            ) =>
        {
            Ok(())
        }
        Err(error) => Err(error),
    }
}
