use std::{
    fs::File,
    io,
    net::Shutdown,
    os::{unix::net::UnixStream, unix::process::CommandExt},
    process::{Command as Process, Stdio},
    thread,
    time::{Duration, Instant},
};

use resut_contracts::{framing::*, json::decode_object_value, *};

use crate::{build_identity, count, failure, local::Endpoint, response, wire};

pub type Result<T> = std::result::Result<T, Box<StructuredError>>;

fn error(code: ErrorCode, message: impl AsRef<str>) -> Box<StructuredError> {
    Box::new(failure(code, message.as_ref()))
}

fn transport(error_value: io::Error) -> Box<StructuredError> {
    let code = match error_value.kind() {
        io::ErrorKind::PermissionDenied => ErrorCode::PermissionDenied,
        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock => ErrorCode::DeadlineExceeded,
        io::ErrorKind::InvalidData => ErrorCode::SizeLimitExceeded,
        _ => ErrorCode::Unavailable,
    };
    error(code, format!("local daemon connection: {error_value}"))
}

fn absent(error: &io::Error) -> bool {
    matches!(
        error.kind(),
        io::ErrorKind::NotFound | io::ErrorKind::ConnectionRefused
    )
}

pub struct Connection {
    socket: UnixStream,
    pub capabilities: Capabilities,
}

impl Connection {
    fn open(socket: UnixStream) -> Result<Self> {
        let version = InterfaceRevision::new(1).unwrap();
        let hello = ClientHello {
            discovery_revision: Revision1::V1,
            ipc: RevisionRange {
                min: version,
                max: version,
            },
        };
        let deadline = wire::after(HANDSHAKE_TIMEOUT_MS);
        if let Err(failure) = wire::write(&socket, &hello, CLIENT_HELLO_BYTES, deadline)
            && !matches!(
                failure.kind(),
                io::ErrorKind::BrokenPipe | io::ErrorKind::ConnectionReset
            )
        {
            return Err(transport(failure));
        }
        let hello: serde_json::Value =
            wire::read(&socket, SERVER_HELLO_BYTES, Some(deadline)).map_err(transport)?;
        if let Ok(IpcResponse {
            reply: Reply::Error { error },
            ..
        }) = decode_object_value(&hello)
        {
            return Err(Box::new(error));
        }
        match decode_object_value(&hello)
            .map_err(|other| error(ErrorCode::IncompatibleVersion, other.to_string()))?
        {
            ServerHello::Compatible {
                capabilities,
                selected_ipc,
            } if selected_ipc == version => Ok(Self {
                socket,
                capabilities: *capabilities,
            }),
            ServerHello::Incompatible {
                error: structured, ..
            } => Err(Box::new(StructuredError {
                error_revision: structured.error_revision,
                code: ErrorCode::IncompatibleVersion,
                message: structured.message,
                retryable: structured.retryable,
                context: structured.context,
            })),
            _ => Err(error(
                ErrorCode::IncompatibleVersion,
                "server selected an unsupported IPC revision",
            )),
        }
    }

    pub fn connect() -> Result<Self> {
        let endpoint = Endpoint::from_env().map_err(transport)?;
        Self::open(endpoint.connect().map_err(|failure| {
            if absent(&failure) {
                error(ErrorCode::Unavailable, "daemon is stopped; run resut start")
            } else {
                transport(failure)
            }
        })?)
    }

    fn send_open(&self, command: Command) -> Result<()> {
        let request = IpcRequest {
            ipc_revision: Revision1::V1,
            command,
        };
        wire::write(
            &self.socket,
            &request,
            REQUEST_BYTES,
            wire::after(FRAME_TIMEOUT_MS),
        )
        .map_err(transport)
    }

    pub fn send(&self, command: Command) -> Result<()> {
        self.send_open(command)?;
        match self.socket.shutdown(Shutdown::Write) {
            // A fast reply may be buffered even after the peer has closed.
            Err(error)
                if error.kind() == io::ErrorKind::NotConnected
                    || error.raw_os_error() == Some(libc::EINVAL) =>
            {
                Ok(())
            }
            result => result.map_err(transport),
        }
    }

    pub fn receive(&self, limit: u32, timeout_ms: Option<u64>) -> Result<Reply> {
        let document: IpcResponse =
            wire::read(&self.socket, limit, timeout_ms.map(wire::after)).map_err(transport)?;
        match document.reply {
            Reply::Error { error } => Err(Box::new(error)),
            reply => Ok(reply),
        }
    }

    fn status(&self, command: Command, timeout_ms: u64) -> Result<DaemonStatus> {
        self.send(command)?;
        daemon_reply(self.receive(RESPONSE_BYTES, Some(timeout_ms))?)
    }
}

fn daemon_reply(reply: Reply) -> Result<DaemonStatus> {
    match reply {
        Reply::Daemon { status } => Ok(status),
        _ => Err(error(
            ErrorCode::IncompatibleVersion,
            "daemon returned an unexpected status response",
        )),
    }
}

fn stopped() -> Result<DaemonStatus> {
    Ok(DaemonStatus {
        state: DaemonState::Stopped,
        engine: build_identity().map_err(transport)?,
        active_job: None,
        waiting_jobs: count(0),
        maintenance_locked: false,
        measurement_lease: None,
    })
}

pub fn status() -> Result<DaemonStatus> {
    let endpoint = Endpoint::from_env().map_err(transport)?;
    match endpoint.connect() {
        Ok(socket) => Connection::open(socket)?.status(Command::Status {}, RPC_TIMEOUT_MS),
        Err(error) if absent(&error) => stopped(),
        Err(error) => Err(transport(error)),
    }
}

pub fn start() -> Result<DaemonStatus> {
    let endpoint = Endpoint::from_env().map_err(transport)?;
    if let Ok(socket) = endpoint.connect() {
        return Connection::open(socket)?.status(Command::Status {}, RPC_TIMEOUT_MS);
    }
    endpoint.validate_root().map_err(transport)?;
    let exe = std::env::current_exe()
        .map_err(transport)?
        .with_file_name("resutd");
    let log = crate::local::daemon_log().map_err(transport)?;
    let mut child = Process::new(exe)
        .arg("--serve-local")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(log)
        .process_group(0)
        .spawn()
        .map_err(transport)?;
    let deadline = wire::after(STARTUP_TIMEOUT_MS);
    let mut last_error = None;
    while Instant::now() < deadline {
        if let Ok(socket) = endpoint.connect() {
            match Connection::open(socket)
                .and_then(|connection| connection.status(Command::Status {}, HANDSHAKE_TIMEOUT_MS))
            {
                Ok(status) => return Ok(status),
                Err(error) => last_error = Some(error),
            }
        }
        if let Some(status) = child.try_wait().map_err(transport)? {
            // Another starter may have acquired the lock but not opened its socket yet.
            if !crate::local::startup_pending(&endpoint).map_err(transport)? {
                return Err(error(
                    ErrorCode::Unavailable,
                    format!(
                        "resutd exited during startup ({status}); see daemon.log in the Engine data root"
                    ),
                ));
            }
        }
        thread::sleep(Duration::from_millis(25));
    }
    Err(last_error.unwrap_or_else(|| {
        error(
            ErrorCode::Unavailable,
            "daemon startup deadline exceeded; see daemon.log in the Engine data root",
        )
    }))
}

pub fn stop() -> Result<DaemonStatus> {
    let endpoint = Endpoint::from_env().map_err(transport)?;
    let socket = match endpoint.connect() {
        Ok(socket) => socket,
        Err(error) if absent(&error) => return stopped(),
        Err(error) => return Err(transport(error)),
    };
    let connection = Connection::open(socket)?;
    let mut status = connection.status(Command::Stop {}, DRAIN_TIMEOUT_MS + FRAME_TIMEOUT_MS)?;
    drop(connection);
    let deadline = wire::after(FRAME_TIMEOUT_MS + 1000);
    while Instant::now() < deadline {
        if !crate::local::startup_pending(&endpoint).map_err(transport)? {
            status.state = DaemonState::Stopped;
            return Ok(status);
        }
        thread::sleep(Duration::from_millis(25));
    }
    Err(error(
        ErrorCode::DeadlineExceeded,
        "daemon did not release its endpoint after draining",
    ))
}

pub fn operation(command: Command) -> Result<IpcResponse> {
    let connection = Connection::connect()?;
    let timeout = if matches!(
        command,
        Command::ModelList { .. } | Command::ModelInspect { .. }
    ) {
        JOB_TIMEOUT_MS
    } else {
        RPC_TIMEOUT_MS
    };
    connection.send(command)?;
    Ok(response(connection.receive(RESPONSE_BYTES, Some(timeout))?))
}

/// Holds the socket open for a lifecycle lease until dropped or expired.
pub struct Lease {
    connection: Connection,
    pub status: DaemonStatus,
}

impl Lease {
    pub fn acquire(command: Command) -> Result<Self> {
        if !matches!(
            command,
            Command::MaintenanceLock {} | Command::MeasurementLock { .. }
        ) {
            return Err(error(
                ErrorCode::InvalidInput,
                "expected a lifecycle lease command",
            ));
        }
        let connection = Connection::connect()?;
        connection.send_open(command)?;
        let status = daemon_reply(connection.receive(RESPONSE_BYTES, Some(RPC_TIMEOUT_MS))?)?;
        Ok(Self { connection, status })
    }

    pub fn wait(self) -> Result<()> {
        wire::wait_for_close(&self.connection.socket, None).map_err(transport)
    }
}

/// Reserve the stopped endpoint against daemon startup during store mutation.
pub fn model_mutation_guard() -> Result<File> {
    let endpoint = Endpoint::from_env().map_err(transport)?;
    endpoint.daemon_guard(false).map_err(|failure| {
        if failure.kind() == io::ErrorKind::AddrInUse {
            let mut denied = error(
                ErrorCode::Unavailable,
                "stop the daemon before changing the model store",
            );
            denied.retryable = true;
            denied.context.resource = Some(crate::id("daemon_running"));
            denied
        } else {
            transport(failure)
        }
    })
}

pub fn verification_cache_root() -> io::Result<std::path::PathBuf> {
    crate::local::data_root()
}
