use std::io::Write;

use std::{fs::File, io::Read};

use resut_contracts::{framing::*, json::decode_object, *};
use resut_daemon::{
    client::{self, Connection},
    failure,
};

const HELP: &str = "\
  resut start|stop|status|capabilities|hardware|--version [--json]
  resut generate --request ABSOLUTE_PATH [--detach | --events jsonl] [--json]
  resut job list [--limit N] [--cursor ID] [--json]
  resut job status|cancel ID [--json]
  resut job wait ID [--events jsonl] [--json]
  resut artifact inspect ID [--json]
  resut artifact export ID --directory ABSOLUTE_DIR [--json]
  resut maintenance status|drain|resume|lock|health [--json]
  resut measurement lock HOLDER --ttl-seconds N [--json]
";

pub(crate) fn help() -> &'static str {
    HELP
}

pub(crate) fn run(args: &[std::ffi::OsString], streaming: &mut bool) -> client::Result<u8> {
    let args = args
        .iter()
        .map(|arg| {
            arg.to_str()
                .ok_or_else(|| invalid("arguments must be UTF-8"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let args = strip_json(&args)?;
    let simple = match args.as_slice() {
        ["start"] => Some(client::start()?),
        ["stop"] => Some(client::stop()?),
        ["status"] => Some(client::status()?),
        ["--version"] => {
            output(&resut_daemon::build_identity().map_err(|error| invalid(&error.to_string()))?)?;
            return Ok(0);
        }
        ["capabilities"] => {
            // A hello only checks existing receipts. Let inventory finish any
            // first verification outside the handshake deadline.
            client::operation(Command::ModelList {
                page: Page {
                    limit: Positive::new(100).unwrap(),
                    cursor: None,
                },
            })?;
            output(&Connection::connect()?.capabilities)?;
            return Ok(0);
        }
        _ => None,
    };
    if let Some(status) = simple {
        output(&status)?;
        return Ok(0);
    }
    match args.as_slice() {
        ["measurement", "lock", holder, "--ttl-seconds", ttl] => {
            let holder = Identifier::new((*holder).into())
                .map_err(|_| invalid("invalid measurement holder"))?;
            let ttl_seconds = ttl
                .parse()
                .ok()
                .and_then(|seconds| MeasurementTtl::new(seconds).ok())
                .ok_or_else(|| invalid("--ttl-seconds must be an integer from 1 to 3600"))?;
            return hold_lease(
                Command::MeasurementLock {
                    holder,
                    ttl_seconds,
                },
                streaming,
            );
        }
        ["maintenance", "lock"] => return hold_lease(Command::MaintenanceLock {}, streaming),
        _ => {}
    }
    let (command, delivery) = match args.as_slice() {
        ["hardware"] => (Command::Hardware {}, None),
        ["maintenance", "status"] => (Command::MaintenanceStatus {}, None),
        ["maintenance", "health"] => (Command::MaintenanceHealth {}, None),
        ["maintenance", "drain"] => (Command::MaintenanceDrain {}, None),
        ["maintenance", "resume"] => (Command::MaintenanceResume {}, None),
        ["generate", rest @ ..] => generate(rest)?,
        ["job", "list", rest @ ..] => (Command::JobList { page: page(rest)? }, None),
        ["job", "status", id] => (
            Command::JobStatus {
                job_id: job_id(id)?,
            },
            None,
        ),
        ["job", "cancel", id] => (
            Command::JobCancel {
                job_id: job_id(id)?,
            },
            None,
        ),
        ["job", "wait", id] => (
            Command::JobWait {
                job_id: job_id(id)?,
                events: false,
            },
            Some(Delivery::Wait),
        ),
        ["job", "wait", id, "--events", "jsonl"] => (
            Command::JobWait {
                job_id: job_id(id)?,
                events: true,
            },
            Some(Delivery::Events),
        ),
        ["artifact", "inspect", id] => (
            Command::ArtifactInspect {
                artifact_id: job_id(id)?,
            },
            None,
        ),
        ["artifact", "export", id, "--directory", directory] => (
            Command::ArtifactExport {
                artifact_id: job_id(id)?,
                directory: AbsolutePath::new((*directory).into())
                    .map_err(|_| invalid("--directory must be an absolute UTF-8 path"))?,
            },
            None,
        ),
        _ => return Err(invalid("unknown or malformed command; see resut --help")),
    };
    if delivery.is_none() {
        let response = client::operation(command)?;
        if let Reply::Daemon { status } = response.reply {
            output(&status)?;
        } else {
            output(&response)?;
        }
        return Ok(0);
    }
    let connection = Connection::connect()?;
    connection.send(command)?;
    loop {
        let events = delivery == Some(Delivery::Events);
        let limit = if events { EVENT_BYTES } else { RESPONSE_BYTES };
        let deadline = (delivery == Some(Delivery::Detach)).then_some(JOB_TIMEOUT_MS);
        match connection.receive(limit, deadline)? {
            Reply::Accepted { submission } if delivery == Some(Delivery::Detach) => {
                output(&submission)?;
                return Ok(0);
            }
            Reply::Result { result } if delivery == Some(Delivery::Wait) => {
                output(&result)?;
                return Ok(result.outcome.exit_code());
            }
            Reply::Event { event } if events => {
                *streaming = true;
                output(&event)?;
                if let Event::Result { result } = event.event {
                    return Ok(result.outcome.exit_code());
                }
            }
            _ => {
                return Err(Box::new(failure(
                    ErrorCode::IncompatibleVersion,
                    "unexpected generation response",
                )));
            }
        }
    }
}

fn hold_lease(command: Command, streaming: &mut bool) -> client::Result<u8> {
    let lease = client::Lease::acquire(command)?;
    output(&lease.status)?;
    std::io::stdout()
        .flush()
        .map_err(|error| Box::new(failure(ErrorCode::ExecutionFailed, &error.to_string())))?;
    *streaming = true;
    lease.wait()?;
    Ok(0)
}

fn strip_json<'a>(args: &[&'a str]) -> client::Result<Vec<&'a str>> {
    let mut kept = Vec::new();
    let mut json = false;
    for &arg in args {
        if arg == "--json" {
            if json {
                return Err(invalid("duplicate --json"));
            }
            json = true;
        } else {
            kept.push(arg);
        }
    }
    Ok(kept)
}

fn generate(args: &[&str]) -> client::Result<(Command, Option<Delivery>)> {
    let mut request = None;
    let mut delivery = None;
    let mut args = args.iter().copied();
    while let Some(arg) = args.next() {
        match arg {
            "--request" if request.is_none() => request = args.next(),
            "--detach" if delivery.is_none() => delivery = Some(Delivery::Detach),
            "--events" if delivery.is_none() && args.next() == Some("jsonl") => {
                delivery = Some(Delivery::Events)
            }
            _ => {
                return Err(invalid(
                    "expected --request FILE and at most one of --detach or --events jsonl",
                ));
            }
        }
    }
    let path = AbsolutePath::new(request.ok_or_else(|| invalid("missing --request"))?.into())
        .map_err(|_| invalid("--request must be an absolute UTF-8 path"))?;
    let mut bytes = Vec::new();
    File::open(path.as_str())
        .and_then(|file| {
            file.take(u64::from(REQUEST_BYTES) + 1)
                .read_to_end(&mut bytes)
        })
        .map_err(|error| {
            Box::new(failure(
                if error.kind() == std::io::ErrorKind::NotFound {
                    ErrorCode::NotFound
                } else {
                    ErrorCode::InvalidInput
                },
                &format!("cannot read request file: {error}"),
            ))
        })?;
    if bytes.len() > REQUEST_BYTES as usize {
        return Err(Box::new(failure(
            ErrorCode::SizeLimitExceeded,
            "request file exceeds 65536 bytes",
        )));
    }
    let request = decode_object(&bytes).map_err(|error| {
        let text = error.to_string();
        let code = if text.starts_with("unknown field") {
            ErrorCode::UnsupportedField
        } else {
            ErrorCode::InvalidInput
        };
        Box::new(failure(code, &text))
    })?;
    let delivery = delivery.unwrap_or(Delivery::Wait);
    Ok((Command::Generate { request, delivery }, Some(delivery)))
}

fn page(args: &[&str]) -> client::Result<Page> {
    let (mut limit, mut cursor) = (None, None);
    let mut args = args.iter().copied();
    while let Some(arg) = args.next() {
        let value = args
            .next()
            .ok_or_else(|| invalid("missing job list option value"))?;
        match arg {
            "--limit" if limit.is_none() => {
                let number = value
                    .parse()
                    .ok()
                    .filter(|n| (1..=100).contains(n))
                    .ok_or_else(|| invalid("--limit must be an integer from 1 to 100"))?;
                limit = Some(resut_daemon::positive(number));
            }
            "--cursor" if cursor.is_none() => cursor = Some(job_id(value)?),
            _ => return Err(invalid("unknown or duplicate job list option")),
        }
    }
    Ok(Page {
        limit: limit.unwrap_or(resut_daemon::positive(25)),
        cursor,
    })
}

fn job_id(value: &str) -> client::Result<Identifier> {
    Identifier::new(value.into()).map_err(|_| invalid("invalid job or artifact ID"))
}

fn invalid(message: &str) -> Box<StructuredError> {
    Box::new(failure(ErrorCode::InvalidInput, message))
}

fn output(value: &impl serde::Serialize) -> client::Result<()> {
    super::write_json(value)
        .map_err(|error| Box::new(failure(ErrorCode::ExecutionFailed, &error.to_string())))
}
