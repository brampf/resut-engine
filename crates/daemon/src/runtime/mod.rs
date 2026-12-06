mod backend;
mod host;
mod jobs;
mod sqlite;
mod store;

use std::{
    io,
    os::unix::net::UnixStream,
    path::Path,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicUsize, Ordering},
        mpsc::RecvTimeoutError,
    },
    thread,
    time::{Duration, Instant},
};

use resut_contracts::{framing::*, *};
use resut_model_store::ReadLease;

use crate::{
    build_identity, count, failure, id,
    local::{self, Endpoint},
    positive, response, wire,
};
use backend::effective;
use jobs::{Api, Jobs, Watch, failed};

const POLL: Duration = Duration::from_millis(25);

struct Config {
    capabilities: Capabilities,
    hardware: Environment,
    weights: Option<u64>,
    budget: u64,
    model: (ModelSummary, ModelManifest),
}

struct State {
    jobs: Jobs,
    phase: DaemonState,
    model: ModelState,
    stop: bool,
    fatal: bool,
}

struct Runtime {
    config: Config,
    state: Mutex<State>,
    changed: Condvar,
    connections: AtomicUsize,
    rejecting: AtomicUsize,
}

pub fn serve() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let endpoint = Endpoint::from_env()?;
    // Acquire the endpoint lock before reconciliation. Accept handshakes only
    // after the persistent state is recovered.
    let listener = endpoint.listen()?;
    let root = local::data_root()?;
    let store = store::Store::open(&root)?;
    let model_root =
        std::env::var_os("RESUT_MODEL_STORE_ROOT").map_or(root, std::path::PathBuf::from);
    let lease = ReadLease::open(&model_root)?;
    let model = lease.inspect(false)?;
    let weights = model.1.conversion.as_ref().map(|conversion| {
        conversion
            .files
            .iter()
            .map(|file| file.size_bytes.get())
            .sum()
    });
    let hardware = host::environment()?;
    let default_budget = hardware.memory_bytes.get() / 4 * 3;
    let budget = setting(
        "RESUT_MEMORY_BUDGET_BYTES",
        default_budget,
        hardware.memory_bytes.get(),
    )?;
    let limits = ProtocolLimits {
        waiting_jobs: positive(setting(
            "RESUT_WAITING_JOBS",
            DEFAULT_WAITING_JOBS,
            DEFAULT_WAITING_JOBS,
        )?),
        concurrent_connections: positive(setting(
            "RESUT_CONNECTIONS",
            DEFAULT_CONCURRENT_CONNECTIONS,
            DEFAULT_CONCURRENT_CONNECTIONS,
        )?),
        ..ProtocolLimits::default()
    };
    let capabilities = Capabilities {
        discovery_revision: Revision1::V1,
        engine: build_identity()?,
        interfaces: InterfaceSupport {
            cli: vec![InterfaceRevision::new(1).unwrap()],
            ipc: vec![InterfaceRevision::new(1).unwrap()],
            evidence_bundle: vec![InterfaceRevision::new(1).unwrap()],
            mcp_tools: vec![],
        },
        models: vec![backend::model(model.0.state)],
        limits,
    };
    let shared = Arc::new(Runtime {
        state: Mutex::new(State {
            jobs: Jobs::new(store),
            phase: DaemonState::Ready,
            model: model.0.state,
            stop: false,
            fatal: false,
        }),
        config: Config {
            capabilities,
            hardware,
            weights,
            budget,
            model,
        },
        changed: Condvar::new(),
        connections: AtomicUsize::new(0),
        rejecting: AtomicUsize::new(0),
    });
    thread::scope(|scope| {
        let worker = scope.spawn(|| {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                worker(&shared, &lease, &model_root)
            }))
            .unwrap_or_else(|_| Err(io::Error::other("model worker panicked")));
            let mut state = shared
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.fatal = result.is_err();
            state.phase = DaemonState::Stopping;
            shared.changed.notify_all();
            result
        });
        let result = accept(&listener.socket, &shared);
        if result.is_err() {
            shared.state.lock().unwrap().stop = true;
            shared.changed.notify_all();
        }
        let worker_result = worker
            .join()
            .map_err(|_| io::Error::other("model worker panicked"))?;
        result.and(worker_result)
    })?;
    drop(shared);
    drop(lease);
    drop(listener);
    Ok(())
}

fn setting(name: &str, default: u64, max: u64) -> io::Result<u64> {
    match std::env::var(name) {
        Ok(value) => value
            .parse()
            .ok()
            .filter(|value| (1..=max).contains(value))
            .ok_or_else(|| io::Error::other(format!("{name} must be an integer from 1 to {max}"))),
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(error) => Err(io::Error::other(error)),
    }
}

fn accept(listener: &std::os::unix::net::UnixListener, runtime: &Arc<Runtime>) -> io::Result<()> {
    loop {
        {
            let mut state = runtime
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if state.phase == DaemonState::Stopping {
                break;
            }
            state.jobs.expire_queued(QUEUE_TIMEOUT_MS)?;
        }
        match listener.accept() {
            Ok((socket, _)) => {
                let started = Instant::now();
                if local::authenticate(&socket).is_err() {
                    continue;
                }
                let previous = runtime.connections.fetch_add(1, Ordering::AcqRel);
                if previous as u64
                    >= runtime
                        .config
                        .capabilities
                        .limits
                        .concurrent_connections
                        .get()
                {
                    runtime.connections.fetch_sub(1, Ordering::AcqRel);
                    // Reserve one bounded rejection handshake so the client can
                    // receive a structured error even on sockets that reset
                    // when closed with unread input.
                    if runtime
                        .rejecting
                        .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok()
                    {
                        let runtime = Arc::clone(runtime);
                        thread::spawn(move || {
                            let _slot = Slot(&runtime.rejecting);
                            let deadline = started + Duration::from_millis(HANDSHAKE_TIMEOUT_MS);
                            if wire::read::<ClientHello>(
                                &socket,
                                CLIENT_HELLO_BYTES,
                                Some(deadline),
                            )
                            .is_ok()
                            {
                                let reply = Reply::Error {
                                    error: failure(
                                        ErrorCode::ResourceRefused,
                                        "daemon connection limit reached; close a watcher and retry",
                                    ),
                                };
                                let _ = wire::write(
                                    &socket,
                                    &response(reply),
                                    RESPONSE_BYTES,
                                    deadline,
                                );
                            }
                        });
                    }
                    continue;
                }
                let runtime = Arc::clone(runtime);
                thread::spawn(move || {
                    let _slot = Slot(&runtime.connections);
                    if let Err(error) = connection(&socket, &runtime, started)
                        && !matches!(
                            error.kind(),
                            io::ErrorKind::BrokenPipe
                                | io::ErrorKind::ConnectionReset
                                | io::ErrorKind::UnexpectedEof
                        )
                    {
                        eprintln!("connection: {error}");
                    }
                });
            }
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => thread::sleep(POLL),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    let deadline = wire::after(FRAME_TIMEOUT_MS);
    while (runtime.connections.load(Ordering::Acquire) != 0
        || runtime.rejecting.load(Ordering::Acquire) != 0)
        && Instant::now() < deadline
    {
        thread::sleep(POLL);
    }
    Ok(())
}

struct Slot<'a>(&'a AtomicUsize);
impl Drop for Slot<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

impl Runtime {
    fn capabilities(&self) -> Capabilities {
        let mut capabilities = self.config.capabilities.clone();
        capabilities.models[0].state = self.state.lock().unwrap().model;
        capabilities
    }

    fn status(&self, state: &State) -> DaemonStatus {
        DaemonStatus {
            state: state.phase,
            engine: self.config.capabilities.engine.clone(),
            active_job: state.jobs.active.clone(),
            waiting_jobs: count(state.jobs.waiting() as u64),
            maintenance_locked: false,
        }
    }

    fn watch(&self, socket: &UnixStream, watch: Watch, events: bool) -> io::Result<()> {
        let result = (|| {
            loop {
                match watch.receiver.recv_timeout(Duration::from_millis(250)) {
                    Ok(event) => {
                        let terminal = matches!(event.event, Event::Result { .. });
                        if events {
                            send(
                                socket,
                                Reply::Event {
                                    event: Box::new(event),
                                },
                            )?;
                        } else if let Event::Result { result } = event.event {
                            send(socket, Reply::Result { result })?;
                        }
                        if terminal {
                            return Ok(());
                        }
                    }
                    Err(RecvTimeoutError::Disconnected) => return Ok(()),
                    Err(RecvTimeoutError::Timeout) => {
                        if local::closed(socket) || self.state.lock().unwrap().fatal {
                            return Ok(());
                        }
                    }
                }
            }
        })();
        self.state.lock().unwrap().jobs.unsubscribe(&watch);
        result
    }

    fn execute(&self, command: Command) -> Api<Action> {
        let mut state = self.state.lock().unwrap();
        let reply = match command {
            Command::Status {} | Command::MaintenanceHealth {} | Command::MaintenanceStatus {} => {
                Reply::Daemon {
                    status: self.status(&state),
                }
            }
            Command::Hardware {} => Reply::Hardware {
                environment: self.config.hardware.clone(),
            },
            Command::Stop {} => {
                state.stop = true;
                if state.phase == DaemonState::Ready {
                    state.phase = DaemonState::Draining;
                }
                self.changed.notify_all();
                let deadline = wire::after(DRAIN_TIMEOUT_MS);
                while state.phase != DaemonState::Stopping {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        return Err(Box::new(failure(
                            ErrorCode::DeadlineExceeded,
                            "daemon is still draining; query status or retry stop",
                        )));
                    }
                    state = self.changed.wait_timeout(state, remaining).unwrap().0;
                }
                if state.fatal {
                    return Err(Box::new(failure(
                        ErrorCode::ExecutionFailed,
                        "worker failed while draining; restart to reconcile jobs",
                    )));
                }
                Reply::Daemon {
                    status: self.status(&state),
                }
            }
            Command::Generate { request, delivery } => {
                if state.phase != DaemonState::Ready {
                    return Err(Box::new(failure(
                        ErrorCode::Unavailable,
                        "daemon is draining",
                    )));
                }
                let (settings, plan) =
                    effective(&request, self.config.weights, self.config.budget)?;
                host::check_pressure()
                    .map_err(|reason| Box::new(failure(ErrorCode::ResourceRefused, &reason)))?;
                let limit = self.config.capabilities.limits.waiting_jobs.get();
                if state.jobs.waiting() as u64 >= limit {
                    let mut error = failure(
                        ErrorCode::QueueFull,
                        "generation queue is full; wait for a job to finish or cancel a queued job",
                    );
                    error.retryable = true;
                    error.context.resource = Some(id("generation_queue"));
                    error.context.limit = Some(count(limit));
                    return Err(Box::new(error));
                }
                let (submission, watch) = state.jobs.submit(
                    &self.config.capabilities.engine,
                    request,
                    settings,
                    plan,
                    delivery != Delivery::Detach,
                )?;
                self.changed.notify_all();
                match watch {
                    Some(watch) => return Ok(Action::Watch(watch, delivery == Delivery::Events)),
                    None => Reply::Accepted { submission },
                }
            }
            Command::JobList { page } => state.jobs.page(page)?,
            Command::JobStatus { job_id } => state.jobs.status(&job_id)?,
            Command::JobCancel { job_id } => state.jobs.cancel(&job_id)?,
            Command::JobWait { job_id, events } => {
                return Ok(Action::Watch(state.jobs.watch(&job_id)?, events));
            }
            Command::ModelList { page } => {
                if page.limit.get() > 100 || page.cursor.is_some() {
                    return Err(Box::new(failure(
                        ErrorCode::InvalidInput,
                        "model list requires a limit from 1 to 100 and no cursor",
                    )));
                }
                let mut model = self.config.model.0.clone();
                model.state = state.model;
                Reply::Models {
                    models: vec![model],
                    next_cursor: None,
                }
            }
            Command::ModelInspect { model, revision } => {
                if model != self.config.model.0.model || revision != self.config.model.0.revision {
                    return Err(Box::new(failure(
                        ErrorCode::UnsupportedCapability,
                        "only the pinned model is supported",
                    )));
                }
                let (mut model, manifest) = self.config.model.clone();
                model.state = state.model;
                Reply::Model {
                    model,
                    manifest: Some(manifest),
                }
            }
            Command::ArtifactInspect { artifact_id } => Reply::Artifact {
                artifact: state.jobs.artifact(&artifact_id)?,
            },
            _ => {
                return Err(Box::new(failure(
                    ErrorCode::UnsupportedCapability,
                    "operation is unavailable in this daemon build",
                )));
            }
        };
        Ok(Action::Reply(Box::new(reply)))
    }
}

enum Action {
    Reply(Box<Reply>),
    Watch(Watch, bool),
}

fn send(socket: &UnixStream, reply: Reply) -> io::Result<()> {
    let limit = if matches!(reply, Reply::Event { .. }) {
        EVENT_BYTES
    } else {
        RESPONSE_BYTES
    };
    wire::write(
        socket,
        &response(reply),
        limit,
        wire::after(FRAME_TIMEOUT_MS),
    )
}

fn decode_error(error: io::Error) -> Reply {
    let code = match error.kind() {
        io::ErrorKind::InvalidData => ErrorCode::SizeLimitExceeded,
        io::ErrorKind::InvalidInput if error.to_string().starts_with("unknown field") => {
            ErrorCode::UnsupportedField
        }
        _ => ErrorCode::InvalidInput,
    };
    Reply::Error {
        error: failure(code, &error.to_string()),
    }
}

fn connection(socket: &UnixStream, runtime: &Runtime, accepted: Instant) -> io::Result<()> {
    let deadline = accepted + Duration::from_millis(HANDSHAKE_TIMEOUT_MS);
    let client: ClientHello = match wire::read(socket, CLIENT_HELLO_BYTES, Some(deadline)) {
        Ok(hello) => hello,
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::InvalidData | io::ErrorKind::InvalidInput
            ) =>
        {
            return send(socket, decode_error(error));
        }
        Err(error) => return Err(error),
    };
    let capabilities = Box::new(runtime.capabilities());
    let selected = client.ipc.select(&capabilities.interfaces.ipc);
    let hello = if let Some(selected_ipc) = selected {
        ServerHello::Compatible {
            capabilities,
            selected_ipc,
        }
    } else {
        let mut error = failure(
            IncompatibleVersionCode::IncompatibleVersion,
            "IPC revision 1 is required; run a matching resut client",
        );
        error.context.supported_revisions = Some(capabilities.interfaces.ipc.clone());
        ServerHello::Incompatible {
            capabilities,
            error,
        }
    };
    wire::write(socket, &hello, SERVER_HELLO_BYTES, deadline)?;
    if selected.is_none() {
        return Ok(());
    }
    let request: IpcRequest =
        match wire::read(socket, REQUEST_BYTES, Some(wire::after(FRAME_TIMEOUT_MS))) {
            Ok(request) => request,
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::InvalidData | io::ErrorKind::InvalidInput
                ) =>
            {
                return send(socket, decode_error(error));
            }
            Err(error) => return Err(error),
        };
    match runtime.execute(request.command) {
        Ok(Action::Reply(reply)) => send(socket, *reply),
        Ok(Action::Watch(watch, events)) => runtime.watch(socket, watch, events),
        Err(error) => send(socket, Reply::Error { error: *error }),
    }
}

fn worker(runtime: &Runtime, lease: &ReadLease, model_root: &Path) -> io::Result<()> {
    let mut inference = backend::Inference::default();
    loop {
        let mut state = runtime.state.lock().unwrap();
        let record = loop {
            if let Some(record) = state.jobs.next(QUEUE_TIMEOUT_MS)? {
                break record;
            }
            if state.stop {
                return Ok(());
            }
            state = runtime.changed.wait(state).unwrap();
        };
        drop(state);
        let deadline = wire::after(JOB_TIMEOUT_MS);
        let job_id = &record.snapshot.job_id;
        let checkpoint = || -> backend::Result<()> {
            if runtime.state.lock().unwrap().jobs.cancelling(job_id)? {
                return Err(io::Error::new(io::ErrorKind::Interrupted, "job cancelled").into());
            }
            if Instant::now() >= deadline {
                return Err(
                    io::Error::new(io::ErrorKind::TimedOut, "execution deadline exceeded").into(),
                );
            }
            host::check_pressure()
                .map_err(|reason| io::Error::new(io::ErrorKind::OutOfMemory, reason))?;
            Ok(())
        };
        let mut error_code = JobFailureCode::ExecutionFailed;
        let result = (|| -> backend::Result<_> {
            checkpoint()?;
            inference.begin_job()?;
            if !inference.resident() {
                let mut state = runtime.state.lock().unwrap();
                state.model = ModelState::Loading;
                state
                    .jobs
                    .progress(job_id, "model_load", Progress::Indeterminate {})?;
                drop(state);
                if let Err(error) = lease.inspect(true) {
                    error_code = JobFailureCode::IntegrityFailed;
                    return Err(Box::new(error));
                }
                checkpoint()?;
                backend::configure(runtime.config.budget)?;
                inference.ensure_resident(model_root, checkpoint)?;
                runtime.state.lock().unwrap().model = ModelState::Resident;
            }
            runtime.state.lock().unwrap().jobs.progress(
                job_id,
                "text_encoder",
                Progress::Indeterminate {},
            )?;
            let mut result = inference.run(
                &record.snapshot.request,
                record
                    .snapshot
                    .effective_settings
                    .as_deref()
                    .expect("active job settings"),
                record.plan,
                |progress| {
                    checkpoint()?;
                    if let Some((stage, progress)) = progress {
                        runtime
                            .state
                            .lock()
                            .unwrap()
                            .jobs
                            .progress(job_id, stage, progress)?;
                    }
                    Ok(())
                },
            )?;
            result.measurements.extend(host::measurements()?);
            checkpoint()?;
            Ok(result)
        })();

        let mut state = runtime.state.lock().unwrap();
        let cancelling = state.jobs.cancelling(job_id)?;
        if state.model == ModelState::Loading {
            state.model = if cancelling {
                ModelState::Available
            } else {
                ModelState::Error
            };
        }
        let outcome = match result {
            Ok(image) if !cancelling => match state.jobs.output(&record, &image.png) {
                Ok(artifact) => JobOutcome::Succeeded {
                    outputs: vec![artifact],
                    effective_settings: record.snapshot.effective_settings.clone().unwrap(),
                    warnings: vec![],
                    measurements: image.measurements,
                },
                Err(error) => failed(&record, JobFailureCode::ResourceRefused, &error.to_string()),
            },
            Ok(_) => jobs::cancelled(&record),
            Err(error) => {
                if let Some(error) = error.downcast_ref::<io::Error>() {
                    error_code = match error.kind() {
                        io::ErrorKind::TimedOut => JobFailureCode::DeadlineExceeded,
                        io::ErrorKind::OutOfMemory => JobFailureCode::ResourceRefused,
                        _ => error_code,
                    };
                }
                drop(state);
                backend::clear_cache().map_err(io::Error::other)?;
                state = runtime.state.lock().unwrap();
                failed(&record, error_code, &error.to_string())
            }
        };
        state.jobs.complete(job_id, outcome)?;
        runtime.changed.notify_all();
    }
}
