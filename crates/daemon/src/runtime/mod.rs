mod admission;
mod backend;
mod host;
mod jobs;
mod sqlite;
mod store;
#[cfg(feature = "telemetry")]
mod telemetry;

use std::{
    fs::File,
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
use admission::{MemoryPlan, Residency};
use backend::Model;
pub use backend::convert_affine;
use jobs::{Api, Jobs, Watch, failed};

const POLL: Duration = Duration::from_millis(25);

struct Config {
    #[cfg(feature = "telemetry")]
    telemetry: telemetry::Config,
    capabilities: Capabilities,
    hardware: Environment,
    budget: u64,
    models: [ModelEntry; 2],
}

struct ModelEntry {
    summary: ModelSummary,
    manifest: ModelManifest,
    weights: Option<u64>,
    packed: Option<QuantizedBits>,
    awaiting_image_review: bool,
}

impl ModelEntry {
    fn open(lease: &ReadLease, model: Model, q4_review: bool) -> backend::Result<Self> {
        let profile = model.profile();
        let (summary, manifest) = lease.inspect(profile.model, profile.revision, false)?;
        let packed =
            manifest
                .conversion
                .as_ref()
                .and_then(|conversion| match conversion.quantization {
                    Quantization::Grouped { bits, .. } => Some(bits),
                    Quantization::None {} => None,
                });
        let weights = manifest.conversion.as_ref().map(|conversion| {
            conversion
                .files
                .iter()
                .map(|file| file.size_bytes.get())
                .sum()
        });
        Ok(Self {
            summary,
            manifest,
            weights,
            packed,
            awaiting_image_review: packed == Some(QuantizedBits::Int4) && !q4_review,
        })
    }
}

struct State {
    jobs: Jobs,
    phase: DaemonState,
    lease: Option<LifecycleLease>,
    models: [ModelState; 2],
    stop: bool,
    fatal: bool,
}

struct LifecycleLease {
    owner: Arc<()>,
    measurement: Option<HeldMeasurement>,
}

struct HeldMeasurement {
    status: MeasurementLease,
    expiry: Instant,
    _guard: File,
}

impl State {
    fn expire_lease(&mut self) {
        if self
            .lease
            .as_ref()
            .and_then(|lease| lease.measurement.as_ref())
            .is_some_and(|measurement| Instant::now() >= measurement.expiry)
        {
            self.lease = None;
        }
    }

    fn maintenance_locked(&self) -> bool {
        self.lease
            .as_ref()
            .is_some_and(|lease| lease.measurement.is_none())
    }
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
    let q4_review = std::env::var_os("RESUT_Q4_REVIEW").is_some_and(|value| value == "1");
    let [first, second] = Model::ALL.map(|model| ModelEntry::open(&lease, model, q4_review));
    let models = [first?, second?];
    let model_states = Model::ALL.map(|model| models[model as usize].summary.state);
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
            evidence_bundle: [1, 2]
                .map(|revision| InterfaceRevision::new(revision).unwrap())
                .into(),
            mcp_tools: vec![],
        },
        models: Model::ALL
            .into_iter()
            .map(|model| {
                let entry = &models[model as usize];
                let mut capability = model.capability(model_states[model as usize], entry.packed);
                if entry.awaiting_image_review {
                    capability.profiles.clear();
                    capability.precision.clear();
                }
                capability
            })
            .collect(),
        limits,
    };
    let shared = Arc::new(Runtime {
        state: Mutex::new(State {
            jobs: Jobs::new(store),
            phase: DaemonState::Ready,
            lease: None,
            models: model_states,
            stop: false,
            fatal: false,
        }),
        config: Config {
            #[cfg(feature = "telemetry")]
            telemetry: telemetry::Config::from_env()?,
            capabilities,
            hardware,
            budget,
            models,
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
            state.expire_lease();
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
                    let slot = Slot(&runtime.connections);
                    if let Err(error) = connection(&socket, &runtime, started, slot)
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
        let state = self.state.lock().unwrap();
        for (capability, model) in capabilities.models.iter_mut().zip(Model::ALL) {
            capability.state = state.models[model as usize];
            let (min, max, multiple) = model.profile().dimensions;
            let entry = &self.config.models[model as usize];
            let largest = if entry.weights.is_some() && !entry.awaiting_image_review {
                (min.div_ceil(multiple)..=max / multiple)
                    .rev()
                    .map(|units| units * multiple)
                    .find(|&side| self.plan(&state, model, side, side).is_ok())
                    .unwrap_or_default()
            } else {
                0
            };
            capability.admissible_max_square = Some(count(largest));
        }
        capabilities
    }

    fn model(&self, id: &ModelId, revision: &GitHash) -> Api<Model> {
        Model::ALL
            .into_iter()
            .find(|&model| {
                let summary = &self.config.models[model as usize].summary;
                &summary.model == id && &summary.revision == revision
            })
            .ok_or_else(|| {
                Box::new(failure(
                    ErrorCode::UnsupportedCapability,
                    "model and revision are not a pinned bundle; see resut capabilities",
                ))
            })
    }

    fn plan(&self, state: &State, model: Model, width: u64, height: u64) -> Api<MemoryPlan> {
        let requested = self.config.models[model as usize].weights.ok_or_else(|| {
            Box::new(failure(
                ErrorCode::Unavailable,
                "import and convert the pinned model before generation",
            ))
        })?;
        let other = model.other() as usize;
        let other_weights = if matches!(
            state.models[other],
            ModelState::Resident | ModelState::Loading | ModelState::Unloading
        ) {
            self.config.models[other].weights.unwrap_or_default()
        } else {
            0
        };
        MemoryPlan::new(
            requested,
            other_weights,
            state.models[model as usize] == ModelState::Resident,
            model.activation_bytes(width, height),
            backend::CACHE_BYTES,
            self.config.budget,
        )
    }

    fn status(&self, state: &State) -> DaemonStatus {
        DaemonStatus {
            state: state.phase,
            engine: self.config.capabilities.engine.clone(),
            active_job: state.jobs.active.clone(),
            waiting_jobs: count(state.jobs.waiting() as u64),
            maintenance_locked: state.maintenance_locked(),
            measurement_lease: state
                .lease
                .as_ref()
                .and_then(|lease| lease.measurement.as_ref())
                .map(|measurement| measurement.status.clone()),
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

    fn hold_lease(&self, socket: &UnixStream, session: LeaseSession) -> io::Result<()> {
        let result = send(
            socket,
            Reply::Daemon {
                status: session.status,
            },
        )
        .and_then(|()| wire::wait_for_close(socket, session.expiry));
        let mut state = self.state.lock().unwrap();
        if state
            .lease
            .as_ref()
            .is_some_and(|lease| Arc::ptr_eq(&lease.owner, &session.owner))
        {
            state.lease = None;
        }
        result
    }

    fn execute(&self, command: Command) -> Api<Action> {
        let mut state = self.state.lock().unwrap();
        state.expire_lease();
        let reply = match command {
            Command::Status {} | Command::MaintenanceHealth {} | Command::MaintenanceStatus {} => {
                Reply::Daemon {
                    status: self.status(&state),
                }
            }
            Command::Hardware {} => Reply::Hardware {
                environment: self.config.hardware.clone(),
            },
            Command::MaintenanceLock {} | Command::MeasurementLock { .. } => {
                if state.lease.is_some() || state.stop {
                    return Err(lifecycle_busy(
                        "a lifecycle lease or shutdown is in progress",
                    ));
                }
                let measurement = if let Command::MeasurementLock {
                    holder,
                    ttl_seconds,
                } = command
                {
                    if state.phase != DaemonState::Ready {
                        return Err(lifecycle_busy("daemon is draining"));
                    }
                    let guard = Endpoint::from_env()
                        .and_then(|endpoint| endpoint.measurement_guard(true))
                        .map_err(|error| {
                            if error.kind() == io::ErrorKind::WouldBlock {
                                lifecycle_busy("model store maintenance is in progress")
                            } else {
                                Box::new(failure(ErrorCode::ExecutionFailed, &error.to_string()))
                            }
                        })?;
                    let ttl = ttl_seconds.get();
                    let acquired = crate::now();
                    Some(HeldMeasurement {
                        status: MeasurementLease {
                            holder,
                            acquired_unix_ms: acquired,
                            expires_unix_ms: count(acquired.get() + ttl * 1000),
                        },
                        expiry: Instant::now() + Duration::from_secs(ttl),
                        _guard: guard,
                    })
                } else {
                    if state.jobs.active.is_some() || state.jobs.waiting() > 0 {
                        return Err(lifecycle_busy(
                            "activation deferred while jobs are active or queued",
                        ));
                    }
                    None
                };
                let expiry = measurement.as_ref().map(|lease| lease.expiry);
                let owner = Arc::new(());
                state.lease = Some(LifecycleLease {
                    owner: owner.clone(),
                    measurement,
                });
                return Ok(Action::Lease(Box::new(LeaseSession {
                    owner,
                    expiry,
                    status: self.status(&state),
                })));
            }
            Command::MaintenanceDrain {} | Command::MaintenanceResume {} => {
                if state.lease.is_some() || state.stop {
                    return Err(lifecycle_busy(
                        "maintenance deferred while a lifecycle lease or shutdown is in progress",
                    ));
                }
                state.phase = if matches!(command, Command::MaintenanceDrain {}) {
                    DaemonState::Draining
                } else {
                    DaemonState::Ready
                };
                Reply::Daemon {
                    status: self.status(&state),
                }
            }
            Command::Stop {} => {
                if state.lease.is_some() {
                    return Err(lifecycle_busy(
                        "stop deferred while a lifecycle lease is held",
                    ));
                }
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
                if state.phase != DaemonState::Ready || state.maintenance_locked() {
                    return Err(lifecycle_busy(
                        "generation deferred while draining or under an idle maintenance lease",
                    ));
                }
                let model =
                    self.model(&request.model, &request.revision)
                        .map_err(|mut error| {
                            error.context.field = Some(crate::message("/model"));
                            error
                        })?;
                let entry = &self.config.models[model as usize];
                if entry.awaiting_image_review {
                    return Err(Box::new(failure(
                        ErrorCode::UnsupportedCapability,
                        "4-bit serving is pending independent image review",
                    )));
                }
                let settings = model.profile().settings(&request, entry.packed)?;
                let plan = self.plan(&state, model, settings.width.get(), settings.height.get())?;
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
                let start = match page.cursor.as_ref().map(Identifier::as_str) {
                    None => Some(0),
                    Some(cursor) if cursor == self.config.models[0].manifest.pipeline.as_str() => {
                        Some(1)
                    }
                    _ => None,
                };
                let Some(start) = start.filter(|_| page.limit.get() <= 100) else {
                    return Err(Box::new(failure(
                        ErrorCode::InvalidInput,
                        "model list requires a limit from 1 to 100 and a cursor issued by the daemon",
                    )));
                };
                let end = (start + page.limit.get() as usize).min(self.config.models.len());
                let models = (start..end)
                    .map(|index| {
                        let mut summary = self.config.models[index].summary.clone();
                        summary.state = state.models[index];
                        summary
                    })
                    .collect();
                Reply::Models {
                    models,
                    next_cursor: (end < self.config.models.len())
                        .then(|| self.config.models[end - 1].manifest.pipeline.clone()),
                }
            }
            Command::ModelInspect { model, revision } => {
                let index = self.model(&model, &revision)? as usize;
                let entry = &self.config.models[index];
                let mut summary = entry.summary.clone();
                summary.state = state.models[index];
                Reply::Model {
                    model: summary,
                    manifest: Some(entry.manifest.clone()),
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

fn lifecycle_busy(message: &str) -> Box<StructuredError> {
    let mut error = failure(ErrorCode::Unavailable, message);
    error.retryable = true;
    Box::new(error)
}

struct LeaseSession {
    owner: Arc<()>,
    expiry: Option<Instant>,
    status: DaemonStatus,
}

enum Action {
    Reply(Box<Reply>),
    Lease(Box<LeaseSession>),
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

fn connection(
    socket: &UnixStream,
    runtime: &Runtime,
    accepted: Instant,
    slot: Slot<'_>,
) -> io::Result<()> {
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
        Ok(Action::Lease(session)) => {
            if session.expiry.is_some() {
                // A granted measurement lease owns the single lease slot.
                // Keep the entire ordinary connection budget available to jobs.
                drop(slot);
            }
            runtime.hold_lease(socket, *session)
        }
        Ok(Action::Watch(watch, events)) => runtime.watch(socket, watch, events),
        Err(error) => send(socket, Reply::Error { error: *error }),
    }
}

fn worker(runtime: &Runtime, lease: &ReadLease, model_root: &Path) -> io::Result<()> {
    let mut residents = Model::ALL.map(|_| backend::Resident::default());
    #[cfg(feature = "telemetry")]
    let mut next_sample = 0;
    loop {
        let mut state = runtime.state.lock().unwrap();
        #[cfg(feature = "telemetry")]
        let mut enqueued = None;
        let mut record = loop {
            if let Some(record) = state.jobs.next(
                QUEUE_TIMEOUT_MS,
                #[cfg(feature = "telemetry")]
                &mut enqueued,
            )? {
                break record;
            }
            if state.stop {
                return Ok(());
            }
            state = runtime.changed.wait(state).unwrap();
        };
        #[cfg(feature = "telemetry")]
        let mut trace = runtime.config.telemetry.sample(&mut next_sample);
        #[cfg(feature = "telemetry")]
        let run_start = telemetry::start(&trace);
        #[cfg(feature = "telemetry")]
        if let (Some(trace), Some(enqueued), Some(run_start)) = (&mut trace, enqueued, run_start) {
            trace.timing(
                "stage_duration_ns",
                "queue",
                "resut_daemon",
                run_start.duration_since(enqueued),
            );
        }
        let request = &record.snapshot.request;
        let model = runtime
            .model(&request.model, &request.revision)
            .map_err(|error| io::Error::other(error.message.as_str().to_owned()))?;
        let settings = record
            .snapshot
            .effective_settings
            .as_deref()
            .expect("active job settings");
        let plan = match runtime.plan(&state, model, settings.width.get(), settings.height.get()) {
            Ok(plan) => plan,
            Err(error) => {
                let outcome = failed(
                    &record,
                    JobFailureCode::ResourceRefused,
                    error.message.as_str(),
                );
                state.jobs.complete(&record.snapshot.job_id, outcome)?;
                continue;
            }
        };
        state.jobs.record_plan(&mut record, plan)?;
        let settings = record
            .snapshot
            .effective_settings
            .as_deref()
            .expect("active job settings");
        let index = model as usize;
        let other = model.other() as usize;
        let cold = state.models[index] != ModelState::Resident;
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
            #[cfg(feature = "telemetry")]
            let mut allocator = telemetry::Allocator::default();
            #[cfg(feature = "telemetry")]
            if let Some(trace) = &mut trace {
                telemetry::describe(trace, plan, cold);
                if trace.collectors.telemetry {
                    allocator.start(trace);
                }
            }
            if plan.residency == Residency::UnloadOther {
                model_stage(
                    runtime,
                    job_id,
                    other,
                    ModelState::Unloading,
                    "model_unload",
                )?;
                #[cfg(feature = "telemetry")]
                let unload_start = telemetry::start(&trace);
                #[cfg(feature = "profiling")]
                if let Some(loaded_at) = residents[other].loaded_at.take()
                    && let Some(trace) = trace.as_mut().filter(|t| t.collectors.profiling)
                {
                    trace.timing(
                        "model_residence_duration_ns",
                        "model_unload",
                        "resut_daemon",
                        loaded_at.elapsed(),
                    );
                }
                let unload = residents[other].unload();
                #[cfg(feature = "telemetry")]
                telemetry::duration(&mut trace, "model_unload", unload_start);
                runtime.state.lock().unwrap().models[other] = if unload.is_ok() {
                    ModelState::Available
                } else {
                    ModelState::Error
                };
                unload?;
                checkpoint()?;
            }
            if cold {
                #[cfg(feature = "telemetry")]
                let load_start = telemetry::start(&trace);
                model_stage(runtime, job_id, index, ModelState::Loading, "model_load")?;
                let profile = model.profile();
                if let Err(error) = lease.inspect(profile.model, profile.revision, true) {
                    error_code = JobFailureCode::IntegrityFailed;
                    return Err(Box::new(error));
                }
                checkpoint()?;
                backend::configure(runtime.config.budget)?;
                #[cfg(feature = "telemetry")]
                if let Some(trace) = trace.as_mut().filter(|t| t.collectors.telemetry) {
                    allocator.before_load(trace);
                }
                residents[index].load(
                    model,
                    model_root,
                    runtime.config.models[index].packed,
                    checkpoint,
                )?;
                #[cfg(feature = "telemetry")]
                if runtime.config.telemetry.telemetry() {
                    residents[index].loads += 1;
                }
                #[cfg(feature = "profiling")]
                if runtime.config.telemetry.profiling() {
                    residents[index].loaded_at = Some(Instant::now());
                }
                runtime.state.lock().unwrap().models[index] = ModelState::Resident;
                #[cfg(feature = "telemetry")]
                if let Some(trace) = trace.as_mut().filter(|t| t.collectors.telemetry) {
                    allocator.after_load(trace);
                }
                #[cfg(feature = "telemetry")]
                telemetry::duration(&mut trace, "model_load", load_start);
            }
            runtime.state.lock().unwrap().jobs.progress(
                job_id,
                "text_encoder",
                Progress::Indeterminate {},
            )?;
            let png = residents[index].generate(
                &record.snapshot.request,
                settings,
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
                #[cfg(feature = "telemetry")]
                trace.as_mut(),
            )?;
            let measurements = Vec::new();
            #[cfg(feature = "telemetry")]
            let measurements = match trace.as_mut().filter(|t| t.collectors.telemetry) {
                Some(trace) => allocator.finish(trace, plan, residents[index].loads),
                None => measurements,
            };
            checkpoint()?;
            Ok((png, measurements))
        })();

        let mut state = runtime.state.lock().unwrap();
        let cancelling = state.jobs.cancelling(job_id)?;
        if state.models[index] == ModelState::Loading {
            state.models[index] = if cancelling {
                ModelState::Available
            } else {
                ModelState::Error
            };
        }
        let outcome = match result {
            Ok((png, measurements)) if !cancelling => match state.jobs.output(&record, &png) {
                Ok(artifact) => {
                    #[cfg(feature = "telemetry")]
                    let measurements = {
                        let mut measurements = measurements;
                        telemetry::duration(&mut trace, "run", run_start);
                        if let Some(trace) = trace {
                            measurements.extend(trace.finish());
                        }
                        measurements
                    };
                    JobOutcome::Succeeded {
                        outputs: vec![artifact],
                        effective_settings: record.snapshot.effective_settings.clone().unwrap(),
                        warnings: vec![],
                        measurements,
                    }
                }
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

fn model_stage(
    runtime: &Runtime,
    job_id: &Identifier,
    index: usize,
    state: ModelState,
    stage: &str,
) -> io::Result<()> {
    let mut runtime = runtime.state.lock().unwrap();
    if state == ModelState::Loading && runtime.models[index] == ModelState::Error {
        // A failed cold load leaves the conversion available for a verified retry.
        runtime.models[index] = ModelState::Available;
    }
    if ModelTransition::new(runtime.models[index], state).is_none() {
        return Err(io::Error::other("invalid model residency transition"));
    }
    runtime
        .jobs
        .progress(job_id, stage, Progress::Indeterminate {})?;
    runtime.models[index] = state;
    Ok(())
}
