mod admission;
mod artifact_export;
mod backend;
mod host;
mod jobs;
mod sqlite;
mod store;
#[cfg(feature = "telemetry")]
mod telemetry;
#[cfg(test)]
mod tests;

#[cfg(not(test))]
use host::check_pressure;
#[cfg(test)]
use tests::check_pressure;

use std::{
    fs::File,
    io,
    os::unix::net::UnixStream,
    path::Path,
    sync::{
        Arc, Condvar, Mutex, MutexGuard,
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
use admission::{MemoryLimits, MemoryPlan, PRESSURE_GRACE, Residency};
use backend::Model;
pub use backend::convert_affine;
use jobs::{Api, Jobs, Watch, failed};

const PRECISIONS: [DType; 3] = [DType::Bf16, DType::U8, DType::U4];
const SLOTS: usize = Model::ALL.len() * PRECISIONS.len();

fn packed(precision: DType) -> Option<QuantizedBits> {
    match precision {
        DType::U8 => Some(QuantizedBits::Int8),
        DType::U4 => Some(QuantizedBits::Int4),
        DType::Bf16 => None,
        _ => unreachable!("unsupported generation precision"),
    }
}

fn slot(model: Model, precision: DType) -> usize {
    model as usize * PRECISIONS.len()
        + PRECISIONS
            .iter()
            .position(|&value| value == precision)
            .expect("supported precision")
}

const POLL: Duration = Duration::from_millis(25);

struct Config {
    #[cfg(feature = "telemetry")]
    telemetry: telemetry::Config,
    capabilities: Capabilities,
    hardware: Environment,
    memory: MemoryLimits,
    models: Vec<ModelEntry>,
    weights: [Option<u64>; SLOTS],
    store: ReadLease,
    prompt_admission: backend::PromptAdmission,
}

struct ModelEntry {
    summary: ModelSummary,
    manifest: ModelManifest,
    packed: Option<QuantizedBits>,
}

impl ModelEntry {
    fn open(lease: &ReadLease, model: Model) -> backend::Result<Self> {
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
        Ok(Self {
            summary,
            manifest,
            packed,
        })
    }
}

struct State {
    jobs: Jobs,
    phase: DaemonState,
    lease: Option<LifecycleLease>,
    models: [ModelState; SLOTS],
    cached: [Option<resut_model_store::CacheInfo>; SLOTS],
    cache_error: [Option<StructuredError>; SLOTS],
    stale: [bool; SLOTS],
    resident_charge: [u64; SLOTS],
    active_model: Option<usize>,
    stop: bool,
    fatal: bool,
    reclaim_requested: bool,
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
    verification: [Mutex<()>; Model::ALL.len()],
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
    let model_root = std::env::var_os("RESUT_MODEL_STORE_ROOT")
        .map_or_else(|| root.clone(), std::path::PathBuf::from);
    let lease = ReadLease::configured(&model_root, &root)?;
    let models = Model::ALL
        .iter()
        .map(|&model| ModelEntry::open(&lease, model))
        .collect::<backend::Result<Vec<_>>>()?;
    let hardware = host::environment()?;
    let default_budget = hardware.memory_bytes.get() / 4 * 3;
    let budget = setting(
        "RESUT_MEMORY_BUDGET_BYTES",
        default_budget,
        hardware.memory_bytes.get(),
    )?;
    let memory = MemoryLimits::new(
        hardware.memory_bytes.get(),
        budget,
        std::env::var_os("RESUT_MEMORY_BUDGET_BYTES").is_some(),
    );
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
    let shared = Arc::new(Runtime::new(
        store, lease, models, hardware, memory, limits,
    )?);
    thread::scope(|scope| {
        let worker = scope.spawn(|| {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                worker(&shared, &model_root)
            }))
            .unwrap_or_else(|_| Err(io::Error::other("model worker panicked")));
            let mut state = shared
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.active_model = None;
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
    fn new(
        store: store::Store,
        lease: ReadLease,
        models: Vec<ModelEntry>,
        hardware: Environment,
        memory: MemoryLimits,
        limits: ProtocolLimits,
    ) -> io::Result<Self> {
        let mut weights = [None; SLOTS];
        let mut model_states = [ModelState::Absent; SLOTS];
        for (model, entry) in Model::ALL.iter().copied().zip(&models) {
            for variant in entry.summary.installed_precisions.iter().flatten() {
                let index = slot(model, variant.precision);
                weights[index] = Some(variant.store_bytes.get());
                model_states[index] = variant.state;
            }
        }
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
                .iter()
                .copied()
                .map(|model| {
                    let entry = &models[model as usize];
                    model
                        .profile()
                        .capability(entry.summary.state, entry.packed)
                })
                .collect(),
            limits,
        };
        Ok(Self {
            verification: std::array::from_fn(|_| Mutex::new(())),
            state: Mutex::new(State {
                jobs: Jobs::new(store),
                phase: DaemonState::Ready,
                lease: None,
                models: model_states,
                cached: [None; SLOTS],
                cache_error: std::array::from_fn(|_| None),
                stale: [false; SLOTS],
                resident_charge: weights.map(Option::unwrap_or_default),
                active_model: None,
                stop: false,
                fatal: false,
                reclaim_requested: false,
            }),
            config: Config {
                #[cfg(feature = "telemetry")]
                telemetry: telemetry::Config::from_env()?,
                capabilities,
                hardware,
                memory,
                models,
                weights,
                store: lease,
                prompt_admission: Default::default(),
            },
            changed: Condvar::new(),
            connections: AtomicUsize::new(0),
            rejecting: AtomicUsize::new(0),
        })
    }

    // Discovery has a short handshake deadline. Only inventory or a request
    // for this model may start a full hash, always outside the job mutex.
    fn refresh(&self, model: Model, verify: bool) {
        let i = slot(model, DType::Bf16);
        if self.config.weights[i].is_some() {
            return;
        }
        let lock = &self.verification[model as usize];
        let _guard = if verify {
            lock.lock().unwrap()
        } else if let Ok(guard) = lock.try_lock() {
            guard
        } else {
            return;
        };
        let previous = self.state.lock().unwrap().cached[i];
        let profile = model.profile();
        let result =
            self.config
                .store
                .cache_info(profile.model, profile.revision, verify, previous);
        let mut state = self.state.lock().unwrap();
        if !verify
            && result
                .as_ref()
                .is_err_and(|e| e.structured().code == ErrorCode::Unavailable)
            && previous.is_none()
        {
            // A receipt miss cannot clear a known integrity failure.
            return;
        }
        state.cache_error[i] = result
            .as_ref()
            .err()
            .map(|e| e.structured())
            .filter(|error| {
                !matches!(
                    error.code,
                    ErrorCode::NotFound | ErrorCode::Unavailable | ErrorCode::UnsupportedCapability
                )
            });
        let info = result.ok();
        #[cfg(test)]
        let info = if model == Model::Fixture {
            tests::HUB.get()
        } else {
            info
        };
        if state.cached[i] != info {
            state.cached[i] = info;
            match state.models[i] {
                ModelState::Resident | ModelState::Loading => state.stale[i] = true,
                ModelState::Unloading => {}
                _ => {
                    state.models[i] = if info.is_some() {
                        ModelState::Available
                    } else {
                        ModelState::Absent
                    }
                }
            }
            self.changed.notify_all();
        }
    }

    fn weight(&self, state: &State, index: usize) -> Option<u64> {
        self.config.weights[index].or_else(|| state.cached[index].map(|cache| cache.weight_bytes))
    }

    fn capabilities(&self) -> Capabilities {
        for &model in Model::ALL {
            self.refresh(model, false);
        }

        let mut capabilities = self.config.capabilities.clone();
        let state = self.state.lock().unwrap();
        for (capability, model) in capabilities
            .models
            .iter_mut()
            .zip(Model::ALL.iter().copied())
        {
            let summary = self.summary(&state, model);
            capability.state = summary.state;
            capability.license = summary.license;
            capability.original_bytes = summary.original_bytes;
            capability.store_bytes = Some(summary.store_bytes);
            capability.cache_bytes = summary.cache_bytes;
            capability.partial_bytes = summary.partial_bytes;
            capability.installed_precisions = summary.installed_precisions;
            for variant in capability.installed_precisions.iter_mut().flatten() {
                let (min, max, multiple) = model.profile().dimensions;
                let max = max.min(model.profile().max_image_area.isqrt());
                let index = slot(model, variant.precision);
                let largest = (min.div_ceil(multiple)..=max / multiple)
                    .rev()
                    .map(|units| units * multiple)
                    .find(|&side| {
                        self.plan(
                            &state,
                            model,
                            index,
                            model
                                .profile()
                                .activation_bytes(side, side, variant.precision)
                                + model.max_prompt_bytes(),
                            false,
                        )
                        .is_ok()
                    })
                    .unwrap_or_default();
                variant.admissible_max_square = Some(count(largest));
            }
            capability.admissible_max_square = Some(
                capability
                    .installed_precisions
                    .iter()
                    .flatten()
                    .find(|variant| variant.precision == capability.precision[0])
                    .and_then(|variant| variant.admissible_max_square)
                    .unwrap_or_else(|| count(0)),
            );
            // Keep the primary profile and precision first for existing consumers.
            for variant in capability.installed_precisions.iter().flatten() {
                if !capability.profiles.contains(&variant.profile) {
                    capability.profiles.push(variant.profile);
                }
                if !capability.precision.contains(&variant.precision) {
                    capability.precision.push(variant.precision);
                }
            }
        }
        capabilities
    }

    fn summary(&self, state: &State, model: Model) -> ModelSummary {
        let mut summary = self.config.models[model as usize].summary.clone();
        let bf16 = slot(model, DType::Bf16);
        if let Some(info) = state.cached[bf16] {
            info.report(&mut summary);
        }
        if let Ok(bytes) = self
            .config
            .store
            .partial_bytes(summary.model.as_str(), summary.revision.as_str())
        {
            summary.partial_bytes = Some(bytes);
        }
        for variant in summary.installed_precisions.iter_mut().flatten() {
            let index = slot(model, variant.precision);
            variant.state = if state.stale[index] {
                ModelState::Available
            } else {
                state.models[index]
            };
            summary.referenced |= self.model_needed(state, index);
        }
        summary.state = [
            ModelState::Resident,
            ModelState::Loading,
            ModelState::Unloading,
            ModelState::Available,
            ModelState::Error,
        ]
        .into_iter()
        .find(|state| {
            summary
                .installed_precisions
                .iter()
                .flatten()
                .any(|variant| variant.state == *state)
        })
        .unwrap_or(if state.cache_error[bf16].is_some() {
            ModelState::Error
        } else {
            ModelState::Absent
        });
        summary
    }

    fn request_model(
        &self,
        request: &GenerationRequest,
    ) -> Api<(Model, usize, Option<QuantizedBits>)> {
        let model = self
            .model(&request.model, &request.revision)
            .map_err(|mut error| {
                error.context.field = Some(crate::message("/model"));
                error
            })?;
        if !model.accepts_step_override() && request.parameters.steps.is_some() {
            let mut error = failure(
                ErrorCode::UnsupportedCapability,
                "This profile has a fixed step count. Omit steps.",
            );
            error.context.field = Some(crate::message("/parameters/steps"));
            return Err(Box::new(error));
        }
        let precision = request.parameters.precision.unwrap_or(DType::Bf16);
        if !PRECISIONS.contains(&precision) || !model.profile().precisions.contains(&precision) {
            let reason = if PRECISIONS.contains(&precision) {
                format!(
                    "{} does not support precision {precision:?}",
                    model.profile().model
                )
            } else {
                "requested precision is unsupported; see resut capabilities".into()
            };
            let mut error = failure(ErrorCode::UnsupportedCapability, &reason);
            error.context.field = Some(crate::message("/parameters/precision"));
            return Err(Box::new(error));
        }
        Ok((model, slot(model, precision), packed(precision)))
    }

    fn model(&self, id: &ModelId, revision: &GitHash) -> Api<Model> {
        Model::ALL
            .iter()
            .copied()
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

    fn plan(
        &self,
        state: &State,
        model: Model,
        index: usize,
        activation: u64,
        protect_queue: bool,
    ) -> Api<MemoryPlan> {
        let precision = PRECISIONS[index % PRECISIONS.len()];
        let requested = self.weight(state, index).ok_or_else(|| {
            let entry = &self.config.models[model as usize];
            let installed = entry.summary.state != ModelState::Absent
                || state.cached[slot(model, DType::Bf16)].is_some();
            let precision = match precision {
                DType::Bf16 => "bf16",
                DType::U8 => "u8",
                DType::U4 => "u4",
                _ => unreachable!("supported precision"),
            };
            if let Some(error) = &state.cache_error[index] {
                return Box::new(error.clone());
            }
            let reason = if installed {
                format!("Precision {precision} is not installed")
            } else {
                concat!(
                    "No installed conversion or complete verified pinned snapshot ",
                    "in the shared Hugging Face cache"
                )
                .to_owned()
            };
            let mut error = failure(
                if installed {
                    ErrorCode::UnsupportedCapability
                } else {
                    ErrorCode::Unavailable
                },
                &format!("{reason}. {}", model.install_help(precision)),
            );
            error.context.field = Some(crate::message("/parameters/precision"));
            Box::new(error)
        })?;
        let mut other_weights = 0;
        let mut protected = 0;
        for other in 0..SLOTS {
            if other != index
                && matches!(
                    state.models[other],
                    ModelState::Resident | ModelState::Loading | ModelState::Unloading
                )
            {
                let weight = state.resident_charge[other];
                other_weights += weight;
                if protect_queue && self.model_needed(state, other) {
                    protected += weight;
                }
            }
        }
        MemoryPlan::new(
            requested,
            other_weights,
            state.models[index] == ModelState::Resident,
            activation,
            backend::CACHE_BYTES,
            self.config.memory,
            protected,
        )
    }

    fn model_needed(&self, state: &State, index: usize) -> bool {
        state.active_model == Some(index) || state.jobs.needs_model(index)
    }

    fn await_pressure<'a>(&self, mut state: MutexGuard<'a, State>) -> Api<MutexGuard<'a, State>> {
        let deadline = Instant::now() + PRESSURE_GRACE;
        if check_pressure().is_err() {
            state.reclaim_requested = true;
            self.changed.notify_all();
            while let Some(delay) = admission::recheck(
                check_pressure(),
                deadline.saturating_duration_since(Instant::now()),
            )
            .map_err(|reason| Box::new(failure(ErrorCode::ResourceRefused, &reason)))?
            {
                state = self.changed.wait_timeout(state, delay).unwrap().0;
            }
        }
        Ok(state)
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
        match &command {
            Command::ModelList { page } => {
                if let Some((range, _)) =
                    resut_model_store::model_page(page, &self.config.models, |entry| {
                        entry.manifest.pipeline.as_str()
                    })
                {
                    for &model in &Model::ALL[range] {
                        self.refresh(model, true);
                    }
                }
            }
            Command::ModelInspect { model, revision } => {
                self.refresh(self.model(model, revision)?, true)
            }
            Command::Generate { request, .. }
                if request.parameters.precision.unwrap_or(DType::Bf16) == DType::Bf16 =>
            {
                let (model, _, _) = self.request_model(request)?;
                self.refresh(model, true);
            }
            _ => {}
        }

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
                let (model, index, packed) = self.request_model(&request)?;
                let settings = model.profile().settings(&request, packed)?;
                let mut activation = model.profile().activation_bytes(
                    settings.width.get(),
                    settings.height.get(),
                    PRECISIONS[index % PRECISIONS.len()],
                );
                if model.max_prompt_bytes() > 0 && self.weight(&state, index).is_some() {
                    // Tokenization can be expensive. Leave the worker and cancel requests unblocked.
                    drop(state);
                    activation += model.prompt_bytes(
                        &self.config.prompt_admission,
                        &self.config.store,
                        request.prompt.as_str(),
                    )?;
                    state = self.state.lock().unwrap();
                    state.expire_lease();
                }

                self.plan(&state, model, index, activation, false)?;
                state = self.await_pressure(state)?;
                if state.phase != DaemonState::Ready || state.maintenance_locked() {
                    return Err(lifecycle_busy(
                        "generation deferred while draining or under an idle maintenance lease",
                    ));
                }
                let plan = self.plan(&state, model, index, activation, false)?;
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
                    (index, plan),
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
                let (range, next_cursor) = resut_model_store::model_page(
                    &page, &self.config.models, |entry| entry.manifest.pipeline.as_str()
                ).ok_or_else(|| Box::new(failure(
                    ErrorCode::InvalidInput,
                    "model list requires a limit from 1 to 100 and a cursor issued by the daemon",
                )))?;
                let mut models = Vec::with_capacity(range.len());
                for &model in &Model::ALL[range] {
                    if let Some(error) = &state.cache_error[slot(model, DType::Bf16)]
                        && matches!(
                            error.code,
                            ErrorCode::Cancelled | ErrorCode::DeadlineExceeded
                        )
                    {
                        return Err(Box::new(error.clone()));
                    }
                    models.push(self.summary(&state, model));
                }
                Reply::Models {
                    models,
                    next_cursor,
                }
            }
            Command::ModelInspect { model, revision } => {
                let model = self.model(&model, &revision)?;
                let entry = &self.config.models[model as usize];
                let summary = self.summary(&state, model);
                if summary.state == ModelState::Error
                    && let Some(error) = &state.cache_error[slot(model, DType::Bf16)]
                {
                    return Err(Box::new(error.clone()));
                }
                Reply::Model {
                    model: summary,
                    manifest: Some(entry.manifest.clone()),
                }
            }
            Command::ArtifactInspect { artifact_id } => Reply::Artifact {
                artifact: state.jobs.artifact(&artifact_id)?,
            },
            Command::ArtifactExport {
                artifact_id,
                directory,
            } => {
                let (artifact, file) = state.jobs.open_artifact(&artifact_id)?;
                // The open file survives pruning. Export I/O does not hold the job lock.
                drop(state);
                artifact_export::export(artifact, file, &directory)?
            }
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
            error: Box::new(error),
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

fn worker(runtime: &Runtime, model_root: &Path) -> io::Result<()> {
    let mut residents: [_; SLOTS] = std::array::from_fn(|_| backend::Resident::default());
    #[cfg(feature = "telemetry")]
    let mut next_sample = 0;
    loop {
        let mut state = runtime.state.lock().unwrap();
        #[cfg(feature = "telemetry")]
        let mut enqueued = None;
        let mut record = loop {
            for (index, resident) in residents.iter_mut().enumerate() {
                if std::mem::take(&mut state.stale[index])
                    && state.models[index] == ModelState::Resident
                {
                    state.models[index] = ModelState::Unloading;
                    drop(state);
                    unload_model(runtime, index, resident).map_err(io::Error::other)?;
                    state = runtime.state.lock().unwrap();
                }
            }

            if std::mem::take(&mut state.reclaim_requested) {
                drop(state);
                let result = settle_pressure(
                    || Ok(()),
                    || {
                        for (index, resident) in residents.iter_mut().enumerate() {
                            reclaim_idle(runtime, index, resident)?;
                        }
                        Ok(())
                    },
                );
                if let Err(error) = result
                    && !error
                        .downcast_ref::<io::Error>()
                        .is_some_and(|error| error.kind() == io::ErrorKind::OutOfMemory)
                {
                    return Err(io::Error::other(error));
                }
                state = runtime.state.lock().unwrap();
                runtime.changed.notify_all();
            }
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
            if state
                .cached
                .iter()
                .enumerate()
                .any(|(i, c)| c.is_some() && state.models[i] == ModelState::Resident)
            {
                let (next, timeout) = runtime
                    .changed
                    .wait_timeout(state, Duration::from_secs(2))
                    .unwrap();
                state = next;
                if timeout.timed_out() {
                    drop(state);
                    for &model in Model::ALL {
                        runtime.refresh(model, false);
                    }
                    state = runtime.state.lock().unwrap();
                }
            } else {
                state = runtime.changed.wait(state).unwrap();
            }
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
        let (model, index, packed) = runtime
            .request_model(request)
            .map_err(|error| io::Error::other(error.message.as_str().to_owned()))?;
        if packed.is_none() && runtime.config.weights[index].is_none() {
            drop(state);
            runtime.refresh(model, true);
            state = runtime.state.lock().unwrap();
            if state.stale[index] && state.models[index] == ModelState::Resident {
                state.stale[index] = false;
                state.models[index] = ModelState::Unloading;
                drop(state);
                unload_model(runtime, index, &mut residents[index]).map_err(io::Error::other)?;
                state = runtime.state.lock().unwrap();
            }
        }
        let mut plan = match runtime.plan(&state, model, index, record.plan.activation_bytes, true)
        {
            Ok(plan) => plan,
            Err(error) => {
                let outcome = failed(
                    &record,
                    if error.code == ErrorCode::ResourceRefused {
                        JobFailureCode::ResourceRefused
                    } else {
                        JobFailureCode::IntegrityFailed
                    },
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
        state.active_model = Some(index);
        let cold = state.models[index] != ModelState::Resident;
        state.resident_charge[index] = runtime.weight(&state, index).expect("admitted slot");
        let charges = state.resident_charge;
        let job_id = record.snapshot.job_id.clone();
        let mut evictions = [false; SLOTS];
        if plan.residency == Residency::UnloadOther {
            state
                .jobs
                .progress(&job_id, "model_unload", Progress::Indeterminate {})?;
            for (other, evict) in evictions.iter_mut().enumerate() {
                if other != index
                    && admission::idle_resident(
                        state.models[other],
                        runtime.model_needed(&state, other),
                    )
                {
                    state.models[other] = ModelState::Unloading;
                    *evict = true;
                }
            }
        }
        drop(state);

        let deadline = wire::after(JOB_TIMEOUT_MS);
        let check_job = || -> backend::Result<()> {
            if runtime.state.lock().unwrap().jobs.cancelling(&job_id)? {
                return Err(io::Error::new(io::ErrorKind::Interrupted, "job cancelled").into());
            }
            if Instant::now() >= deadline {
                return Err(
                    io::Error::new(io::ErrorKind::TimedOut, "execution deadline exceeded").into(),
                );
            }
            Ok(())
        };
        let mut error_code = JobFailureCode::ExecutionFailed;
        let mut pressure_unload = 0;
        let result = (|| -> backend::Result<_> {
            #[cfg(feature = "telemetry")]
            let mut allocator = telemetry::Allocator::default();
            #[cfg(feature = "telemetry")]
            if let Some(trace) = &mut trace
                && trace.collectors.telemetry
            {
                allocator.start(trace);
            }
            let (before, from_requested) = residents.split_at_mut(index);
            let (resident, after) = from_requested.split_first_mut().expect("requested slot");
            if plan.residency == Residency::UnloadOther {
                #[cfg(feature = "telemetry")]
                let unload_start = telemetry::start(&trace);
                let mut unloaded = Ok(());
                for (other, other_resident) in before.iter_mut().enumerate().chain(
                    after
                        .iter_mut()
                        .enumerate()
                        .map(|(offset, resident)| (index + 1 + offset, resident)),
                ) {
                    if !evictions[other] {
                        continue;
                    }
                    #[cfg(feature = "profiling")]
                    if let Some(loaded_at) = other_resident.loaded_at.take()
                        && let Some(trace) = trace.as_mut().filter(|t| t.collectors.profiling)
                    {
                        trace.timing(
                            "model_residence_duration_ns",
                            "model_unload",
                            "resut_daemon",
                            loaded_at.elapsed(),
                        );
                    }
                    unloaded = unloaded.and(unload_model(runtime, other, other_resident));
                }
                unloaded?;
                #[cfg(feature = "telemetry")]
                telemetry::duration(&mut trace, "model_unload", unload_start);
                thread::sleep(admission::PRESSURE_POLL);
            }
            let mut checkpoint = || {
                settle_pressure(check_job, || {
                    for (other, other_resident) in before.iter_mut().enumerate().chain(
                        after
                            .iter_mut()
                            .enumerate()
                            .map(|(offset, resident)| (index + 1 + offset, resident)),
                    ) {
                        if reclaim_idle(runtime, other, other_resident)? {
                            pressure_unload += charges[other];
                        }
                    }
                    Ok(())
                })
            };
            checkpoint()?;
            if cold {
                #[cfg(feature = "telemetry")]
                let load_start = telemetry::start(&trace);
                model_stage(runtime, &job_id, index, ModelState::Loading, "model_load")?;
                let cached = backend::verify(&runtime.config.store, model, packed)
                    .inspect_err(|_| error_code = JobFailureCode::IntegrityFailed)?;
                checkpoint()?;
                backend::configure(runtime.config.memory.budget)?;
                #[cfg(feature = "telemetry")]
                if let Some(trace) = trace.as_mut().filter(|t| t.collectors.telemetry) {
                    allocator.before_load(trace);
                }
                resident.load(model, cached, model_root, packed, &mut checkpoint)?;
                #[cfg(feature = "telemetry")]
                if runtime.config.telemetry.telemetry() {
                    resident.loads += 1;
                }
                #[cfg(feature = "profiling")]
                if runtime.config.telemetry.profiling() {
                    resident.loaded_at = Some(Instant::now());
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
                &job_id,
                "text_encoder",
                Progress::Indeterminate {},
            )?;
            let png = resident.generate(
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
                            .progress(&job_id, stage, progress)?;
                    }
                    Ok(())
                },
                #[cfg(feature = "telemetry")]
                trace.as_mut(),
            )?;
            checkpoint()?;

            let measurements = Vec::new();
            #[cfg(feature = "telemetry")]
            let measurements = {
                let mut observed = plan;
                observed.record_pressure_unload(pressure_unload);
                if let Some(trace) = &mut trace {
                    telemetry::describe(trace, observed, cold);
                }
                match trace.as_mut().filter(|t| t.collectors.telemetry) {
                    Some(trace) => allocator.finish(trace, observed, resident.loads),
                    None => measurements,
                }
            };
            Ok((png, measurements))
        })();

        let mut state = runtime.state.lock().unwrap();
        if pressure_unload > 0 {
            plan.record_pressure_unload(pressure_unload);
            state.jobs.record_plan(&mut record, plan)?;
        }
        let cancelling = state.jobs.cancelling(&job_id)?;
        if state.models[index] == ModelState::Loading {
            state.models[index] = if cancelling
                || result
                    .as_ref()
                    .err()
                    .is_some_and(|error| pressure_refusal(error.as_ref()))
            {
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
        state.jobs.complete(&job_id, outcome)?;
        state.active_model = None;
        runtime.changed.notify_all();
    }
}

fn pressure_refusal(error: &(dyn std::error::Error + 'static)) -> bool {
    error
        .downcast_ref::<io::Error>()
        .is_some_and(|error| error.kind() == io::ErrorKind::OutOfMemory)
}

fn settle_pressure(
    check_job: impl Fn() -> backend::Result<()>,
    mut reclaim: impl FnMut() -> backend::Result<()>,
) -> backend::Result<()> {
    check_job()?;
    let mut pressure = check_pressure();
    if pressure.is_ok() {
        return Ok(());
    }
    let deadline = Instant::now() + PRESSURE_GRACE;
    reclaim()?;
    backend::clear_cache()?;
    loop {
        let Some(delay) =
            admission::recheck(pressure, deadline.saturating_duration_since(Instant::now()))
                .map_err(|reason| io::Error::new(io::ErrorKind::OutOfMemory, reason))?
        else {
            return Ok(());
        };
        thread::sleep(delay);
        check_job()?;
        pressure = check_pressure();
        if pressure.is_err() && Instant::now() < deadline {
            reclaim()?;
        }
    }
}

fn reclaim_idle(
    runtime: &Runtime,
    index: usize,
    resident: &mut backend::Resident,
) -> backend::Result<bool> {
    let mut state = runtime.state.lock().unwrap();
    if !admission::idle_resident(state.models[index], runtime.model_needed(&state, index)) {
        return Ok(false);
    }
    state.models[index] = ModelState::Unloading;
    drop(state);
    #[cfg(feature = "profiling")]
    {
        resident.loaded_at = None;
    }
    unload_model(runtime, index, resident)?;
    Ok(true)
}

fn unload_model(
    runtime: &Runtime,
    index: usize,
    resident: &mut backend::Resident,
) -> backend::Result<()> {
    let result = resident.unload();
    runtime.state.lock().unwrap().models[index] = if result.is_ok() {
        ModelState::Available
    } else {
        ModelState::Error
    };
    result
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
