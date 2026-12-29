//! Exercise the real FIFO worker with in-memory handles and controlled checkpoints.
use std::cell::{Cell, RefCell};
use std::sync::mpsc::{self, Receiver, SyncSender};

use super::*;
use Model::{Fixture, Flux, ZImage};
use resut_model_mlx::service::{ProgressUpdate, PromptLimit, ReferenceProfile};

const GIB: u64 = 1 << 30;
pub(super) const PROFILE: ReferenceProfile = ReferenceProfile {
    model: "test/fixture",
    revision: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    compute_dtype: DType::Bf16,
    vae_weights: DType::F32,
    vae_dtype: DType::F32,
    accelerated_fp32_max_area: None,
    dimensions: (256, 512, 16),
    max_image_area: 512 * 512,
    prompt_limit: PromptLimit::Scalars(16_384),
    fixed_activation_bytes: GIB,
    reference_bytes_per_pixel: 2048,
    steps: (1, 1, 1),
    guidance: Some(0.0),
    scheduler: "test",
};

thread_local! {
    static PRESSURE: Cell<bool> = const { Cell::new(false) };
    static PAUSE: RefCell<Option<(SyncSender<()>, Receiver<()>)>> = const { RefCell::new(None) };
}

pub(super) fn check_pressure() -> Result<(), String> {
    if PRESSURE.replace(false) {
        Err("pressure".into())
    } else {
        Ok(())
    }
}

pub(super) fn clear_cache() -> backend::Result<()> {
    Ok(())
}
pub(super) fn configure(_: u64) -> backend::Result<()> {
    Ok(())
}
pub(super) fn verify(
    _: &ReadLease,
    _: Model,
) -> Result<Option<resut_model_store::CachedWeights>, resut_model_store::Failure> {
    Ok(None)
}

pub(super) struct Pipeline(Model);

impl Pipeline {
    pub(super) fn load(
        model: Model,
        _: Option<resut_model_store::CachedWeights>,
        _: &Path,
        mut checkpoint: impl FnMut() -> backend::Result<()>,
    ) -> backend::Result<Self> {
        if model == Fixture
            && let Some((started, resume)) = PAUSE.take()
        {
            started.send(()).unwrap();
            resume.recv_timeout(Duration::from_secs(5)).unwrap();
        }
        checkpoint()?;
        Ok(Self(model))
    }

    pub(super) fn generate(
        &self,
        request: &GenerationRequest,
        settings: &EffectiveSettings,
        mut checkpoint: impl FnMut(ProgressUpdate<'static>) -> backend::Result<()>,
        #[cfg(feature = "telemetry")] _: Option<&mut resut_model_mlx::telemetry::Trace>,
    ) -> backend::Result<Vec<u8>> {
        assert_eq!(request.model.as_str(), self.0.profile().model);
        assert_eq!(settings.model, request.model);
        if request.prompt.as_str() == "pressure" {
            PRESSURE.set(true);
        }
        checkpoint(None)?;
        Ok(vec![self.0 as u8])
    }
}

fn runtime(root: &Path, budget: u64, installed: bool) -> Runtime {
    let lease = ReadLease::open(&root.join("models")).unwrap();
    let mut entries = Vec::new();
    for &model in Model::ALL {
        let mut entry = if model == Fixture {
            let model = ModelId::new(PROFILE.model.into()).unwrap();
            let revision = GitHash::new(PROFILE.revision.into()).unwrap();
            ModelEntry {
                summary: ModelSummary {
                    license: None,
                    cache_bytes: None,
                    model: model.clone(),
                    revision: revision.clone(),
                    state: ModelState::Absent,
                    store_bytes: count(0),
                    original_bytes: Some(count(0)),
                    partial_bytes: Some(count(0)),
                    referenced: false,
                    installed_precisions: Some(vec![]),
                },
                manifest: ModelManifest {
                    manifest_revision: Revision1::V1,
                    upstream_repository: model.clone(),
                    model,
                    revision,
                    license: crate::message("MIT"),
                    pipeline: id("fixture"),
                    pipeline_revision: positive(1),
                    files: vec![],
                    conversion: None,
                },
            }
        } else {
            ModelEntry::open(&lease, model).unwrap()
        };
        let weights = match model {
            Flux => 10,
            ZImage => 12,
            Model::Flux3 => 16,
            Model::QwenImage | Model::QwenImageTurbo => 29,
            Fixture => {
                if installed {
                    9
                } else {
                    0
                }
            }
        };
        if weights > 0 {
            entry.summary.state = ModelState::Available;
            entry.summary.store_bytes = count(weights * GIB);
            entry.summary.installed_precisions = Some(vec![InstalledPrecision {
                source: Some(ModelSource::EngineStore),
                precision: DType::Bf16,
                profile: Profile::Reference,
                state: ModelState::Available,
                store_bytes: count(weights * GIB),
                admissible_max_square: None,
            }]);
        }
        entries.push(entry);
    }
    let hardware = Environment {
        os: id("macos"),
        os_version: id("test"),
        architecture: id("test"),
        hardware: crate::message("test"),
        memory_bytes: positive(64 * GIB),
    };
    let runtime = Runtime::new(
        store::Store::open(&root.join("data")).unwrap(),
        lease,
        entries,
        hardware,
        MemoryLimits::new(64 * GIB, budget, true),
        ProtocolLimits::default(),
    )
    .unwrap();
    #[cfg(feature = "telemetry")]
    let runtime = {
        let mut runtime = runtime;
        runtime.config.telemetry.disable();
        runtime
    };
    runtime
}

fn reply(runtime: &Runtime, command: Command) -> Api<Reply> {
    let Action::Reply(reply) = runtime.execute(command)? else {
        panic!("expected direct reply")
    };
    Ok(*reply)
}

fn generate(model: Model, precision: DType, prompt: &str) -> Command {
    let profile = model.profile();
    serde_json::from_value(serde_json::json!({
        "op":"generate", "delivery":"detach", "request":{
            "request_revision":1,"task":"text_to_image","model":profile.model,"revision":profile.revision,
            "seed":"0000000000000001","prompt":prompt,"profile":"reference",
            "parameters":{"precision":precision},"width":256,"height":256
        }
    })).unwrap()
}

fn submit(runtime: &Runtime, model: Model, prompt: &str) -> Identifier {
    let Reply::Accepted { submission } =
        reply(runtime, generate(model, DType::Bf16, prompt)).unwrap()
    else {
        panic!()
    };
    submission.job_id
}

fn job(runtime: &Runtime, id: &Identifier) -> JobSnapshot {
    let Reply::Job { job } = reply(runtime, Command::JobStatus { job_id: id.clone() }).unwrap()
    else {
        panic!()
    };
    *job
}

fn drain(runtime: &Runtime) {
    runtime.state.lock().unwrap().stop = true;
    worker(runtime, Path::new(".")).unwrap();
}

fn state(runtime: &Runtime, model: Model) -> ModelState {
    runtime.summary(&runtime.state.lock().unwrap(), model).state
}

#[test]
fn pages_and_refusals_include_uninstalled_entries() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = runtime(&temp.path().canonicalize().unwrap(), 26 * GIB, false);
    let list = |cursor, limit| {
        reply(
            &runtime,
            Command::ModelList {
                page: Page {
                    cursor,
                    limit: positive(limit),
                },
            },
        )
    };
    let capabilities = runtime.capabilities();
    assert_eq!(capabilities.models.len(), Model::ALL.len());
    let mut cursor = None;
    for (&model, capability) in Model::ALL.iter().zip(&capabilities.models) {
        let Reply::Models {
            models,
            next_cursor,
        } = list(cursor, 1).unwrap()
        else {
            panic!()
        };
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].model, capability.model);
        assert_eq!(models[0].model.as_str(), model.profile().model);
        assert_eq!(models[0].revision, capability.revision);
        cursor = next_cursor;
    }
    assert!(cursor.is_none());
    let Reply::Models {
        models,
        next_cursor,
    } = list(None, 2).unwrap()
    else {
        panic!()
    };
    assert_eq!(models.len(), 2);
    assert_eq!(next_cursor, Some(id("z-image-turbo")));
    for cursor in ["unknown", "fixture"] {
        assert_eq!(
            list(Some(id(cursor)), 1).unwrap_err().code,
            ErrorCode::InvalidInput
        );
    }
    let absent = &capabilities.models[Fixture as usize];
    assert_eq!(absent.state, ModelState::Absent);
    assert_eq!(absent.admissible_max_square, Some(count(0)));
    for (precision, code) in [
        (DType::Bf16, ErrorCode::Unavailable),
        (DType::U4, ErrorCode::UnsupportedCapability),
        (DType::U8, ErrorCode::UnsupportedCapability),
    ] {
        let error = reply(&runtime, generate(Fixture, precision, "test")).unwrap_err();
        assert_eq!(error.code, code);
        assert_eq!(
            error.context.field.unwrap().as_str(),
            "/parameters/precision"
        );
    }
    assert_eq!(runtime.state.lock().unwrap().jobs.waiting(), 0);
    let first = submit(&runtime, Flux, "test");
    let second = submit(&runtime, ZImage, "test");
    drain(&runtime);
    for id in [first, second] {
        assert_eq!(job(&runtime, &id).state, JobState::Succeeded);
    }
    assert_eq!(state(&runtime, Fixture), ModelState::Absent);
}

#[test]
fn dispatch_replans_with_queue_protection_and_cancellation() {
    for cancel in [false, true] {
        let temp = tempfile::tempdir().unwrap();
        let runtime = runtime(&temp.path().canonicalize().unwrap(), 26 * GIB, true);
        let first = submit(&runtime, Flux, "first");
        let second = submit(&runtime, ZImage, "second");
        let switched = submit(&runtime, Fixture, "switch");
        let queued = submit(&runtime, Flux, "queued");
        let last = submit(&runtime, ZImage, "last");
        if cancel {
            reply(
                &runtime,
                Command::JobCancel {
                    job_id: queued.clone(),
                },
            )
            .unwrap();
        }
        drain(&runtime);
        for id in [first, second, last] {
            assert_eq!(job(&runtime, &id).state, JobState::Succeeded);
        }
        let switched = job(&runtime, &switched);
        if cancel {
            assert_eq!(job(&runtime, &queued).state, JobState::Cancelled);
            assert_eq!(switched.state, JobState::Succeeded);
            let settings = switched.effective_settings.unwrap();
            let vae = settings
                .precision
                .iter()
                .find(|row| row.component.as_str() == "vae")
                .unwrap();
            assert_eq!((vae.weights, vae.arithmetic), (DType::F32, DType::F32));
            assert_eq!(state(&runtime, Flux), ModelState::Available);
            assert_eq!(state(&runtime, Fixture), ModelState::Resident);
        } else {
            assert!(
                matches!(switched.outcome.as_deref(), Some(JobOutcome::Failed { error, .. }) if error.code == JobFailureCode::ResourceRefused)
            );
            assert_eq!(job(&runtime, &queued).state, JobState::Succeeded);
            assert_eq!(state(&runtime, Flux), ModelState::Resident);
            assert_eq!(state(&runtime, Fixture), ModelState::Available);
        }
        assert_eq!(state(&runtime, ZImage), ModelState::Resident);
    }
}

#[test]
fn pressure_reclaims_idle_handles_but_preserves_active_and_queued_slots() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = runtime(&temp.path().canonicalize().unwrap(), 48 * GIB, true);
    let jobs = [
        submit(&runtime, Flux, "first"),
        submit(&runtime, ZImage, "second"),
        submit(&runtime, Fixture, "pressure"),
        submit(&runtime, Flux, "again"),
    ];
    drain(&runtime);
    for id in jobs {
        assert_eq!(job(&runtime, &id).state, JobState::Succeeded);
    }
    assert_eq!(state(&runtime, Flux), ModelState::Resident);
    assert_eq!(state(&runtime, ZImage), ModelState::Available);
    assert_eq!(state(&runtime, Fixture), ModelState::Resident);
}

#[test]
fn cancellation_during_load_keeps_completed_evictions_and_allows_retry() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = runtime(&temp.path().canonicalize().unwrap(), 26 * GIB, true);
    submit(&runtime, Flux, "first");
    submit(&runtime, ZImage, "second");
    let loading = submit(&runtime, Fixture, "cancel");
    let (started, wait) = mpsc::sync_channel(0);
    let (resume, paused) = mpsc::channel();
    thread::scope(|scope| {
        let runtime = &runtime;
        scope.spawn(move || {
            PAUSE.set(Some((started, paused)));
            worker(runtime, Path::new(".")).unwrap();
        });
        wait.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(state(runtime, Fixture), ModelState::Loading);
        assert_eq!(state(runtime, Flux), ModelState::Available);
        assert_eq!(state(runtime, ZImage), ModelState::Available);
        reply(
            runtime,
            Command::JobCancel {
                job_id: loading.clone(),
            },
        )
        .unwrap();
        runtime.state.lock().unwrap().stop = true;
        resume.send(()).unwrap();
    });
    assert_eq!(job(&runtime, &loading).state, JobState::Cancelled);
    assert_eq!(state(&runtime, Fixture), ModelState::Available);
    let retry = submit(&runtime, Fixture, "retry");
    drain(&runtime);
    assert_eq!(job(&runtime, &retry).state, JobState::Succeeded);
}

#[test]
fn reference_only_admission_uses_its_own_workspace_rate_and_exact_budget() {
    // At 256 square: 9 GiB weights, 1 GiB fixed, 128 MiB activations, 384 MiB cache.
    let peak = 10 * GIB + (512 << 20);
    for budget in [peak - 1, peak] {
        let temp = tempfile::tempdir().unwrap();
        let runtime = runtime(&temp.path().canonicalize().unwrap(), budget, true);
        let caps = runtime.capabilities();
        let model = &caps.models[Fixture as usize];
        assert_eq!(model.precision, [DType::Bf16]);
        assert_eq!(model.profiles, [Profile::Reference]);
        for precision in [DType::U4, DType::U8] {
            let error = reply(&runtime, generate(Fixture, precision, "test")).unwrap_err();
            assert_eq!(error.code, ErrorCode::UnsupportedCapability);
            assert!(error.message.as_str().contains(PROFILE.model));
        }
        let result = reply(&runtime, generate(Fixture, DType::Bf16, "test"));
        if budget < peak {
            assert_eq!(model.admissible_max_square, Some(count(0)));
            assert_eq!(result.unwrap_err().code, ErrorCode::ResourceRefused);
            assert_eq!(runtime.state.lock().unwrap().jobs.waiting(), 0);
        } else {
            assert_eq!(model.admissible_max_square, Some(count(256)));
            assert!(matches!(result, Ok(Reply::Accepted { .. })));
        }
    }
}

#[test]
fn scalar_bound_still_applies_to_the_original_profiles() {
    for model in [Flux, ZImage] {
        assert!(
            model
                .profile()
                .capability(ModelState::Absent)
                .max_prompt_tokens
                .is_none()
        );
        for len in [16_384, 16_385] {
            let Command::Generate { request, .. } = generate(model, DType::Bf16, &"é".repeat(len))
            else {
                unreachable!()
            };
            let settings = model.profile().settings(&request);
            if len == 16_384 {
                settings.unwrap();
            } else {
                let error = settings.unwrap_err();
                assert_eq!(error.code, ErrorCode::InvalidInput);
                assert_eq!(error.context.field.unwrap().as_str(), "/prompt");
            }
        }
    }
}

#[test]
fn flux3_discovery_reserves_the_longest_prompt_but_shorter_jobs_can_fit() {
    let model = Model::Flux3;
    let weights = 17_192_561_420;
    let image = model.profile().activation_bytes(2048, 2048);
    let longest = model.max_prompt_bytes();
    assert_eq!(longest, 4 * GIB);
    let peak = weights + image + longest + backend::CACHE_BYTES;
    let plan = |budget, text| {
        admission::MemoryPlan::new(
            weights,
            0,
            false,
            image + text,
            backend::CACHE_BYTES,
            MemoryLimits::new(64 * GIB, budget, true),
            0,
        )
    };
    assert_eq!(peak, 17_192_561_420 + 31 * GIB + (384 << 20));
    assert!(plan(48 * GIB, longest).is_ok());
    assert!(plan(peak, longest).is_ok());
    assert_eq!(
        plan(peak - 1, longest).err().unwrap().code,
        ErrorCode::ResourceRefused
    );
    let shorter = resut_flux3::service::text_allowance(8160);
    assert_eq!(longest - shorter, 16 << 20);
    assert!(plan(peak - 1, shorter).is_ok());
}

#[test]
fn discovery_checks_every_aligned_square_with_full_text_reserve() {
    // The test store reports a 16 GiB conversion. The full prompt costs
    // 4 GiB, even when a client is only asking about supported sizes.
    let at_1200 = 16 * GIB + 13 * GIB + 3584 * 1200 * 1200 + 4 * GIB + (384 << 20);
    for (budget, expected) in [(48 * GIB, 2048), (at_1200, 1200), (at_1200 - 1, 1184)] {
        let temp = tempfile::tempdir().unwrap();
        let runtime = runtime(&temp.path().canonicalize().unwrap(), budget, false);
        let caps = runtime.capabilities();
        let model = &caps.models[Model::Flux3 as usize];
        assert_eq!(model.admissible_max_square, Some(count(expected)));
        assert_eq!(
            model.installed_precisions.as_ref().unwrap()[0].admissible_max_square,
            Some(count(expected))
        );
    }
}

thread_local! {
    pub(super) static HUB: Cell<Option<resut_model_store::CacheInfo>> = const { Cell::new(None) };
}

#[test]
fn live_cache_appearance_admission_disappearance_and_replacement() {
    let info = resut_model_store::CacheInfo {
        fingerprint: [1; 32],
        bytes: 24 * GIB,
        weight_bytes: 9 * GIB,
    };
    let peak = 10 * GIB + (512 << 20);
    for budget in [peak - 1, peak] {
        let temp = tempfile::tempdir().unwrap();
        let runtime = runtime(&temp.path().canonicalize().unwrap(), budget, false);
        HUB.set(None);
        assert_eq!(
            runtime.capabilities().models[Fixture as usize].state,
            ModelState::Absent
        );
        HUB.set(Some(info));
        let caps = runtime.capabilities();
        let model = &caps.models[Fixture as usize];
        assert_eq!(model.cache_bytes, Some(count(24 * GIB)));
        assert_eq!(model.store_bytes, Some(count(0)));
        assert_eq!(
            model.installed_precisions.as_ref().unwrap()[0].source,
            Some(ModelSource::HuggingFaceCache)
        );
        if budget < peak {
            assert_eq!(
                reply(&runtime, generate(Fixture, DType::Bf16, "test"))
                    .unwrap_err()
                    .code,
                ErrorCode::ResourceRefused
            );
            continue;
        }
        let queued = submit(&runtime, Fixture, "queued");
        HUB.set(None);
        drain(&runtime);
        assert_eq!(job(&runtime, &queued).state, JobState::Failed);
        HUB.set(Some(info));
        let loaded = submit(&runtime, Fixture, "load");
        drain(&runtime);
        assert_eq!(job(&runtime, &loaded).state, JobState::Succeeded);
        assert_eq!(state(&runtime, Fixture), ModelState::Resident);
        HUB.set(None);
        assert_eq!(
            runtime.capabilities().models[Fixture as usize].state,
            ModelState::Absent
        );
        let error = reply(&runtime, generate(Fixture, DType::Bf16, "deleted")).unwrap_err();
        assert_eq!(error.code, ErrorCode::Unavailable);
        assert!(error.message.as_str().contains("shared Hugging Face cache"));
        HUB.set(Some(resut_model_store::CacheInfo {
            fingerprint: [2; 32],
            ..info
        }));
        let restored = submit(&runtime, Fixture, "restored");
        drain(&runtime);
        assert_eq!(job(&runtime, &restored).state, JobState::Succeeded);
    }
    HUB.set(None);
}

#[test]
fn qwen_native_admission_includes_load_scratch_and_every_text_prefix() {
    let weights = 30_379_334_224;
    let stored_vae = 506_140_968;
    for (model, vae_copy) in [(Model::QwenImage, 0), (Model::QwenImageTurbo, stored_vae)] {
        let image = model.profile().activation_bytes(2048, 2048);
        assert_eq!(
            image,
            resut_model_store::QWEN_LOAD_TEMPORARY_BYTES + (512 << 20) + 10 * GIB + vae_copy
        );
        let text = model.max_prompt_bytes();
        assert_eq!(text, 8191 * (768 << 10));
        assert_eq!(model.private_weight_charge(weights - vae_copy), weights);
        let peak = weights + image + text + backend::CACHE_BYTES;
        assert_eq!(peak, 49_743_649_360 + vae_copy);
        let plan = |budget| {
            admission::MemoryPlan::new(
                weights,
                0,
                false,
                image + text,
                backend::CACHE_BYTES,
                MemoryLimits::new(64 * GIB, budget, true),
                0,
            )
        };
        assert!(plan(48 * GIB).is_ok());
        assert!(plan(peak).is_ok());
        assert_eq!(
            plan(peak - 1).err().unwrap().code,
            ErrorCode::ResourceRefused
        );
    }
}
