use std::{
    collections::{HashMap, VecDeque},
    io,
    sync::mpsc::{self, Receiver, SyncSender},
    time::Instant,
};

use resut_contracts::*;

use super::{
    admission::MemoryPlan,
    store::{Record, Store},
};
use crate::{count, failure, id, now};

pub(super) type Api<T> = Result<T, Box<StructuredError>>;

pub(super) struct Watch {
    pub job: Identifier,
    pub token: u64,
    pub receiver: Receiver<JobEvent>,
}

pub(super) struct Jobs {
    store: Store,
    queue: VecDeque<(Identifier, Instant, ModelId)>,
    pub active: Option<Identifier>,
    subscribers: HashMap<Identifier, Vec<(u64, SyncSender<JobEvent>)>>,
    next_watch: u64,
}

impl Jobs {
    pub fn new(store: Store) -> Self {
        Self {
            store,
            queue: VecDeque::new(),
            active: None,
            subscribers: HashMap::new(),
            next_watch: 0,
        }
    }

    pub fn waiting(&self) -> usize {
        self.queue.len()
    }

    pub fn needs_model(&self, model: &ModelId) -> bool {
        self.queue.iter().any(|(_, _, queued)| queued == model)
    }

    pub fn submit(
        &mut self,
        engine: &BuildIdentity,
        request: GenerationRequest,
        settings: EffectiveSettings,
        plan: MemoryPlan,
        watch: bool,
    ) -> Api<(JobSubmission, Option<Watch>)> {
        let job_id = new_id();
        let accepted_at = now();
        let record = Record {
            snapshot: JobSnapshot {
                engine: engine.clone(),
                job_id: job_id.clone(),
                state: JobState::Queued,
                request,
                effective_settings: Some(Box::new(settings)),
                outcome: None,
            },
            sequence: 0,
            accepted_at,
            completed_at: None,
            plan,
        };
        self.store.insert(&record).map_err(storage)?;
        self.queue.push_back((
            job_id.clone(),
            Instant::now(),
            record.snapshot.request.model.clone(),
        ));
        let receiver = watch.then(|| self.subscribe(&job_id));
        self.broadcast(&job_id, 0, Event::Queued {});
        Ok((
            JobSubmission {
                job_id,
                accepted_at_unix_ms: accepted_at,
            },
            receiver,
        ))
    }

    pub fn page(&self, page: Page) -> Api<Reply> {
        if page.limit.get() > 100 {
            return Err(Box::new(failure(
                ErrorCode::InvalidInput,
                "list limit must be from 1 to 100",
            )));
        }
        let (jobs, next_cursor) = self.store.page(page).map_err(storage)?;
        Ok(Reply::Jobs { jobs, next_cursor })
    }

    pub fn artifact(&self, id: &Identifier) -> Api<Artifact> {
        self.store
            .artifact(id)
            .map_err(|error| Box::new(failure(ErrorCode::IntegrityFailed, &error.to_string())))?
            .ok_or_else(|| {
                Box::new(failure(
                    ErrorCode::NotFound,
                    "unknown or expired artifact ID",
                ))
            })
    }

    pub fn open_artifact(&self, id: &Identifier) -> Api<(Artifact, std::fs::File)> {
        let mut error = match self.store.open_artifact(id) {
            Ok(Some(source)) => return Ok(source),
            Ok(None) => failure(ErrorCode::NotFound, "unknown or expired artifact ID"),
            Err(_) => failure(
                ErrorCode::IntegrityFailed,
                "cannot open the indexed artifact",
            ),
        };
        error.context.resource = Some(id.clone());
        Err(Box::new(error))
    }

    fn get(&self, job_id: &Identifier) -> Api<Record> {
        self.store
            .get(job_id)
            .map_err(storage)?
            .ok_or_else(|| Box::new(failure(ErrorCode::NotFound, "unknown or expired job ID")))
    }

    pub fn status(&self, job_id: &Identifier) -> Api<Reply> {
        Ok(Reply::Job {
            job: Box::new(self.get(job_id)?.snapshot),
        })
    }

    pub fn watch(&mut self, job_id: &Identifier) -> Api<Watch> {
        let record = self.get(job_id)?;
        if let Some(result) = record.result() {
            let (sender, receiver) = mpsc::sync_channel(1);
            let _ = sender.try_send(event(
                job_id,
                record.sequence,
                Event::Result {
                    result: Box::new(result),
                },
            ));
            return Ok(Watch {
                job: job_id.clone(),
                token: 0,
                receiver,
            });
        }
        if record.snapshot.state == JobState::Queued {
            let receiver = self.subscribe(job_id);
            if let Some((_, sender)) = self
                .subscribers
                .get(job_id)
                .and_then(|subscribers| subscribers.last())
            {
                let _ = sender.try_send(event(job_id, 0, Event::Queued {}));
            }
            return Ok(receiver);
        }
        Ok(self.subscribe(job_id))
    }

    fn subscribe(&mut self, job_id: &Identifier) -> Watch {
        let (sender, receiver) = mpsc::sync_channel(16);
        self.next_watch += 1;
        let token = self.next_watch;
        self.subscribers
            .entry(job_id.clone())
            .or_default()
            .push((token, sender));
        Watch {
            job: job_id.clone(),
            token,
            receiver,
        }
    }

    pub fn unsubscribe(&mut self, watch: &Watch) {
        if let Some(subscribers) = self.subscribers.get_mut(&watch.job) {
            subscribers.retain(|(token, _)| *token != watch.token);
            if subscribers.is_empty() {
                self.subscribers.remove(&watch.job);
            }
        }
    }

    fn broadcast(&mut self, job_id: &Identifier, sequence: u64, change: Event) {
        if let Some(subscribers) = self.subscribers.get_mut(job_id) {
            let event = event(job_id, sequence, change);
            subscribers.retain(|(_, sender)| sender.try_send(event.clone()).is_ok());
        }
    }

    pub fn cancel(&mut self, job_id: &Identifier) -> Api<Reply> {
        let mut record = self.get(job_id)?;
        match record.snapshot.state {
            JobState::Queued => {
                self.finish(record.clone(), cancelled(&record))
                    .map_err(storage)?;
                self.queue.retain(|(queued, _, _)| queued != job_id);
                record = self.get(job_id)?;
            }
            JobState::Running => self
                .transition(&mut record, JobState::Cancelling)
                .map_err(storage)?,
            _ => {}
        }
        Ok(Reply::Job {
            job: Box::new(record.snapshot),
        })
    }

    pub fn expire_queued(&mut self, queue_timeout_ms: u64) -> io::Result<()> {
        while let Some((id, admitted, _)) = self.queue.front() {
            if admitted.elapsed().as_millis() < u128::from(queue_timeout_ms) {
                break;
            }
            let record = self.queued_record(id)?;
            let outcome = failed(
                &record,
                JobFailureCode::DeadlineExceeded,
                "job expired in the queue",
            );
            self.finish(record, outcome)?;
            self.queue.pop_front();
        }
        Ok(())
    }

    pub fn next(
        &mut self,
        queue_timeout_ms: u64,
        #[cfg(feature = "telemetry")] enqueued: &mut Option<Instant>,
    ) -> io::Result<Option<Record>> {
        self.expire_queued(queue_timeout_ms)?;
        let Some((id, _, _)) = self.queue.front() else {
            return Ok(None);
        };
        let mut record = self.queued_record(id)?;
        self.transition(&mut record, JobState::Running)?;
        let next = self.queue.pop_front();
        #[cfg(feature = "telemetry")]
        {
            *enqueued = next.as_ref().map(|(_, time, _)| *time);
        }
        self.active = next.map(|(id, _, _)| id);
        Ok(Some(record))
    }

    fn queued_record(&self, id: &Identifier) -> io::Result<Record> {
        self.store
            .get(id)?
            .ok_or_else(|| io::Error::other("queued record missing"))
    }

    pub fn cancelling(&self, id: &Identifier) -> io::Result<bool> {
        Ok(self
            .store
            .get(id)?
            .is_some_and(|job| job.snapshot.state == JobState::Cancelling))
    }

    pub fn record_plan(&self, record: &mut Record, plan: MemoryPlan) -> io::Result<()> {
        record.plan = plan;
        self.store.record_plan(record)
    }

    fn transition(&mut self, record: &mut Record, state: JobState) -> io::Result<()> {
        let transition = edge(record.snapshot.state, state)?;
        record.sequence += 1;
        record.snapshot.state = state;
        self.store.update(record)?;
        self.broadcast(
            &record.snapshot.job_id,
            record.sequence,
            Event::Transition { transition },
        );
        Ok(())
    }

    pub fn progress(
        &mut self,
        job_id: &Identifier,
        stage: &str,
        progress: Progress,
    ) -> io::Result<()> {
        let mut record = self
            .store
            .get(job_id)?
            .ok_or_else(|| io::Error::other("active record missing"))?;
        if record.snapshot.state != JobState::Running {
            return Ok(());
        }
        record.sequence += 1;
        self.store.update(&record)?;
        self.broadcast(
            job_id,
            record.sequence,
            Event::Progress {
                stage: id(stage),
                progress,
            },
        );
        Ok(())
    }

    pub fn complete(&mut self, job_id: &Identifier, outcome: JobOutcome) -> io::Result<()> {
        let record = self
            .store
            .get(job_id)?
            .ok_or_else(|| io::Error::other("active record missing"))?;
        let outcome = if record.snapshot.state == JobState::Cancelling {
            cancelled(&record)
        } else {
            outcome
        };
        self.finish(record, outcome)?;
        self.active = None;
        Ok(())
    }

    pub fn output(&mut self, record: &Record, png: &[u8]) -> io::Result<Artifact> {
        self.store.prune(png.len() as u64)?;
        self.store.publish(
            png,
            record.snapshot.request.width,
            record.snapshot.request.height,
        )
    }

    fn finish(&mut self, mut record: Record, outcome: JobOutcome) -> io::Result<()> {
        let state = match outcome {
            JobOutcome::Succeeded { .. } => JobState::Succeeded,
            JobOutcome::Failed { .. } => JobState::Failed,
            JobOutcome::Cancelled { .. } => JobState::Cancelled,
            JobOutcome::Interrupted { .. } => JobState::Interrupted,
        };
        let transition = edge(record.snapshot.state, state)?;
        record.sequence += 2;
        record.snapshot.state = state;
        record.snapshot.outcome = Some(Box::new(outcome));
        record.completed_at = Some(now());
        self.store.update(&record)?;
        let id = &record.snapshot.job_id;
        self.broadcast(id, record.sequence - 1, Event::Transition { transition });
        self.broadcast(
            id,
            record.sequence,
            Event::Result {
                result: Box::new(record.result().unwrap()),
            },
        );
        self.subscribers.remove(id);
        Ok(())
    }
}

fn edge(start: JobState, end: JobState) -> io::Result<JobTransition> {
    JobTransition::new(start, end)
        .ok_or_else(|| io::Error::other(format!("invalid job transition {start:?} to {end:?}")))
}

fn event(job_id: &Identifier, sequence: u64, event: Event) -> JobEvent {
    JobEvent {
        event_revision: Revision1::V1,
        job_id: job_id.clone(),
        sequence: count(sequence),
        timestamp_unix_ms: now(),
        event,
    }
}

pub(super) fn failed(record: &Record, code: JobFailureCode, reason: &str) -> JobOutcome {
    let mut error = failure(code, reason);
    error.context.job_id = Some(record.snapshot.job_id.clone());
    JobOutcome::Failed { error }
}

pub(super) fn cancelled(record: &Record) -> JobOutcome {
    let mut error = failure(CancelledCode::Cancelled, "job was cancelled");
    error.context.job_id = Some(record.snapshot.job_id.clone());
    JobOutcome::Cancelled { error }
}

pub(super) fn storage(error: io::Error) -> Box<StructuredError> {
    let code = match error.kind() {
        io::ErrorKind::InvalidInput => ErrorCode::InvalidInput,
        io::ErrorKind::StorageFull | io::ErrorKind::QuotaExceeded => ErrorCode::ResourceRefused,
        _ => ErrorCode::ExecutionFailed,
    };
    Box::new(failure(code, &error.to_string()))
}

fn new_id() -> Identifier {
    let mut bytes = [0u8; 16];
    // arc4random_buf writes exactly the length passed into this local array.
    unsafe {
        libc::arc4random_buf(bytes.as_mut_ptr().cast(), bytes.len());
    }
    let hex = crate::hex(&bytes);
    id(&format!("job-{hex}"))
}
