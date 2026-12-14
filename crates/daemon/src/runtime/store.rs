use std::{
    fs::File,
    io::{self, Read, Seek, Write},
    path::Path,
};

use resut_contracts::*;
use rustix::fs::{self as at, AtFlags, Mode, OFlags};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256 as Hasher};

use super::{
    admission::MemoryPlan,
    sqlite::{Db, quote},
};
use crate::{
    count, digest, hex, id,
    local::{READ, directory, private_file},
    now,
};

const REVISION: &str = "1";
const BUDGET: u64 = 10 * (1 << 30);
const RETENTION_MS: u64 = 30 * 24 * 60 * 60 * 1000;

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Record {
    pub snapshot: JobSnapshot,
    pub sequence: u64,
    pub accepted_at: Count,
    pub completed_at: Option<Count>,
    pub plan: MemoryPlan,
}

impl Record {
    pub fn result(&self) -> Option<GenerationResult> {
        Some(GenerationResult {
            result_revision: Revision1::V1,
            engine: self.snapshot.engine.clone(),
            job_id: self.snapshot.job_id.clone(),
            outcome: self.snapshot.outcome.as_deref()?.clone(),
        })
    }

    pub fn artifact(&self) -> Option<&Artifact> {
        match self.snapshot.outcome.as_deref()? {
            JobOutcome::Succeeded { outputs, .. } => outputs.first(),
            _ => None,
        }
    }

    pub fn summary(&self) -> JobSummary {
        JobSummary {
            job_id: self.snapshot.job_id.clone(),
            state: self.snapshot.state,
            model: self.snapshot.request.model.clone(),
            model_revision: self.snapshot.request.revision.clone(),
        }
    }
}

pub(super) struct Store {
    db: Db,
    objects: File,
    _lock: File,
}

impl Store {
    pub fn open(root: &Path) -> io::Result<Self> {
        let dir = directory(root, true)?;
        let lock = File::from(at::openat(
            &dir,
            "jobs.lock",
            OFlags::CREATE | OFlags::RDWR | OFlags::NOFOLLOW | OFlags::CLOEXEC | OFlags::NONBLOCK,
            Mode::from_bits_truncate(0o600),
        )?);
        private_file(&lock)?;
        lock.try_lock()
            .map_err(|error| io::Error::other(format!("job data root already in use: {error}")))?;
        let name = "jobs.sqlite3";
        let flags =
            OFlags::CREATE | OFlags::EXCL | OFlags::WRONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC;
        let file: File = match at::openat(&dir, name, flags, Mode::from_bits_truncate(0o600)) {
            Ok(file) => {
                dir.sync_all()?;
                file
            }
            Err(rustix::io::Errno::EXIST) => at::openat(&dir, name, READ, Mode::empty())?,
            Err(error) => return Err(error.into()),
        }
        .into();
        private_file(&file)?;
        let db = Db::open(&root.join(name))?;
        let revision = db.query("PRAGMA user_version")?;
        match revision.first().map(String::as_str) {
            Some(REVISION) => {}
            Some("0")
                if db
                    .query("SELECT name FROM sqlite_schema LIMIT 1")?
                    .is_empty() =>
            {
                db.exec(
                    "BEGIN IMMEDIATE;
                    CREATE TABLE jobs (
                        admission INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT UNIQUE NOT NULL,
                        record TEXT NOT NULL, completed INTEGER, artifact TEXT, bytes INTEGER
                    );
                    CREATE INDEX job_artifact ON jobs(artifact);
                    CREATE INDEX job_completed ON jobs(completed);
                    PRAGMA user_version = 1;
                    COMMIT;",
                )?;
            }
            _ => return Err(io::Error::other("unsupported job index revision")),
        }
        // Revision 1 readers use named columns. A nullable extension preserves
        // their job records and leaves existing rows readable in both builds.
        if db
            .query("SELECT name FROM pragma_table_info('jobs') WHERE name='residency_plan'")?
            .is_empty()
        {
            db.exec("ALTER TABLE jobs ADD COLUMN residency_plan TEXT")?;
        }
        let objects = directory(&root.join("objects"), true)?;
        let store = Self {
            db,
            objects,
            _lock: lock,
        };
        store.recover()?;
        store.prune(0)?;
        Ok(store)
    }

    pub fn insert(&self, record: &Record) -> io::Result<()> {
        self.db.exec(&format!(
            "INSERT INTO jobs(id,record) VALUES ({},{})",
            quote(record.snapshot.job_id.as_str()),
            quote(&serde_json::to_string(record)?)
        ))
    }

    pub fn update(&self, record: &Record) -> io::Result<()> {
        let mut fields = format!("record={}", quote(&serde_json::to_string(record)?));
        if let Some(time) = record.completed_at {
            fields.push_str(&format!(", completed={}", time.get()));
        }
        if let Some(artifact) = record.artifact() {
            fields.push_str(&format!(
                ", artifact={}, bytes={}",
                quote(artifact.id.as_str()),
                artifact.size_bytes.get()
            ));
        }
        self.db.exec(&format!(
            "UPDATE jobs SET {fields} WHERE id={}",
            quote(record.snapshot.job_id.as_str())
        ))
    }

    pub fn record_plan(&self, record: &Record) -> io::Result<()> {
        let decision = serde_json::json!({
            "decision": record.plan.residency,
            "other_weights_bytes": record.plan.other_bytes,
        });
        self.db.exec(&format!(
            "UPDATE jobs SET record={}, residency_plan={} WHERE id={}",
            quote(&serde_json::to_string(record)?),
            quote(&decision.to_string()),
            quote(record.snapshot.job_id.as_str()),
        ))
    }

    fn records(&self, query: &str) -> io::Result<Vec<Record>> {
        self.db
            .query(query)?
            .iter()
            .map(|text| {
                resut_contracts::json::decode_object(text.as_bytes()).map_err(io::Error::other)
            })
            .collect()
    }

    pub fn get(&self, job_id: &Identifier) -> io::Result<Option<Record>> {
        Ok(self
            .records(&format!(
                "SELECT record FROM jobs WHERE id={}",
                quote(job_id.as_str())
            ))?
            .pop())
    }

    pub fn page(&self, page: Page) -> io::Result<(Vec<JobSummary>, Option<Identifier>)> {
        let after = match page.cursor {
            None => "0".into(),
            Some(cursor) => {
                let key = self.db.query(&format!(
                    "SELECT admission FROM jobs WHERE id={}",
                    quote(cursor.as_str())
                ))?;
                key.into_iter().next().ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "unknown or expired cursor")
                })?
            }
        };
        let mut rows = self.records(&format!(
            "SELECT record FROM jobs WHERE admission>{after} ORDER BY admission LIMIT {}",
            page.limit.get() + 1
        ))?;
        let next = if rows.len() > page.limit.get() as usize {
            rows.pop();
            rows.last().map(|record| record.snapshot.job_id.clone())
        } else {
            None
        };
        Ok((rows.iter().map(Record::summary).collect(), next))
    }

    pub fn publish(&self, bytes: &[u8], width: Positive, height: Positive) -> io::Result<Artifact> {
        let sha256 = digest(bytes);
        let id = id(sha256.as_str());
        let artifact = Artifact {
            id,
            media_type: MimeType::new("image/png".into()).unwrap(),
            size_bytes: count(bytes.len() as u64),
            sha256,
            image: Some(ImageSize { width, height }),
        };
        let final_name = filename(&artifact.id);
        let object = match self.open_object(&final_name) {
            Ok(mut file) => {
                verify(&mut file, &artifact)?;
                return Ok(artifact);
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => final_name,
            Err(error) => return Err(error),
        };
        const STAGING: &str = ".pending-png";
        let file = at::openat(
            &self.objects,
            STAGING,
            OFlags::CREATE | OFlags::EXCL | OFlags::WRONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::from_bits_truncate(0o600),
        )?;
        let mut file = File::from(file);
        let publish = (|| {
            file.write_all(bytes)?;
            file.sync_all()?;
            at::renameat(&self.objects, STAGING, &self.objects, &object)?;
            self.objects.sync_all()
        })();
        if publish.is_err() {
            let _ = at::unlinkat(&self.objects, STAGING, AtFlags::empty());
        }
        publish?;
        Ok(artifact)
    }

    fn open_object(&self, name: &str) -> io::Result<File> {
        let file = File::from(at::openat(&self.objects, name, READ, Mode::empty())?);
        private_file(&file)?;
        Ok(file)
    }

    pub fn artifact(&self, artifact_id: &Identifier) -> io::Result<Option<Artifact>> {
        let Some((artifact, mut file)) = self.open_artifact(artifact_id)? else {
            return Ok(None);
        };
        verify(&mut file, &artifact)?;
        Ok(Some(artifact))
    }

    pub fn open_artifact(&self, artifact_id: &Identifier) -> io::Result<Option<(Artifact, File)>> {
        let Some(record) = self
            .records(&format!(
                "SELECT record FROM jobs WHERE artifact={} LIMIT 1",
                quote(artifact_id.as_str())
            ))?
            .pop()
        else {
            return Ok(None);
        };
        let artifact = record
            .artifact()
            .ok_or_else(|| io::Error::other("invalid artifact index"))?;
        if &artifact.id != artifact_id {
            return Err(io::Error::other("invalid artifact index"));
        }
        let file = self.open_object(&filename(artifact_id))?;
        Ok(Some((artifact.clone(), file)))
    }

    fn recover(&self) -> io::Result<()> {
        self.db.exec("BEGIN IMMEDIATE")?;
        let result = (|| {
            for mut record in
                self.records("SELECT record FROM jobs WHERE completed IS NULL ORDER BY admission")?
            {
                if !record
                    .snapshot
                    .state
                    .can_transition_to(JobState::Interrupted)
                {
                    return Err(io::Error::other("invalid nonterminal record in job index"));
                }
                record.snapshot.state = JobState::Interrupted;
                record.snapshot.outcome = Some(Box::new(JobOutcome::Interrupted {
                    error: crate::failure(
                        InterruptedCode::Interrupted,
                        "daemon exited before the job reached a terminal state",
                    ),
                }));
                record.completed_at = Some(now());
                record.sequence += 2;
                self.update(&record)?;
            }
            self.db.exec("COMMIT")
        })();
        if result.is_err() {
            let _ = self.db.exec("ROLLBACK");
        }
        result?;
        for entry in at::Dir::read_from(&self.objects)? {
            let entry = entry?;
            let name = entry.file_name().to_str().map_err(io::Error::other)?;
            if name == ".pending-png" {
                at::unlinkat(&self.objects, name, AtFlags::empty())?;
            } else if let Some(hash) = name.strip_suffix(".png")
                && Sha256::new(hash.into()).is_ok()
            {
                self.remove_unreferenced(hash)?;
            }
        }
        self.objects.sync_all()
    }

    // Only terminal records are eligible. Count unique objects and refuse
    // before allocating output if the configured budget cannot be reserved.
    pub fn prune(&self, reserve: u64) -> io::Result<()> {
        if reserve > BUDGET {
            return Err(io::Error::other("output exceeds managed storage budget"));
        }
        let expired = now().get().saturating_sub(RETENTION_MS);
        let query = format!(
            "SELECT record FROM jobs WHERE completed<{expired} ORDER BY completed, admission LIMIT 100"
        );
        loop {
            let records = self.records(&query)?;
            if records.is_empty() {
                break;
            }
            for record in records {
                self.delete(&record)?;
            }
        }
        loop {
            let bytes: u64 = self.db.query("SELECT coalesce(sum(bytes),0) FROM (SELECT max(bytes) AS bytes FROM jobs WHERE artifact IS NOT NULL GROUP BY artifact)")?
                .pop().unwrap().parse().map_err(io::Error::other)?;
            if bytes <= BUDGET - reserve {
                return Ok(());
            }
            let record = self.records("SELECT record FROM jobs WHERE artifact IS NOT NULL ORDER BY completed, admission LIMIT 1")?
                .pop().ok_or_else(|| io::Error::other("managed storage budget is exhausted"))?;
            self.delete(&record)?;
        }
    }

    fn delete(&self, record: &Record) -> io::Result<()> {
        self.db.exec(&format!(
            "DELETE FROM jobs WHERE id={}",
            quote(record.snapshot.job_id.as_str())
        ))?;
        if let Some(artifact) = record.artifact() {
            self.remove_unreferenced(artifact.id.as_str())?;
        }
        Ok(())
    }

    fn remove_unreferenced(&self, hash: &str) -> io::Result<()> {
        if self
            .db
            .query(&format!(
                "SELECT 1 FROM jobs WHERE artifact={} LIMIT 1",
                quote(hash)
            ))?
            .is_empty()
        {
            match at::unlinkat(&self.objects, filename(&id(hash)), AtFlags::empty()) {
                Ok(()) => self.objects.sync_all()?,
                Err(rustix::io::Errno::NOENT) => {}
                Err(error) => return Err(error.into()),
            }
        }
        Ok(())
    }
}

pub(super) fn filename(id: &Identifier) -> String {
    format!("{}.png", id.as_str())
}

pub(super) fn verify(file: &mut File, artifact: &Artifact) -> io::Result<()> {
    let size = artifact.size_bytes.get();
    let metadata = file.metadata()?;
    if metadata.is_file() && metadata.len() == size {
        file.rewind()?;
        let mut hash = Hasher::new();
        let mut reader = file.take(size + 1);
        let mut buffer = [0; 16 * 1024];
        loop {
            let bytes = reader.read(&mut buffer)?;
            if bytes == 0 {
                break;
            }
            hash.update(&buffer[..bytes]);
        }
        if reader.limit() == 1 && hex(&hash.finalize()) == artifact.sha256.as_str() {
            return Ok(());
        }
    }
    Err(io::Error::other(
        "managed artifact length or SHA-256 mismatch",
    ))
}
