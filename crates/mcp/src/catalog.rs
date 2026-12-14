use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io,
};

use resut_contracts::{
    BundleArtifact, EVIDENCE_MANIFEST_BYTES, EvidenceDecodeError, EvidenceDocument, Identifier,
    IpcResponse, JobOutcome, Measurement, ProducerIdentity, Reply,
};
use rustix::fs::Dir;
use serde_json::{Value, json};

use crate::files;

pub const MAX_PAGE: usize = 50;
pub const MAX_DATA_BYTES: usize = 24 * 1024;

#[derive(Clone, Copy)]
pub enum Kind {
    Bundle,
    BundleRoot,
    Engine,
}

pub struct Root {
    pub kind: Kind,
    pub directory: File,
}

pub type Roots = BTreeMap<String, Root>;

#[derive(Debug)]
pub struct Fault {
    code: &'static str,
    revision: Option<u64>,
}

impl Fault {
    pub fn new(code: &'static str) -> Self {
        Self {
            code,
            revision: None,
        }
    }

    pub fn value(&self) -> Value {
        let message = match self.code {
            "invalid_arguments" => "Tool arguments do not match the input schema.",
            "not_found" => "The requested evidence is unavailable in the configured roots.",
            "access_denied" => "The entry is not an authorized regular evidence file or directory.",
            "invalid_evidence" => "The document fails evidence contract validation.",
            "not_committed" => "The Engine job has no terminal outcome.",
            "unsupported_revision" => "The evidence bundle revision is unsupported.",
            "limit_exceeded" => "The evidence or response exceeds the reader's size limit.",
            "integrity_failed" => "The declared artifact could not be verified.",
            _ => "The evidence could not be read.",
        };
        let mut value = json!({"code": self.code, "message": message});
        if let Some(revision) = self.revision {
            value["bundle_revision"] = json!(revision);
        }
        value
    }
}

impl From<io::Error> for Fault {
    fn from(error: io::Error) -> Self {
        Self::new(match error.kind() {
            io::ErrorKind::NotFound => "not_found",
            io::ErrorKind::FileTooLarge => "limit_exceeded",
            io::ErrorKind::PermissionDenied | io::ErrorKind::NotADirectory => "access_denied",
            _ if error.raw_os_error() == Some(rustix::io::Errno::LOOP.raw_os_error()) => {
                "access_denied"
            }
            _ => "read_failed",
        })
    }
}

impl From<EvidenceDecodeError> for Fault {
    fn from(error: EvidenceDecodeError) -> Self {
        match error {
            EvidenceDecodeError::UnsupportedRevision(revision) => Self {
                code: "unsupported_revision",
                revision: Some(revision),
            },
            EvidenceDecodeError::SizeLimitExceeded => Self::new("limit_exceeded"),
            EvidenceDecodeError::InvalidInput(_) => Self::new("invalid_evidence"),
        }
    }
}

pub struct Run {
    pub context: Value,
    pub measurements: Vec<Measurement>,
    pub outputs: Outputs,
}

pub enum Outputs {
    Bundle(Vec<BundleArtifact>),
    Engine(Vec<resut_contracts::Artifact>),
}

fn outcome_state(outcome: &JobOutcome) -> resut_contracts::JobState {
    use resut_contracts::JobState;
    match outcome {
        JobOutcome::Succeeded { .. } => JobState::Succeeded,
        JobOutcome::Failed { .. } => JobState::Failed,
        JobOutcome::Cancelled { .. } => JobState::Cancelled,
        JobOutcome::Interrupted { .. } => JobState::Interrupted,
    }
}

fn engine(bytes: &[u8], entry: &str) -> Result<Run, Fault> {
    let response: IpcResponse =
        resut_contracts::json::decode_object(bytes).map_err(|_| Fault::new("invalid_evidence"))?;
    let Reply::Job { job } = response.reply else {
        return Err(Fault::new("invalid_evidence"));
    };
    if job.job_id.as_str() != entry {
        return Err(Fault::new("invalid_evidence"));
    }
    let Some(outcome) = job.outcome.filter(|_| job.state.is_terminal()) else {
        return Err(Fault::new("not_committed"));
    };
    if outcome_state(&outcome) != job.state {
        return Err(Fault::new("invalid_evidence"));
    }
    let request = job.request;
    let (outputs, settings, measurements) = match *outcome {
        JobOutcome::Succeeded {
            outputs,
            effective_settings,
            measurements,
            ..
        } => (outputs, Some(effective_settings), measurements),
        _ => (vec![], job.effective_settings, vec![]),
    };
    let mut build = serde_json::to_value(job.engine).expect("serializable build identity");
    build.as_object_mut().unwrap().remove("compiler_flags");
    Ok(Run {
        context: json!({
            "source": "engine_snapshot",
            "run_id": job.job_id,
            "job_id": job.job_id,
            "state": job.state,
            "model": request.model,
            "model_revision": request.revision,
            "build": build,
            "inputs": {
                "availability": "partial",
                "task": request.task,
                "width": request.width,
                "height": request.height,
                "profile": request.profile,
                "seed": request.seed,
                "parameters": request.parameters,
                "reason": "Prompt and private paths are withheld."
            },
            "effective_settings": settings,
        }),
        measurements,
        outputs: Outputs::Engine(outputs),
    })
}

fn bundle(bytes: &[u8]) -> Result<Run, Fault> {
    let (mut context, measurements, outputs) = match EvidenceDocument::from_json(bytes)? {
        EvidenceDocument::V1(bundle) => (
            json!({
                "bundle_revision": bundle.bundle_revision,
                "run_id": bundle.run_id, "trial_id": bundle.trial_id, "job_id": bundle.job_id,
                "suite": bundle.suite, "suite_revision": bundle.suite_revision,
                "model": bundle.model, "model_revision": bundle.model_revision,
                "environment": bundle.environment, "build": bundle.engine,
            }),
            bundle.measurements,
            bundle.outputs,
        ),
        EvidenceDocument::V2(bundle) => {
            let job_id = match &bundle.producer {
                ProducerIdentity::Engine { job_id, .. } => Some(job_id),
                ProducerIdentity::External { .. } => None,
            };
            let mut context = json!({
                "bundle_revision": bundle.bundle_revision,
                "run_id": bundle.run_id, "trial_id": bundle.trial_id, "job_id": job_id,
                "suite": bundle.suite, "suite_revision": bundle.suite_revision,
                "model": bundle.model, "model_revision": bundle.model_revision,
                "environment": bundle.environment, "producer": bundle.producer,
            });
            if let Some(build) = context["producer"]
                .get_mut("build")
                .and_then(Value::as_object_mut)
            {
                build.remove("compiler_flags");
            }
            (context, bundle.measurements, bundle.outputs)
        }
    };
    if let Some(build) = context.get_mut("build").and_then(Value::as_object_mut) {
        build.remove("compiler_flags");
    }
    context["source"] = json!("external_bundle");
    context["inputs"] = json!({
        "availability": "partial",
        "reason": "Only recorded suite, model, environment and output metadata are available in this bundle revision. Request, cohort labels and trial order are not defined by the bundle schema."
    });
    validate_paths(&outputs)?;
    Ok(Run {
        context,
        measurements,
        outputs: Outputs::Bundle(outputs),
    })
}

fn validate_paths(outputs: &[BundleArtifact]) -> Result<(), Fault> {
    let mut ids = BTreeSet::new();
    let mut paths = BTreeSet::new();
    let mut directories = BTreeMap::new();
    for output in outputs {
        let original = output.path.as_str();
        let path = original.to_ascii_lowercase();
        for (index, _) in original.match_indices('/') {
            let prefix = &original[..index];
            if directories
                .insert(path[..index].to_owned(), prefix)
                .is_some_and(|prior| prior != prefix)
            {
                return Err(Fault::new("invalid_evidence"));
            }
        }
        let reserved = path.split('/').any(|part| {
            let base = part.split('.').next().unwrap();
            matches!(base, "con" | "prn" | "aux" | "nul")
                || (base.len() == 4
                    && (base.starts_with("com") || base.starts_with("lpt"))
                    && matches!(base.as_bytes()[3], b'1'..=b'9'))
        });
        if reserved
            || path.split('/').next() == Some("bundle.json")
            || !ids.insert(output.artifact.id.as_str())
            || !paths.insert(path)
        {
            return Err(Fault::new("invalid_evidence"));
        }
    }
    for path in &paths {
        if path
            .match_indices('/')
            .any(|(index, _)| paths.contains(&path[..index]))
        {
            return Err(Fault::new("invalid_evidence"));
        }
    }
    Ok(())
}

impl Root {
    pub fn open(&self, entry: &str) -> Result<File, Fault> {
        match self.kind {
            Kind::Bundle if entry == "bundle" => Ok(self.directory.try_clone()?),
            Kind::Bundle => Err(Fault::new("not_found")),
            _ => Ok(files::directory(&self.directory, entry)?),
        }
    }

    pub fn load(&self, entry: &str, directory: &File) -> Result<Run, Fault> {
        match self.kind {
            Kind::Engine => engine(
                &files::read(
                    directory,
                    "job.json",
                    resut_contracts::framing::RESPONSE_BYTES as usize,
                )?,
                entry,
            ),
            _ => bundle(&files::read(
                directory,
                "bundle.json",
                EVIDENCE_MANIFEST_BYTES,
            )?),
        }
    }

    pub fn entries(&self, after: &str, limit: usize) -> Result<BTreeSet<String>, Fault> {
        if matches!(self.kind, Kind::Bundle) {
            return Ok(if "bundle" > after {
                BTreeSet::from(["bundle".into()])
            } else {
                BTreeSet::new()
            });
        }
        let mut names = BTreeSet::new();
        for entry in Dir::read_from(&self.directory).map_err(io::Error::from)? {
            let entry = entry.map_err(io::Error::from)?;
            let Ok(name) = entry.file_name().to_str() else {
                continue;
            };
            if name <= after || entry.file_type().is_file() || Identifier::new(name.into()).is_err()
            {
                continue;
            }
            names.insert(name.to_owned());
            if names.len() > limit {
                names.pop_last();
            }
        }
        Ok(names)
    }
}
