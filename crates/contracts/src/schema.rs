//! Schema publication tooling, compiled only for tests or with the `schema` feature.

use schemars::{JsonSchema, Schema, generate::SchemaSettings};

use crate::{
    BuildIdentity, Capabilities, ClientHello, DaemonStatus, DaemonTransition, DownloadPlan,
    DownloadResult, EvidenceBundle, EvidenceBundleV2, GenerationRequest, GenerationResult,
    IpcRequest, IpcResponse, JobEvent, JobSnapshot, JobSubmission, JobTransition, ModelManifest,
    ModelOperationEvent, ModelTransition, ServerHello, StructuredError,
};

fn root<T: JsonSchema>(name: &str) -> (&str, Schema) {
    revised_root::<T>(1, name)
}

fn revised_root<T: JsonSchema>(revision: u8, name: &str) -> (&str, Schema) {
    let mut schema = SchemaSettings::draft2020_12()
        .for_deserialize()
        .into_generator()
        .into_root_schema_for::<T>();
    schema.insert(
        "$id".into(),
        format!("urn:de.brampf.resut.engine:schema:v{revision}:{name}").into(),
    );
    (name, schema)
}

pub fn documents() -> Vec<(&'static str, Schema)> {
    vec![
        root::<BuildIdentity>("build-identity"),
        root::<Capabilities>("capabilities"),
        root::<ClientHello>("client-hello"),
        root::<DaemonStatus>("daemon-status"),
        root::<DaemonTransition>("daemon-transition"),
        root::<EvidenceBundle>("evidence-bundle"),
        root::<GenerationRequest>("generation-request"),
        root::<GenerationResult>("generation-result"),
        root::<IpcRequest>("ipc-request"),
        root::<IpcResponse>("ipc-response"),
        root::<JobEvent>("job-event"),
        root::<JobSnapshot>("job-snapshot"),
        root::<JobSubmission>("job-submission"),
        root::<JobTransition>("job-transition"),
        root::<DownloadPlan>("model-download-plan"),
        root::<DownloadResult>("model-download-result"),
        root::<ModelOperationEvent>("model-operation-event"),
        root::<ModelManifest>("model-manifest"),
        root::<ModelTransition>("model-transition"),
        root::<ServerHello>("server-hello"),
        root::<StructuredError>("structured-error"),
    ]
}

pub fn evidence_v2() -> (&'static str, Schema) {
    revised_root::<EvidenceBundleV2>(2, "evidence-bundle")
}

#[test]
fn published_evidence_v2_matches_type() {
    let (_, schema) = evidence_v2();
    assert_eq!(
        include_str!("../../../schemas/v2/evidence-bundle.schema.json"),
        format!("{}\n", serde_json::to_string_pretty(&schema).unwrap()),
    );
}

#[test]
fn published_schemas_match_types() {
    use std::{collections::BTreeSet, fs, path::Path};

    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../schemas/v1");
    let published: BTreeSet<_> = fs::read_dir(&dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    let mut generated = BTreeSet::new();
    for (name, schema) in documents() {
        let filename = format!("{name}.schema.json");
        let expected = format!("{}\n", serde_json::to_string_pretty(&schema).unwrap());
        assert_eq!(
            fs::read_to_string(dir.join(&filename)).unwrap(),
            expected,
            "{filename}"
        );
        generated.insert(filename);
    }
    assert_eq!(published, generated);
}
