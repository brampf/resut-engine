use std::{collections::BTreeSet, fs, path::Path};

use resut_contracts::{json::decode_object, *};
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Fixture {
    label: String,
    valid: bool,
    instance: Value,
    #[serde(default)]
    exit_code: Option<u8>,
    #[serde(default)]
    selected_ipc: Option<Value>,
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> T {
    serde_json::from_slice(&fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display())))
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn validate_rust(name: &str, instance: &Value) -> Result<Value, serde_json::Error> {
    fn round_trip<T: serde::de::DeserializeOwned + serde::Serialize>(
        instance: &Value,
    ) -> Result<Value, serde_json::Error> {
        let wire = serde_json::to_vec(instance)?;
        serde_json::to_value(decode_object::<T>(&wire)?)
    }

    match name {
        "build-identity" => round_trip::<BuildIdentity>(instance),
        "capabilities" => round_trip::<Capabilities>(instance),
        "client-hello" => round_trip::<ClientHello>(instance),
        "daemon-status" => round_trip::<DaemonStatus>(instance),
        "daemon-transition" => round_trip::<DaemonTransition>(instance),
        "evidence-bundle" => round_trip::<EvidenceBundle>(instance),
        "generation-request" => round_trip::<GenerationRequest>(instance),
        "generation-result" => round_trip::<GenerationResult>(instance),
        "ipc-request" => round_trip::<IpcRequest>(instance),
        "ipc-response" => round_trip::<IpcResponse>(instance),
        "job-event" => round_trip::<JobEvent>(instance),
        "job-snapshot" => round_trip::<JobSnapshot>(instance),
        "job-submission" => round_trip::<JobSubmission>(instance),
        "job-transition" => round_trip::<JobTransition>(instance),
        "model-manifest" => round_trip::<ModelManifest>(instance),
        "model-transition" => round_trip::<ModelTransition>(instance),
        "release-key" => round_trip::<ReleaseKey>(instance),
        "release-manifest" => round_trip::<ReleaseManifest>(instance),
        "server-hello" => round_trip::<ServerHello>(instance),
        "structured-error" => round_trip::<StructuredError>(instance),
        _ => panic!("missing Rust type for {name}"),
    }
}

#[test]
fn every_fixture_agrees_with_its_schema_and_rust_type() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../schemas");
    let mut families = BTreeSet::new();
    let mut error_codes = BTreeSet::new();

    for entry in fs::read_dir(dir.join("fixtures")).unwrap() {
        let file = entry.unwrap().path();
        if file.is_dir() {
            assert_eq!(file.file_name().unwrap(), "release");
            continue;
        }
        assert_eq!(
            file.extension().unwrap(),
            "json",
            "unlabelled fixture: {file:?}"
        );
        let family = file.file_stem().unwrap().to_str().unwrap();
        families.insert(format!("{family}.schema.json"));
        let schema: Value = read_json(&dir.join("v1").join(format!("{family}.schema.json")));
        let validator = jsonschema::draft202012::new(&schema).unwrap();
        let fixtures: Vec<Fixture> = read_json(&file);
        assert!(!fixtures.is_empty(), "{family} has no fixtures");
        let mut labels = BTreeSet::new();
        for fixture in fixtures {
            let label = &fixture.label;
            assert!(
                labels.insert(label.clone()),
                "duplicate label {family}/{label}"
            );
            let schema_result = validator.validate(&fixture.instance);
            assert_eq!(
                schema_result.is_ok(),
                fixture.valid,
                "schema {family}/{label}: {schema_result:?}"
            );
            let rust_result = validate_rust(family, &fixture.instance);
            assert_eq!(
                rust_result.is_ok(),
                fixture.valid,
                "Rust {family}/{label}: {rust_result:?}"
            );
            if let Ok(serialized) = rust_result {
                validator
                    .validate(&serialized)
                    .unwrap_or_else(|e| panic!("Rust output {family}/{label}: {e}"));
            }
            if let Some(expected) = fixture.exit_code {
                let actual = match family {
                    "structured-error" => {
                        let error: StructuredError =
                            serde_json::from_value(fixture.instance).unwrap();
                        error_codes.insert(serde_json::to_string(&error.code).unwrap());
                        error.code.exit_code()
                    }
                    "generation-result" => {
                        let result: GenerationResult =
                            serde_json::from_value(fixture.instance).unwrap();
                        result.outcome.exit_code()
                    }
                    _ => panic!("unexpected exit-code label on {family}/{label}"),
                };
                assert_eq!(actual, expected, "{family}/{label}");
            }
        }
    }

    let schemas = fs::read_dir(dir.join("v1"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    assert_eq!(families, schemas, "every schema needs a fixture family");

    let schema: Value = read_json(&dir.join("v1/structured-error.schema.json"));
    let variants = schema["$defs"]["ErrorCode"]["enum"]
        .as_array()
        .unwrap()
        .iter()
        .map(Value::to_string)
        .collect();
    assert_eq!(
        error_codes, variants,
        "every error code needs an exit-code fixture"
    );
}

#[test]
fn discovery_negotiates_compatible_and_incompatible_clients() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../schemas/fixtures");
    let capabilities: Vec<Fixture> = read_json(&dir.join("capabilities.json"));
    let capabilities: Capabilities =
        serde_json::from_value(capabilities[0].instance.clone()).unwrap();
    assert_eq!(capabilities.limits, ProtocolLimits::default());
    let clients: Vec<Fixture> = read_json(&dir.join("client-hello.json"));
    for case in clients.into_iter().filter(|case| case.valid) {
        let hello: ClientHello = serde_json::from_value(case.instance).unwrap();
        let expected = case.selected_ipc.as_ref().and_then(Value::as_u64);
        assert_eq!(
            hello
                .ipc
                .select(&capabilities.interfaces.ipc)
                .map(InterfaceRevision::get),
            expected,
            "{}",
            case.label
        );
    }
    let one = InterfaceRevision::new(1).unwrap();
    let two = InterfaceRevision::new(2).unwrap();
    assert_eq!(
        RevisionRange { min: one, max: two }.select(&[two, one]),
        Some(two)
    );
    assert_eq!(
        RevisionRange { min: two, max: one }.select(&[one, two]),
        None
    );
}

#[test]
fn evidence_dispatch_recognizes_future_versions_before_decoding() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../schemas/fixtures");
    let fixtures: Vec<Fixture> = read_json(&dir.join("evidence-bundle.json"));

    for case in fixtures {
        let wire = serde_json::to_vec(&case.instance).unwrap();
        let result = EvidenceBundle::from_json(&wire);
        match case.label.as_str() {
            "future-revision" => assert!(matches!(
                result,
                Err(EvidenceDecodeError::UnsupportedRevision(2))
            )),
            _ if case.valid => assert!(result.is_ok()),
            _ => assert!(matches!(result, Err(EvidenceDecodeError::InvalidInput(_)))),
        }
    }
    let future = serde_json::to_vec(&json!({"bundle_revision": 5, "new_body": true})).unwrap();
    assert!(matches!(
        EvidenceBundle::from_json(&future),
        Err(EvidenceDecodeError::UnsupportedRevision(5))
    ));
    assert!(matches!(
        EvidenceBundle::from_json(&vec![0; EVIDENCE_MANIFEST_BYTES + 1]),
        Err(EvidenceDecodeError::SizeLimitExceeded)
    ));
}

#[test]
fn evidence_revision_2_conforms_and_dispatches() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let schema: Value = read_json(&repo.join("schemas/v2/evidence-bundle.schema.json"));
    let validator = jsonschema::draft202012::new(&schema).unwrap();
    let fixtures: Vec<Fixture> =
        read_json(&repo.join("tests/fixtures/contracts/evidence/revision-2.json"));
    for fixture in fixtures {
        let wire = serde_json::to_vec(&fixture.instance).unwrap();
        let validation = validator.validate(&fixture.instance);
        assert_eq!(
            validation.is_ok(),
            fixture.valid,
            "{}: {validation:?}",
            fixture.label
        );
        match EvidenceDocument::from_json(&wire) {
            Ok(EvidenceDocument::V2(parsed)) if fixture.valid => {
                let serialized = serde_json::to_value(&parsed).unwrap();
                validator.validate(&serialized).unwrap();
                let wire = serde_json::to_vec(&serialized).unwrap();
                assert_eq!(
                    EvidenceDocument::from_json(&wire).unwrap(),
                    EvidenceDocument::V2(parsed)
                );
            }
            Err(EvidenceDecodeError::InvalidInput(_)) if !fixture.valid => {}
            other => panic!("{}: {other:?}", fixture.label),
        }
    }

    let legacy: Vec<Fixture> = read_json(&repo.join("schemas/fixtures/evidence-bundle.json"));
    let legacy = serde_json::to_vec(&legacy[0].instance).unwrap();
    assert!(matches!(
        EvidenceDocument::from_json(&legacy),
        Ok(EvidenceDocument::V1(_))
    ));
    assert!(matches!(
        EvidenceDocument::from_json(br#"{"bundle_revision":3,"future":true}"#),
        Err(EvidenceDecodeError::UnsupportedRevision(3)),
    ));
}
