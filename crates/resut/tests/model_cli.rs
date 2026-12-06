use std::{
    fs,
    path::Path,
    process::{Command, Output},
};

use resut_contracts::{
    ErrorCode, IpcResponse, ModelManifest, StructuredError, json::decode_object,
};
use resut_model_store::{MODEL, REVISION};
use serde_json::Value;

fn cli() -> Command {
    Command::new(env!("CARGO_BIN_EXE_resut"))
}

fn validate(schema: &str, bytes: &[u8]) -> Value {
    assert_eq!(bytes.last(), Some(&b'\n'));
    assert_eq!(bytes.iter().filter(|&&byte| byte == b'\n').count(), 1);
    let value = decode_object(bytes).unwrap();
    validate_value(schema, &value);
    value
}

fn validate_value(schema: &str, value: &Value) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../schemas/v1")
        .join(format!("{schema}.schema.json"));
    let schema = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    jsonschema::draft202012::new(&schema)
        .unwrap()
        .validate(value)
        .unwrap();
}

fn reply(output: Output) -> Value {
    assert!(output.status.success(), "{:?}", output);
    assert!(output.stderr.is_empty());
    let document = validate("ipc-response", &output.stdout);
    let _: IpcResponse = decode_object(&output.stdout).unwrap();
    document["reply"].clone()
}

fn error(output: Output, code: ErrorCode) -> Value {
    assert_eq!(
        output.status.code(),
        Some(i32::from(code.exit_code())),
        "{:?}",
        output
    );
    assert!(output.stderr.is_empty());
    let document = validate("structured-error", &output.stdout);
    let typed: StructuredError = decode_object(&output.stdout).unwrap();
    assert_eq!(typed.code, code);
    document
}

#[test]
fn default_root_discovery_and_explicit_root_override() {
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path().canonicalize().unwrap();
    let expected = home.join("Library/Application Support/de.brampf.resut.engine");
    let list = reply(
        cli()
            .env("HOME", &home)
            .args(["model", "list", "--json"])
            .output()
            .unwrap(),
    );
    assert_eq!(list["models"][0]["state"], "absent");
    assert_eq!(list["models"][0]["store_bytes"], 0);
    assert!(!expected.exists());

    // A real command runs store initialization under the default home path.
    let source = home.join("missing source");
    error(
        cli()
            .env("HOME", &home)
            .args([
                "model",
                "import",
                MODEL,
                "--revision",
                REVISION,
                "--json",
                "--directory",
            ])
            .arg(&source)
            .output()
            .unwrap(),
        ErrorCode::NotFound,
    );
    assert!(expected.join("store.lock").is_file());
    assert!(expected.join("models/flux2-klein-4b").is_dir());

    let override_root = home.join("injected ; literal root");
    let result = reply(
        cli()
            .env_remove("HOME")
            .args([
                "model",
                "inspect",
                MODEL,
                "--revision",
                REVISION,
                "--json",
                "--store-root",
            ])
            .arg(override_root)
            .output()
            .unwrap(),
    );
    let manifest = &result["manifest"];
    validate_value("model-manifest", manifest);
    let typed: ModelManifest = serde_json::from_value(manifest.clone()).unwrap();
    assert_eq!(typed.files.len(), 18);
    assert_eq!(
        typed
            .files
            .iter()
            .map(|file| file.size_bytes.get())
            .sum::<u64>(),
        15_980_131_745
    );
    assert_eq!(typed.license.as_str(), "Apache-2.0");
    assert_eq!(typed.revision.as_str(), REVISION);
}

#[test]
fn absent_operations_and_cli_errors_use_public_contracts() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap().join("store");
    let run = |args: &[&str]| {
        cli()
            .args(args)
            .args(["--store-root", root.to_str().unwrap(), "--json"])
            .output()
            .unwrap()
    };
    let removed = reply(run(&["model", "remove", MODEL, "--revision", REVISION]));
    assert!(removed["manifest"].is_null());
    assert_eq!(removed["model"]["state"], "absent");
    assert_eq!(removed["model"]["referenced"], false);
    error(
        run(&["model", "convert", MODEL, "--revision", REVISION]),
        ErrorCode::NotFound,
    );
    error(
        run(&[
            "model",
            "inspect",
            MODEL,
            "--revision",
            "0000000000000000000000000000000000000000",
        ]),
        ErrorCode::UnsupportedCapability,
    );
    error(
        run(&["model", "list", "--limit", "101"]),
        ErrorCode::InvalidInput,
    );
    error(
        run(&["model", "list", "--cursor", "unknown"]),
        ErrorCode::InvalidInput,
    );
    error(run(&["model", "list", "--json"]), ErrorCode::InvalidInput);
    assert!(!root.exists());
}

#[test]
fn missing_shard_is_a_machine_integrity_error_with_logical_asset_path() {
    let temp = tempfile::tempdir().unwrap();
    let base = temp.path().canonicalize().unwrap();
    let source = base.join("snapshot");
    let root = base.join("store");
    fs::create_dir(&source).unwrap();
    fs::write(source.join("model_index.json"), vec![b' '; 446]).unwrap();
    fs::create_dir(source.join("scheduler")).unwrap();
    fs::write(
        source.join("scheduler/scheduler_config.json"),
        vec![b' '; 486],
    )
    .unwrap();
    fs::create_dir(source.join("text_encoder")).unwrap();
    fs::write(source.join("text_encoder/config.json"), vec![b' '; 1536]).unwrap();
    fs::write(
        source.join("text_encoder/generation_config.json"),
        vec![b' '; 214],
    )
    .unwrap();

    let result = error(
        cli()
            .args([
                "model",
                "import",
                MODEL,
                "--revision",
                REVISION,
                "--json",
                "--store-root",
            ])
            .arg(&root)
            .arg("--directory")
            .arg(&source)
            .output()
            .unwrap(),
        ErrorCode::IntegrityFailed,
    );
    assert_eq!(
        result["context"]["field"],
        "text_encoder/model-00001-of-00002.safetensors"
    );
    assert!(
        result["message"]
            .as_str()
            .unwrap()
            .contains("required file is missing")
    );
    assert!(
        !result["message"]
            .as_str()
            .unwrap()
            .contains(base.to_str().unwrap())
    );
    assert!(!root.join("models/flux2-klein-4b").join(REVISION).exists());
}

#[test]
#[ignore = "requires captured CLI JSON from the pinned cache acceptance run"]
fn real_bundle_outputs() {
    let evidence = std::env::var_os("RESUT_G5A_EVIDENCE").expect("path to the acceptance receipts");
    let read = |name| fs::read(Path::new(&evidence).join(format!("{name}.json"))).unwrap();
    let mut replies = std::collections::BTreeMap::new();
    for name in [
        "removed",
        "before-list",
        "expected",
        "imported",
        "interrupted-list",
        "converted",
        "concurrent-convert",
        "inspected",
        "final-list",
    ] {
        let bytes = read(name);
        let document = validate("ipc-response", &bytes);
        let _: IpcResponse = decode_object(&bytes).unwrap();
        let reply = document["reply"].clone();
        if let Some(manifest) = reply.get("manifest").filter(|manifest| !manifest.is_null()) {
            validate_value("model-manifest", manifest);
        }
        replies.insert(name, reply);
    }

    assert_eq!(replies["before-list"]["models"][0]["store_bytes"], 0);
    assert_eq!(
        replies["removed"]["model"],
        replies["before-list"]["models"][0]
    );
    let imported = &replies["imported"];
    assert_eq!(imported["model"]["state"], "absent");
    assert_eq!(imported["model"]["store_bytes"], 15_980_131_745_u64);
    assert_eq!(imported["manifest"], replies["expected"]["manifest"]);
    assert_eq!(imported["model"], replies["interrupted-list"]["models"][0]);

    let converted = &replies["converted"];
    assert_eq!(converted, &replies["concurrent-convert"]);
    assert_eq!(converted, &replies["inspected"]);
    assert_eq!(converted["model"], replies["final-list"]["models"][0]);
    assert_eq!(converted["model"]["state"], "available");
    assert_eq!(
        converted["manifest"]["files"],
        imported["manifest"]["files"]
    );
    let conversion = &converted["manifest"]["conversion"];
    assert_eq!(conversion["quantization"]["mode"], "none");
    assert_eq!(conversion["format"], "mlx-safetensors");
    let files = conversion["files"].as_array().unwrap();
    let mut total_tensors = 0;
    let mut total_bytes = 0;
    for file in files {
        let tensors = file["tensors"].as_array().unwrap();
        total_tensors += tensors.len();
        total_bytes += file["size_bytes"].as_u64().unwrap();
        assert!(tensors.iter().all(|tensor| tensor["dtype"] == "bf16"));
    }
    assert_eq!(files.len(), 4);
    assert_eq!(total_tensors, 609);
    assert_eq!(
        converted["model"]["store_bytes"],
        15_980_131_745_u64 + total_bytes
    );
}
