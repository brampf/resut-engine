use std::{
    fs,
    path::Path,
    process::{Command, Output},
};

use resut_contracts::{
    ErrorCode, IpcResponse, ModelManifest, StructuredError, json::decode_object,
};
use resut_model_store::BUNDLES;
use serde_json::Value;

const MODEL: &str = "black-forest-labs/FLUX.2-klein-4B";
const REVISION: &str = "e7b7dc27f91deacad38e78976d1f2b499d76a294";
const Z_MODEL: &str = "Tongyi-MAI/Z-Image-Turbo";
const Z_REVISION: &str = "f332072aa78be7aecdf3ee76d5c247082da564a6";

fn cli() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_resut"));
    command.env(
        "HF_HUB_CACHE",
        std::env::temp_dir().join(format!("resut-empty-{}", std::process::id())),
    );
    command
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
            .env("RESUT_RUNTIME_ROOT", home.join("r"))
            .env("RESUT_DATA_ROOT", &expected)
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
            .env("RESUT_RUNTIME_ROOT", home.join("r"))
            .env("RESUT_DATA_ROOT", &expected)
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
            .env("RESUT_RUNTIME_ROOT", root.with_file_name("r"))
            .env("RESUT_DATA_ROOT", root.with_file_name("data"))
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
            .env("RESUT_RUNTIME_ROOT", base.join("r"))
            .env("RESUT_DATA_ROOT", base.join("data"))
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
fn offline_catalog_pages_every_pinned_bundle() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap().join("store");
    let run = |args: &[&str]| {
        cli()
            .args(args)
            .arg("--store-root")
            .arg(&root)
            .arg("--json")
            .output()
            .unwrap()
    };
    let all = reply(run(&["model", "list"]));
    let models = all["models"].as_array().unwrap();
    assert_eq!(models.len(), BUNDLES.len());
    // Existing cursor order is part of the CLI contract.
    assert_eq!(models[0]["model"], MODEL);
    assert_eq!(models[0]["revision"], REVISION);
    assert_eq!(models[1]["model"], Z_MODEL);
    assert_eq!(models[1]["revision"], Z_REVISION);
    let mut cursor = None;
    for (index, (model, bundle)) in models.iter().zip(BUNDLES).enumerate() {
        assert_eq!(model["model"], bundle.model);
        assert_eq!(model["revision"], bundle.revision);
        assert_eq!(model["state"], "absent");
        assert_eq!(model["store_bytes"], 0);
        let mut args = vec!["model", "list", "--limit", "1"];
        if let Some(after) = cursor {
            args.extend(["--cursor", after]);
        }
        let page = reply(run(&args));
        assert_eq!(page["models"], serde_json::json!([model]));
        cursor = (index + 1 < models.len()).then_some(bundle.pipeline);
        assert_eq!(page["next_cursor"], serde_json::json!(cursor));
    }
    error(
        run(&[
            "model",
            "list",
            "--cursor",
            BUNDLES.last().unwrap().pipeline,
        ]),
        ErrorCode::InvalidInput,
    );

    let inspected = reply(run(&[
        "model",
        "inspect",
        Z_MODEL,
        "--revision",
        Z_REVISION,
    ]));
    validate_value("model-manifest", &inspected["manifest"]);
    assert_eq!(inspected["manifest"]["license"], "Apache-2.0");
    assert_eq!(inspected["manifest"]["files"].as_array().unwrap().len(), 19);
    assert_eq!(
        &inspected["model"],
        models.iter().find(|row| row["model"] == Z_MODEL).unwrap()
    );
    assert!(!root.exists());
}

#[test]
#[ignore = "requires captured G6a CLI JSON from the pinned cache acceptance run"]
fn z_image_bundle_outputs() {
    let evidence = std::env::var_os("RESUT_G6A_EVIDENCE").expect("path to the acceptance receipts");
    let read = |name| fs::read(Path::new(&evidence).join(format!("{name}.json"))).unwrap();
    let read_reply = |name| {
        let bytes = read(name);
        let value = validate("ipc-response", &bytes);
        let _: IpcResponse = decode_object(&bytes).unwrap();
        let reply = value["reply"].clone();
        if let Some(manifest) = reply.get("manifest").filter(|manifest| !manifest.is_null()) {
            validate_value("model-manifest", manifest);
        }
        reply
    };

    let empty = read_reply("before-list");
    assert_eq!(empty["models"][0]["model"], MODEL);
    assert_eq!(empty["models"][1]["model"], Z_MODEL);
    for model in empty["models"].as_array().unwrap() {
        assert_eq!(model["state"], "absent");
        assert_eq!(model["store_bytes"], 0);
    }
    let expected = read_reply("expected");
    let imported = read_reply("imported");
    assert_eq!(expected["manifest"], imported["manifest"]);
    assert_eq!(imported["model"]["state"], "absent");
    assert_eq!(imported["model"]["store_bytes"], 32_848_305_533u64);
    let interrupted = read_reply("interrupted-list");
    assert_eq!(interrupted["models"][0], empty["models"][0]);
    assert_eq!(interrupted["models"][1], imported["model"]);

    let converted = read_reply("converted");
    assert_eq!(converted, read_reply("inspected"));
    let manifest: ModelManifest = serde_json::from_value(converted["manifest"].clone()).unwrap();
    let conversion = manifest.conversion.unwrap();
    assert_eq!(conversion.format.as_str(), "mlx-safetensors");
    assert_eq!(conversion.revision.get(), 2);
    assert_eq!(conversion.files.len(), 6);
    assert_eq!(
        conversion
            .files
            .iter()
            .map(|file| file.tensors.len())
            .sum::<usize>(),
        1045
    );
    let converted_bytes: u64 = conversion
        .files
        .iter()
        .map(|file| file.size_bytes.get())
        .sum();
    assert_eq!(
        converted["model"]["store_bytes"],
        32_848_305_533 + converted_bytes
    );
    assert_eq!(converted["model"]["state"], "available");
    let z_only = read_reply("z-only-list");
    assert_eq!(z_only["models"][0], empty["models"][0]);
    assert_eq!(z_only["models"][1], converted["model"]);

    let both = read_reply("final-list");
    assert_eq!(both["models"][0]["state"], "available");
    assert_eq!(both["models"][0]["store_bytes"], 30_058_708_839u64);
    assert_eq!(both["models"][1], converted["model"]);
    let flux = read_reply("flux-compat");
    assert_eq!(flux["model"], both["models"][0]);
    assert_eq!(flux["manifest"]["conversion"]["revision"], 1);
    assert_eq!(
        read_reply("paged-flux")["models"],
        serde_json::json!([both["models"][0]])
    );
    assert_eq!(
        read_reply("paged-z")["models"],
        serde_json::json!([both["models"][1]])
    );

    for (name, reason) in [
        ("missing", "required file is missing"),
        ("mismatched", "shape does not match the pinned checkpoint"),
        ("corrupt", "SHA-256 mismatch"),
    ] {
        let bytes = read(name);
        let value = validate("structured-error", &bytes);
        let failure: StructuredError = decode_object(&bytes).unwrap();
        assert_eq!(failure.code, ErrorCode::IntegrityFailed);
        assert_eq!(
            value["context"]["field"],
            "text_encoder/model-00001-of-00003.safetensors"
        );
        assert!(failure.message.as_str().contains(reason));
    }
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

#[test]
fn download_plan_and_catalog_errors_are_machine_readable_offline() {
    let temp = tempfile::tempdir().unwrap();
    let base = temp.path().canonicalize().unwrap();
    let root = base.join("store");
    let run = |source: &str, format: &[&str]| {
        cli()
            .env("HF_HUB_CACHE", base.join("empty-cache"))
            .env("RESUT_RUNTIME_ROOT", base.join("r"))
            .env("RESUT_DATA_ROOT", base.join("data"))
            .args([
                "model",
                "download",
                source,
                "--plan",
                "--precision",
                "bf16",
                "--store-root",
            ])
            .arg(&root)
            .args(format)
            .output()
            .unwrap()
    };
    let plan = run(&format!("https://huggingface.co/{MODEL}/"), &["--json"]);
    assert!(plan.status.success(), "{plan:?}");
    let plan = validate("model-download-plan", &plan.stdout);
    assert_eq!(plan["revision"], REVISION);
    assert_eq!(plan["revision_defaulted"], true);
    assert_eq!(plan["license"], "Apache-2.0");
    assert_eq!(plan["precisions"], serde_json::json!(["bf16"]));
    assert_eq!(plan["transfer_bytes"], 15_980_131_745u64);
    assert_eq!(plan["cache_bytes"], 0);
    assert_eq!(plan["files"].as_array().unwrap().len(), 18);
    assert_eq!(plan["conversion_bytes_needed"], 0);

    for precision in ["u8", "u4"] {
        for operation in ["download", "convert"] {
            let mut command = cli();
            command.args([
                "model",
                operation,
                MODEL,
                "--precision",
                precision,
                "--json",
            ]);
            if operation == "convert" {
                command.args(["--revision", REVISION]);
            } else {
                command.arg("--plan");
            }
            let refused = error(
                command.arg("--store-root").arg(&root).output().unwrap(),
                ErrorCode::UnsupportedCapability,
            );
            assert_eq!(refused["context"]["field"], "/precision");
        }
    }
    for flag in ["--q8", "--q4"] {
        error(
            cli()
                .args([
                    "model",
                    "convert",
                    MODEL,
                    "--revision",
                    REVISION,
                    flag,
                    "--json",
                ])
                .output()
                .unwrap(),
            ErrorCode::InvalidInput,
        );
    }

    let conflicting = error(
        run(MODEL, &["--offline", "--json"]),
        ErrorCode::InvalidInput,
    );
    assert!(
        conflicting["message"]
            .as_str()
            .unwrap()
            .contains("--offline")
    );
    let offline = error(
        cli()
            .env("HF_HUB_CACHE", base.join("empty-cache"))
            .env("RESUT_RUNTIME_ROOT", base.join("r"))
            .env("RESUT_DATA_ROOT", base.join("data"))
            .args([
                "model",
                "download",
                MODEL,
                "--offline",
                "--json",
                "--store-root",
            ])
            .arg(&root)
            .output()
            .unwrap(),
        ErrorCode::Unavailable,
    );
    assert_eq!(offline["context"]["resource"], "download_required");
    assert_eq!(offline["context"]["field"], plan["files"][0]["file"]);

    for (suffix, defaulted) in [
        ("/tree/main?files=1#readme", true),
        ("/blob/main/README.md#overview", true),
        ("/resolve/main/README.md", true),
        ("/?download=true", true),
        (
            &format!("/resolve/{REVISION}/README.md?download=true"),
            false,
        ),
    ] {
        let output = run(
            &format!("https://huggingface.co/{MODEL}{suffix}"),
            &["--json"],
        );
        assert!(output.status.success(), "{output:?}");
        let plan = validate("model-download-plan", &output.stdout);
        assert_eq!(plan["revision"], REVISION);
        assert_eq!(plan["revision_defaulted"], defaulted);
    }

    let stream = run(
        &format!("https://huggingface.co/{MODEL}/blob/{REVISION}/README.md"),
        &["--events", "jsonl"],
    );
    assert!(stream.status.success(), "{stream:?}");
    let event = validate("model-operation-event", &stream.stdout);
    assert_eq!(
        event["event"]["result"]["output"]["revision_defaulted"],
        false
    );

    let unsupported = error(
        run(
            &format!("https://huggingface.co/{MODEL}/tree/other"),
            &["--json"],
        ),
        ErrorCode::UnsupportedCapability,
    );
    assert_eq!(
        unsupported["context"]["supported_models"][0]["revision"],
        REVISION
    );
    for source in [
        "http://huggingface.co/a/b",
        "https://huggingface.co.example/a/b",
        "https://huggingface.co/a/b/blob/main",
        "a/../b",
        "a/b?query",
    ] {
        error(run(source, &["--json"]), ErrorCode::InvalidInput);
    }
    assert!(!root.exists());
}
