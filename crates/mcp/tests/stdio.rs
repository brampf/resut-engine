use std::{
    fs,
    io::{BufRead, BufReader, Write},
    os::unix::fs::symlink,
    path::Path,
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
};

use serde_json::{Value, json};

const V1: &str = include_str!("../../../schemas/fixtures/evidence-bundle.json");
const V2: &str = include_str!("../../../tests/fixtures/contracts/evidence/revision-2.json");
const JOBS: &str = include_str!("../../../schemas/fixtures/job-snapshot.json");
const NOTES: &[u8] = include_bytes!("../../../tests/fixtures/contracts/evidence/outputs/notes.txt");

struct Client {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    id: u64,
}

impl Client {
    fn launch(roots: &[(&str, &str, &Path)]) -> Self {
        let mut command = Command::new(env!("CARGO_BIN_EXE_resut-mcp"));
        for (kind, alias, root) in roots {
            command.args([kind, alias]).arg(root);
        }
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        Self {
            input: child.stdin.take().unwrap(),
            output: BufReader::new(child.stdout.take().unwrap()),
            child,
            id: 0,
        }
    }

    fn send(&mut self, value: &Value) {
        writeln!(self.input, "{value}").unwrap();
    }

    fn receive(&mut self) -> Value {
        let mut line = String::new();
        assert_ne!(self.output.read_line(&mut line).unwrap(), 0);
        serde_json::from_str(&line).unwrap()
    }

    fn rpc(&mut self, method: &str, params: Value) -> Value {
        self.id += 1;
        self.send(&json!({"jsonrpc": "2.0", "id": self.id, "method": method, "params": params}));
        let response = self.receive();
        assert_eq!(response["jsonrpc"], "2.0");
        assert_eq!(response["id"], self.id);
        response
    }

    fn initialize(&mut self) {
        let response = self.rpc(
            "initialize",
            json!({
                "protocolVersion": "2025-11-25",
                "capabilities": {},
                "clientInfo": {"name": "conformance-test", "version": "1"}
            }),
        );
        assert_eq!(response["result"]["protocolVersion"], "2025-11-25");
        assert_eq!(
            response["result"]["capabilities"],
            json!({"tools": {"listChanged": false}})
        );
        self.send(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"}));
    }

    fn call(&mut self, name: &str, args: Value) -> Value {
        let response = self.rpc("tools/call", json!({"name": name, "arguments": args}));
        let result = &response["result"];
        let structured = result["structuredContent"].clone();
        assert_eq!(
            serde_json::from_str::<Value>(result["content"][0]["text"].as_str().unwrap()).unwrap(),
            structured,
        );
        assert_eq!(result["isError"], structured.get("code").is_some());
        structured
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn temp() -> tempfile::TempDir {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../build/tmp");
    fs::create_dir_all(&dir).unwrap();
    tempfile::tempdir_in(dir.canonicalize().unwrap()).unwrap()
}

fn fixtures(source: &str) -> Vec<Value> {
    serde_json::from_str(source).unwrap()
}

fn write_json(path: &Path, value: &Value) {
    fs::write(path, value.to_string()).unwrap();
}

fn write_bundle(parent: &Path, name: &str, value: &Value) {
    let path = parent.join(name);
    fs::create_dir_all(path.join("outputs")).unwrap();
    write_json(&path.join("bundle.json"), value);
    fs::write(path.join("outputs/notes.txt"), NOTES).unwrap();
}

#[test]
fn stdio_lifecycle_and_read_tools() {
    let tmp = temp();
    let mut client = Client::launch(&[("--bundle-root", "evidence", tmp.path())]);
    assert_eq!(client.rpc("tools/list", json!({}))["error"]["code"], -32002);
    client.initialize();
    client.send(&json!({"jsonrpc": "2.0", "method": "unknown-notification"}));
    assert_eq!(client.rpc("ping", json!({}))["result"], json!({}));
    let listed = client.rpc("tools/list", json!({}));
    let tools = listed["result"]["tools"].as_array().unwrap();
    assert_eq!(
        tools
            .iter()
            .map(|tool| tool["name"].as_str().unwrap())
            .collect::<Vec<_>>(),
        [
            "list_runs",
            "inspect_run",
            "list_stages",
            "list_metrics",
            "list_artifacts"
        ],
    );
    assert!(
        tools
            .iter()
            .all(|tool| tool["annotations"]["readOnlyHint"] == true)
    );
    assert_eq!(
        client.rpc("resources/read", json!({}))["error"]["code"],
        -32601
    );
    assert_eq!(
        client.rpc("tools/call", json!({"name": "start_job", "arguments": {}}))["error"]["code"],
        -32602,
    );
    writeln!(client.input, "{{\"jsonrpc\":\"2.0\",\"id\":1,\"id\":2}}").unwrap();
    assert_eq!(client.receive()["error"]["code"], -32600);
    writeln!(client.input, "{}", " ".repeat(70 * 1024)).unwrap();
    assert_eq!(client.receive()["error"]["code"], -32600);
    assert_eq!(client.rpc("ping", json!({}))["result"], json!({}));
}

#[test]
fn bundle_revisions_and_conformance_over_stdio() {
    let tmp = temp();
    let mut client = Client::launch(&[("--bundle-root", "evidence", tmp.path())]);
    client.initialize();
    for fixture in fixtures(V1).into_iter().chain(fixtures(V2)) {
        let label = fixture["label"].as_str().unwrap();
        write_bundle(tmp.path(), label, &fixture["instance"]);
        let args = json!({"root": "evidence", "entry": label});
        let run = client.call("inspect_run", args.clone());
        if fixture["valid"] == true {
            assert_eq!(
                run["bundle_revision"], fixture["instance"]["bundle_revision"],
                "{label}"
            );
            let outputs = client.call("list_artifacts", args);
            assert_eq!(
                outputs["artifacts"][0]["integrity"], "verified",
                "{outputs}"
            );
        } else {
            assert_eq!(run["code"], "invalid_evidence", "{label}: {run}");
        }
    }
    let mut future = fixtures(V1)[0]["instance"].clone();
    future["bundle_revision"] = json!(99);
    write_bundle(tmp.path(), "unknown-revision", &future);
    let unknown = client.call(
        "inspect_run",
        json!({"root": "evidence", "entry": "unknown-revision"}),
    );
    assert_eq!(unknown["code"], "unsupported_revision");
    assert_eq!(unknown["bundle_revision"], 99);
    let mut args = json!({"root": "evidence", "entry": "external-measurements", "limit": 1});
    let first = client.call("list_metrics", args.clone());
    assert_eq!(
        first["measurements"][0]["observation"]["value"].as_f64(),
        Some(0.0)
    );
    assert_eq!(first["measurements"][0]["source"], "external_fixture");
    assert_eq!(first["measurements"][0]["unit"], "nanoseconds");
    args["cursor"] = first["next_cursor"].clone();
    assert_eq!(
        client.call("list_metrics", args)["measurements"][0]["metric"],
        "peak_memory"
    );
    let filter = json!({"root": "evidence", "entry": "external-measurements", "metric": "absent"});
    let missing = client.call("list_metrics", filter);
    assert_eq!(missing["measurements"], json!([]));
    assert_eq!(missing["observation"]["availability"], "unavailable");
    assert_eq!(missing["observation"]["value"], Value::Null);

    let page = client.call("list_runs", json!({"limit": 2}));
    let next = client.call(
        "list_runs",
        json!({"limit": 2, "cursor": page["next_cursor"]}),
    );
    assert_ne!(page["runs"][1]["entry"], next["runs"][0]["entry"]);
    let run = client.call(
        "list_runs",
        json!({"run_id": "missing", "root": "evidence"}),
    );
    assert_eq!(run["runs"], json!([]));
}

#[test]
fn unauthorized_paths_and_untrusted_output_references() {
    let temp = temp();
    let evidence = temp.path().join("evidence");
    fs::create_dir(&evidence).unwrap();
    let manifest = &fixtures(V1)[0]["instance"];
    write_bundle(&evidence, "allowed", manifest);
    write_bundle(temp.path(), "outside", manifest);
    symlink(temp.path().join("outside"), evidence.join("escape")).unwrap();
    let mut client = Client::launch(&[("--bundle-root", "approved", &evidence)]);
    client.initialize();
    for entry in [
        "../outside",
        "/outside",
        "allowed/bundle.json",
        "outside",
        "escape",
    ] {
        let reply = client.call("inspect_run", json!({"root": "approved", "entry": entry}));
        assert!(reply.get("code").is_some(), "{reply}");
    }
    for key in ["path", "token", "command", "sample"] {
        let mut args = json!({"root": "approved", "entry": "allowed"});
        args[key] = json!("synthetic-secret");
        let reply = client.call("inspect_run", args);
        assert_eq!(reply["code"], "invalid_arguments");
        assert!(!reply.to_string().contains("synthetic-secret"));
    }
    assert_eq!(
        client.call("list_runs", json!({"root": "outside"}))["code"],
        "not_found",
    );

    let path = evidence.join("allowed");
    let artifact_file = path.join("outputs/notes.txt");
    let args = json!({"root": "approved", "entry": "allowed"});
    for replacement in ["symlink", "hardlink", "wrong-bytes"] {
        fs::remove_file(&artifact_file).unwrap();
        let outside = temp.path().join("outside/outputs/notes.txt");
        match replacement {
            "symlink" => symlink(outside, &artifact_file).unwrap(),
            "hardlink" => fs::hard_link(outside, &artifact_file).unwrap(),
            _ => fs::write(&artifact_file, vec![b'X'; NOTES.len()]).unwrap(),
        }
        let result = client.call("list_artifacts", args.clone());
        assert_eq!(
            result["code"], "integrity_failed",
            "{replacement}: {result}"
        );
    }
    fs::remove_dir_all(path.join("outputs")).unwrap();
    symlink(temp.path().join("outside/outputs"), path.join("outputs")).unwrap();
    assert_eq!(
        client.call("list_artifacts", args.clone())["code"],
        "integrity_failed"
    );
    let manifest_file = path.join("bundle.json");
    fs::remove_file(&manifest_file).unwrap();
    symlink(temp.path().join("outside/bundle.json"), &manifest_file).unwrap();
    assert_eq!(
        client.call("inspect_run", args.clone())["code"],
        "access_denied"
    );
    fs::remove_file(&manifest_file).unwrap();
    for path in ["bundle.json", "outputs/NUL.txt", "BUNDLE.JSON/notes.txt"] {
        let mut malformed = manifest.clone();
        malformed["outputs"][0]["path"] = json!(path);
        write_json(&manifest_file, &malformed);
        assert_eq!(
            client.call("inspect_run", args.clone())["code"],
            "invalid_evidence",
            "{path}"
        );
    }
    for path in ["outputs/NOTES.txt", "Outputs/other.txt"] {
        let mut malformed = manifest.clone();
        let mut duplicate = malformed["outputs"][0].clone();
        duplicate["path"] = json!(path);
        duplicate["artifact"]["id"] = json!("other-file");
        malformed["outputs"].as_array_mut().unwrap().push(duplicate);
        write_json(&manifest_file, &malformed);
        assert_eq!(
            client.call("inspect_run", args.clone())["code"],
            "invalid_evidence",
            "{path}"
        );
    }
    let bad_root = Command::new(env!("CARGO_BIN_EXE_resut-mcp"))
        .args(["--bundle", "escape"])
        .arg(evidence.join("escape"))
        .output()
        .unwrap();
    assert!(!bad_root.status.success());
    assert!(bad_root.stdout.is_empty());
}

#[test]
fn concurrent_queries_observe_only_complete_terminal_snapshots() {
    let temp = temp();
    let path = temp.path().join("job-fixture");
    fs::create_dir(&path).unwrap();
    let mut client = Client::launch(&[("--engine-root", "engine", temp.path())]);
    client.initialize();
    let jobs = fixtures(JOBS);
    let response = |job: &Value| json!({"ipc_revision": 1, "reply": {"kind": "job", "job": job}});
    let args = json!({"root": "engine", "entry": "job-fixture"});
    let live_path = path.join("job.json");
    write_json(&live_path, &response(&jobs[0]["instance"]));
    assert_eq!(
        client.call("inspect_run", args.clone())["code"],
        "not_committed"
    );
    let mut job = jobs[1]["instance"].clone();
    job["request"]["prompt"] = json!("synthetic-secret-prompt");
    job["request"]["output_directory"] = json!("/private/synthetic-output");
    job["engine"]["compiler_flags"] = json!(["synthetic-secret-flag"]);
    job["outcome"]["warnings"] = json!(["synthetic-secret-warning"]);
    let mut measurements = fixtures(V1)[0]["instance"]["measurements"].clone();
    measurements[0]["stage"] = json!("denoiser");
    job["outcome"]["measurements"] = measurements;
    write_json(&live_path, &response(&job));

    let writer = std::thread::spawn(move || {
        for sequence in 1..=200 {
            job["outcome"]["measurements"][0]["observation"]["value"] = json!(sequence);
            job["outcome"]["measurements"][1]["observation"]["value"] = json!(sequence);
            write_json(&path.join(".staging"), &response(&job));
            fs::rename(path.join(".staging"), &live_path).unwrap();
        }
    });
    let inspected = client.call("inspect_run", args.clone());
    assert_eq!(inspected["state"], "succeeded", "{inspected}");
    assert_eq!(inspected["effective_settings"]["steps"], 4);
    assert_eq!(inspected["inputs"]["seed"], "000000000000002a");
    assert!(!inspected.to_string().contains("synthetic-secret"));
    assert!(!inspected.to_string().contains("/private/"));
    let stages = client.call("list_stages", args.clone());
    assert_eq!(stages["stages"], json!(["denoiser"]));
    for _ in 0..100 {
        let metrics = client.call("list_metrics", args.clone());
        let rows = metrics["measurements"].as_array().unwrap();
        assert_eq!(rows.len(), 4);
        let first = rows[0]["observation"]["value"].as_f64().unwrap();
        let second = rows[1]["observation"]["value"].as_f64().unwrap();
        assert!(first == second || (first == 0.0 && second == 48000.0));
    }
    writer.join().unwrap();
    let mut args = args;
    args["stage"] = json!("denoiser");
    let filtered = client.call("list_metrics", args);
    assert_eq!(filtered["measurements"].as_array().unwrap().len(), 1);
    assert_eq!(
        filtered["measurements"][0]["observation"]["value"].as_f64(),
        Some(200.0)
    );
}

#[test]
fn metric_pages_obey_byte_limit_without_dropping_rows() {
    let tmp = temp();
    let mut bundle = fixtures(V1)[0]["instance"].clone();
    let observations: Vec<_> = (0..15).map(|index| json!({
        "metric": format!("missing_{index:02}"), "stage": "model_load", "unit": "bytes",
        "source": "fixture",
        "observation": {"availability": "unavailable", "value": null, "reason": "x".repeat(4096)},
    })).collect();
    bundle["measurements"] = json!(observations);
    write_bundle(tmp.path(), "large", &bundle);
    let mut client = Client::launch(&[("--bundle", "single", &tmp.path().join("large"))]);
    client.initialize();
    let mut args = json!({"root": "single", "entry": "bundle", "limit": 50});
    let mut observed = Vec::new();
    loop {
        let page = client.call("list_metrics", args.clone());
        assert!(page.to_string().len() <= 24 * 1024);
        observed.extend(page["measurements"].as_array().unwrap().iter().cloned());
        if page["next_cursor"].is_null() {
            break;
        }
        assert_ne!(args["cursor"], page["next_cursor"]);
        args["cursor"] = page["next_cursor"].clone();
    }
    assert_eq!(observed, observations);
}
