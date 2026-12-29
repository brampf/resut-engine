#[path = "../../../tests/support/model_cache.rs"]
mod model_cache;

use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    mem,
    net::Shutdown,
    os::{
        fd::AsRawFd,
        unix::{
            fs::{MetadataExt, PermissionsExt},
            net::UnixStream,
        },
    },
    path::{Path, PathBuf},
    process::{Child, Command, Output, Stdio},
    thread,
    time::{Duration, Instant},
};

use resut_contracts::{
    ErrorCode,
    framing::{read_frame, write_frame},
};
use resut_model_store::{Bundle, FLUX, FLUX3, Z_IMAGE};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const MODEL: &str = resut_model_store::FLUX.model;
const REVISION: &str = resut_model_store::FLUX.revision;
const Z_MODEL: &str = "Tongyi-MAI/Z-Image-Turbo";
const Z_REVISION: &str = "f332072aa78be7aecdf3ee76d5c247082da564a6";
// Active BF16 tensor payload charged by the shared cache path (E5).
const FLUX_BYTES: u64 = 14_078_506_566;
const Z_BYTES: u64 = 20_251_977_862;

fn pinned<'a>(document: &'a Value, model: &str, revision: &str) -> &'a Value {
    document["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["model"] == model && row["revision"] == revision)
        .expect("pinned model and revision")
}

fn repo() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
}

struct Fixture {
    temp: tempfile::TempDir,
    model_store: Option<PathBuf>,
    use_hub_cache: bool,
    budget: Option<u64>,
    connections: u64,
}

impl Fixture {
    fn new() -> Self {
        let base = repo().join("build");
        fs::create_dir_all(&base).unwrap();
        let temp = tempfile::Builder::new()
            .prefix("rt")
            .tempdir_in(base)
            .unwrap();
        Self {
            temp,
            model_store: None,
            use_hub_cache: false,
            budget: None,
            connections: 8,
        }
    }

    fn with_cache(bundles: &[&Bundle]) -> Self {
        let mut fixture = Self::new();
        fixture.use_hub_cache = true;
        for bundle in bundles {
            model_cache::verify(&fixture.path("models"), &fixture.path("data"), bundle);
        }
        fixture
    }

    fn path(&self, name: &str) -> PathBuf {
        self.temp.path().join(name)
    }
    fn socket(&self) -> PathBuf {
        self.path("r/s")
    }

    fn cli(&self, args: &[&str]) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_resut"));
        command
            .args(args)
            .env("RESUT_RUNTIME_ROOT", self.path("r"))
            .env("RESUT_DATA_ROOT", self.path("data"))
            .env("RESUT_WAITING_JOBS", "2")
            .env("RESUT_CONNECTIONS", self.connections.to_string())
            .env_remove("RESUT_MEMORY_BUDGET_BYTES")
            .env_remove("RESUT_TELEMETRY")
            .env_remove("RESUT_PROFILING")
            .env_remove("RESUT_DIAGNOSTICS")
            .env_remove("RESUT_TRACE_CAPACITY")
            .env_remove("RESUT_TRACE_EVERY")
            .env(
                "RESUT_MODEL_STORE_ROOT",
                self.model_store
                    .clone()
                    .unwrap_or_else(|| self.path("models")),
            );
        if !self.use_hub_cache {
            command.env("HF_HUB_CACHE", self.path("hub"));
        }
        if let Some(budget) = self.budget {
            command.env("RESUT_MEMORY_BUDGET_BYTES", budget.to_string());
        }
        command
    }

    fn output(&self, args: &[&str], code: i32) -> Output {
        let output = self.cli(args).output().unwrap();
        expect_status(&output, code, args);
        output
    }

    fn json(&self, args: &[&str], code: i32, schema: &str) -> Value {
        let output = self.output(args, code);
        assert!(output.stdout.ends_with(b"\n"));
        assert_eq!(output.stdout.split(|b| *b == b'\n').count(), 2);
        let document = serde_json::from_slice(&output.stdout).unwrap();
        check(&document, schema);
        document
    }

    fn start(&self) -> Value {
        let status = self.json(&["start", "--json"], 0, "daemon-status");
        assert_eq!(status["state"], "ready");
        assert_eq!(
            fs::symlink_metadata(self.socket()).unwrap().mode() & 0o777,
            0o600
        );
        status
    }

    fn stop(&self) {
        let status = self.json(&["stop", "--json"], 0, "daemon-status");
        assert_eq!(status["state"], "stopped");
        assert!(!self.socket().exists());
    }

    fn request(&self, name: &str, parameters: Value, width: u32, height: u32) -> PathBuf {
        let path = self.path(name);
        fs::write(&path, serde_json::to_vec(&json!({
            "request_revision": 1, "task": "text_to_image", "model": MODEL, "revision": REVISION,
            "prompt": "A green pear on a white ceramic plate, side view, soft daylight.",
            "width": width, "height": height, "seed": "000000000000002a", "profile": "reference",
            "parameters": parameters
        })).unwrap()).unwrap();
        path
    }

    fn detach(&self, path: &Path) -> String {
        self.json(
            &[
                "generate",
                "--request",
                path.to_str().unwrap(),
                "--detach",
                "--json",
            ],
            0,
            "job-submission",
        )["job_id"]
            .as_str()
            .unwrap()
            .into()
    }

    fn wait(&self, job: &str, code: i32) -> Value {
        self.json(&["job", "wait", job, "--json"], code, "generation-result")
    }

    fn generate(&self, request: &Path) -> Value {
        self.json(
            &["generate", "--request", request.to_str().unwrap(), "--json"],
            0,
            "generation-result",
        )
    }

    fn stopped_after_crash(&self) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while !self
            .cli(&["status", "--json"])
            .output()
            .is_ok_and(|output| {
                serde_json::from_slice::<Value>(&output.stdout)
                    .is_ok_and(|status| status["state"] == "stopped")
            })
        {
            assert!(
                Instant::now() < deadline,
                "crashed daemon did not release its endpoint"
            );
            thread::sleep(Duration::from_millis(20));
        }
    }

    fn state(&self, job: &str) -> Value {
        self.json(&["job", "status", job, "--json"], 0, "ipc-response")["reply"]["job"]["state"]
            .clone()
    }

    fn active(&self, job: &str) {
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            let state = self.state(job);
            if state == "running" {
                return;
            }
            assert_eq!(state, "queued");
            assert!(Instant::now() < deadline, "job never started");
            thread::sleep(Duration::from_millis(20));
        }
    }

    fn hold_lease(&self, args: &[&str]) -> (Child, Value) {
        let mut holder = self.cli(args).stdout(Stdio::piped()).spawn().unwrap();
        let mut line = String::new();
        BufReader::new(holder.stdout.take().unwrap())
            .read_line(&mut line)
            .unwrap();
        let status: Value = serde_json::from_str(&line).unwrap();
        check(&status, "daemon-status");
        (holder, status)
    }

    fn lifecycle_deferred(&self, args: &[&str]) {
        let status = self.json(
            args,
            i32::from(ErrorCode::Unavailable.exit_code()),
            "structured-error",
        );
        assert_eq!(status["code"], "unavailable");
        assert_eq!(status["retryable"], true);
    }

    fn lease_released(&self) {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let status = self.json(&["status", "--json"], 0, "daemon-status");
            if status["measurement_lease"].is_null() && status["maintenance_locked"] == false {
                return;
            }
            assert!(Instant::now() < deadline, "lease remained held: {status}");
            thread::sleep(Duration::from_millis(20));
        }
    }

    fn stream(&self) -> UnixStream {
        let stream = UnixStream::connect(self.socket()).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(6)))
            .unwrap();
        stream
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        if self.socket().exists() {
            if self
                .cli(&["stop", "--json"])
                .output()
                .is_ok_and(|output| output.status.success())
            {
                return;
            }
            if let Ok(stream) = UnixStream::connect(self.socket()) {
                kill_peer(&stream);
            }
        }
    }
}

fn expect_status(output: &Output, code: i32, args: &[&str]) {
    assert_eq!(
        output.status.code(),
        Some(code),
        "{args:?}\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

fn check(document: &Value, schema: &str) {
    let path = repo().join(format!("schemas/v1/{schema}.schema.json"));
    let schema = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    let validator = jsonschema::validator_for(&schema).unwrap();
    assert!(
        validator.is_valid(document),
        "{document}\n{}",
        validator.validate(document).unwrap_err()
    );
}

fn wire_read(stream: &mut UnixStream) -> Value {
    serde_json::from_slice(&read_frame(stream, 1 << 20).unwrap().unwrap()).unwrap()
}

fn negotiate(stream: &mut UnixStream) -> Value {
    let hello = br#"{"discovery_revision":1,"ipc":{"min":1,"max":1}}"#;
    write_frame(stream, hello, 65536).unwrap();
    let response = wire_read(stream);
    check(&response, "server-hello");
    assert_eq!(response["selected_ipc"], 1);
    response
}

fn kill_peer(stream: &UnixStream) {
    let mut pid: libc::pid_t = 0;
    let mut len = mem::size_of_val(&pid) as libc::socklen_t;
    // The test uses only the PID of the connected peer on its own temporary socket.
    assert_eq!(
        unsafe {
            libc::getsockopt(
                stream.as_raw_fd(),
                libc::SOL_LOCAL,
                libc::LOCAL_PEERPID,
                (&mut pid as *mut libc::pid_t).cast(),
                &mut len,
            )
        },
        0
    );
    assert!(pid > 1);
    assert_eq!(unsafe { libc::kill(pid, libc::SIGKILL) }, 0);
}

#[test]
fn live_transport_and_endpoint_lifecycle() {
    let fixture = Fixture::new();
    assert_eq!(
        fixture.json(&["status", "--json"], 0, "daemon-status")["state"],
        "stopped"
    );
    let mut starts: Vec<Child> = (0..2)
        .map(|_| {
            fixture
                .cli(&["start", "--json"])
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap()
        })
        .collect();
    let one = starts.remove(0).wait_with_output().unwrap();
    let two = starts.remove(0).wait_with_output().unwrap();
    expect_status(&one, 0, &["start"]);
    expect_status(&two, 0, &["start"]);
    assert_eq!(one.stdout, two.stdout);
    let lock = fixture.path("r/daemon.lock");
    let inode = fs::metadata(&lock).unwrap().ino();
    assert_eq!(
        fixture.json(&["capabilities", "--json"], 0, "capabilities")["limits"]["waiting_jobs"],
        2
    );
    let hello = negotiate(&mut fixture.stream());
    let identity = fixture.json(&["--version", "--json"], 0, "build-identity");
    let binary = fs::read(env!("CARGO_BIN_EXE_resut")).unwrap();
    use sha2::{Digest, Sha256};
    let sha = Sha256::digest(binary)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    assert_eq!(identity["binary_sha256"], sha);
    let (variant, features): (&str, &[&str]) = if cfg!(feature = "diagnostics") {
        ("research", &["telemetry", "profiling", "diagnostics"])
    } else if cfg!(feature = "profiling") {
        ("observable", &["telemetry", "profiling"])
    } else if cfg!(feature = "telemetry") {
        ("standard", &["telemetry"])
    } else {
        ("minimal", &[])
    };
    assert_eq!(identity["variant"], variant);
    assert_eq!(identity["features"], json!(features));
    for key in ["variant", "features"] {
        assert_eq!(identity[key], hello["capabilities"]["engine"][key]);
    }
    assert_eq!(
        identity["git_commit"],
        hello["capabilities"]["engine"]["git_commit"]
    );

    for input in [
        "[]",
        r#"{"ipc_revision":1,"ipc_revision":1,"command":{"op":"status"}}"#,
        r#"{"ipc_revision":1,"command":{"op":"job_list","page":[25,null]}}"#,
        r#"{"ipc_revision":1,"command":{"op":"job_list","page":{"limit":25,"limit":8}}}"#,
    ] {
        let mut stream = fixture.stream();
        negotiate(&mut stream);
        write_frame(&mut stream, input.as_bytes(), 65536).unwrap();
        stream.shutdown(Shutdown::Write).unwrap();
        let response = wire_read(&mut stream);
        check(&response, "ipc-response");
        assert_eq!(
            response["reply"]["error"]["code"], "invalid_input",
            "{input}"
        );
    }
    let mut stream = fixture.stream();
    write_frame(
        &mut stream,
        br#"{"discovery_revision":1,"ipc":{"min":2,"max":2}}"#,
        65536,
    )
    .unwrap();
    let response = wire_read(&mut stream);
    check(&response, "server-hello");
    assert_eq!(response["error"]["code"], "incompatible_version");

    let mut stream = fixture.stream();
    negotiate(&mut stream);
    stream.write_all(&65537u32.to_be_bytes()).unwrap();
    assert_eq!(
        wire_read(&mut stream)["reply"]["error"]["code"],
        "size_limit_exceeded"
    );

    let mut peers = Vec::new();
    for _ in 0..8 {
        let mut peer = fixture.stream();
        negotiate(&mut peer);
        peers.push(peer);
    }
    let overloaded = fixture.json(&["status", "--json"], 7, "structured-error");
    assert_eq!(overloaded["code"], "resource_refused");
    drop(peers);

    for (width, height) in [(2576, 256), (256, 2576), (257, 256), (256, 255)] {
        let request = fixture.request("invalid.json", json!({}), width, height);
        let result = fixture.json(
            &[
                "generate",
                "--request",
                request.to_str().unwrap(),
                "--detach",
                "--json",
            ],
            2,
            "structured-error",
        );
        assert_eq!(result["code"], "invalid_input");
    }
    let invalid = fixture.path("invalid.json");
    for input in ["[]", r#"{"request_revision":1,"request_revision":1}"#] {
        fs::write(&invalid, input).unwrap();
        fixture.json(
            &[
                "generate",
                "--request",
                invalid.to_str().unwrap(),
                "--events",
                "jsonl",
            ],
            2,
            "structured-error",
        );
    }
    fixture.stop();
    let stale = std::os::unix::net::UnixListener::bind(fixture.socket()).unwrap();
    fs::set_permissions(fixture.socket(), fs::Permissions::from_mode(0o600)).unwrap();
    drop(stale);
    fixture.start();
    assert_eq!(fs::metadata(lock).unwrap().ino(), inode);
    fixture.stop();

    std::os::unix::fs::symlink(fixture.path("missing"), fixture.socket()).unwrap();
    fixture.json(&["status", "--json"], 4, "structured-error");
    assert!(
        fs::symlink_metadata(fixture.socket())
            .unwrap()
            .file_type()
            .is_symlink()
    );
    fs::remove_file(fixture.socket()).unwrap();
}

#[test]
fn artifact_export_cli_errors() {
    let fixture = Fixture::new();
    let directory = fixture.temp.path().to_str().unwrap();
    for args in [
        vec!["artifact", "export", "--json"],
        vec!["artifact", "export", "unknown", "--json"],
        vec!["artifact", "export", "unknown", "--directory", "--json"],
        vec![
            "artifact",
            "export",
            "unknown",
            "--directory",
            "relative",
            "--json",
        ],
        vec![
            "artifact",
            "export",
            "../escape",
            "--directory",
            directory,
            "--json",
        ],
        vec![
            "artifact",
            "export",
            "unknown",
            "--directory",
            directory,
            "--json",
            "--json",
        ],
        vec![
            "artifact",
            "export",
            "unknown",
            "--directory",
            directory,
            "--extra",
            "--json",
        ],
    ] {
        let error = fixture.json(&args, 2, "structured-error");
        assert_eq!(error["code"], "invalid_input");
    }
    let args = [
        "artifact",
        "export",
        "unknown",
        "--directory",
        directory,
        "--json",
    ];
    let error = fixture.json(&args[..args.len() - 1], 4, "structured-error");
    assert_eq!(error["code"], "unavailable");
    assert!(!fixture.socket().exists());
    fixture.start();
    let error = fixture.json(&args, 4, "structured-error");
    assert_eq!(error["code"], "not_found");
    assert_eq!(error["context"]["resource"], "unknown");
    fixture.stop();
}

#[test]
fn symlinked_root_components_report_private_path_error() {
    let fixture = Fixture::new();
    let target = fixture.path("real");
    fs::create_dir(&target).unwrap();
    let link = fixture.path("link");
    std::os::unix::fs::symlink(&target, &link).unwrap();
    for (variable, operation) in [
        ("RESUT_RUNTIME_ROOT", "status"),
        ("RESUT_RUNTIME_ROOT", "start"),
        ("RESUT_DATA_ROOT", "start"),
    ] {
        let args = [operation, "--json"];
        let output = fixture
            .cli(&args)
            .env(variable, link.join("root"))
            .output()
            .unwrap();
        expect_status(&output, 4, &args);
        let document: Value = serde_json::from_slice(&output.stdout).unwrap();
        check(&document, "structured-error");
        assert_eq!(document["code"], "permission_denied");
        let message = document["message"].as_str().unwrap();
        assert!(
            message.contains("private, user-owned") && message.contains("without symlinks"),
            "{document}"
        );
        assert!(!target.join("root").exists());
    }
    assert!(!fixture.socket().exists());
}

fn check_allocator_peak(result: &Value, size: u32, cold: bool) {
    let measurements = result["outcome"]["measurements"].as_array().unwrap();
    let metric = |name| measurements.iter().find(|m| m["metric"] == name);
    let active = metric("mlx_active_bytes").unwrap();
    let cache = metric("mlx_cache_bytes").unwrap();
    let peak = metric("mlx_peak_bytes").unwrap();
    let estimate = metric("estimated_peak_bytes").unwrap();
    assert_eq!(peak["source"], "mlx_allocator");
    assert_eq!(peak["unit"], "bytes");
    assert_eq!(peak["observation"]["availability"], "measured");
    assert_eq!(peak["observation"]["method"]["aggregation"], "high_water");
    assert_eq!(active["observation"]["method"]["aggregation"], "instant");
    assert_eq!(cache["observation"]["method"]["aggregation"], "instant");
    assert_eq!(estimate["observation"]["availability"], "estimated");
    let value = |m: &Value| m["observation"]["value"].as_f64().unwrap();
    let measured_bytes = value(peak);
    let estimated_bytes = value(estimate);
    assert!(measured_bytes >= value(active) && value(active) > 0.0);
    assert!(
        measured_bytes <= estimated_bytes,
        "{size}×{size} measured {measured_bytes:.0} bytes exceeds estimate {estimated_bytes:.0}"
    );

    let model_load = metric("mlx_model_load_peak_bytes");
    assert_eq!(model_load.is_some(), cold);
    let load_bytes = model_load.map(|load| {
        assert_eq!(load["stage"], "model_load");
        assert_eq!(load["observation"]["availability"], "measured");
        assert_eq!(load["observation"]["method"]["aggregation"], "high_water");
        let bytes = value(load);
        assert!(bytes > 0.0 && bytes <= measured_bytes);
        bytes
    });
    println!(
        "{size}×{size} cold={cold} mlx_peak_bytes={measured_bytes:.0} estimated_peak_bytes={estimated_bytes:.0} model_load_peak_bytes={load_bytes:?}"
    );
}

#[test]
fn live_and_offline_model_pages_agree() {
    let fixture = Fixture::new();
    fixture.start();
    let root = fixture.path("models");
    let mut cursor = None;
    for bundle in resut_model_store::BUNDLES {
        let mut args = vec!["model", "list", "--limit", "1", "--json"];
        if let Some(after) = cursor.as_deref() {
            args.extend(["--cursor", after]);
        }
        let live = fixture.json(&args, 0, "ipc-response");
        args.extend(["--store-root", root.to_str().unwrap()]);
        assert_eq!(live, fixture.json(&args, 0, "ipc-response"));
        let page = &live["reply"];
        assert_eq!(page["models"].as_array().unwrap().len(), 1);
        pinned(page, bundle.model, bundle.revision);
        cursor = page["next_cursor"].as_str().map(str::to_owned);
    }
    assert!(cursor.is_none());
    let invalid = fixture.json(
        &["model", "list", "--cursor", "unknown", "--json"],
        2,
        "structured-error",
    );
    assert_eq!(invalid["code"], "invalid_input");
    fixture.stop();
}

#[test]
fn dimensions_and_area_are_checked_before_model_availability() {
    let fixture = Fixture::new();
    fixture.start();
    let capabilities = fixture.json(&["capabilities", "--json"], 0, "capabilities");
    for model in [
        pinned(&capabilities, MODEL, REVISION),
        pinned(&capabilities, Z_MODEL, Z_REVISION),
        pinned(
            &capabilities,
            resut_model_store::FLUX3.model,
            resut_model_store::FLUX3.revision,
        ),
    ] {
        assert_eq!(model["max_image_area"], 4_194_304);
        assert_eq!(
            model["width"],
            json!({"min":256,"max":2560,"multiple_of":16})
        );
        assert_eq!(model["height"], model["width"]);
        for (width, height, field) in [
            (256, 256, None),
            (2560, 1440, None),
            (1440, 2560, None),
            (2048, 2048, None),
            (2560, 1632, None),
            (256, 320, None),
            (1280, 720, None),
            (1920, 1088, None),
            (240, 512, Some("/width")),
            (1920, 1080, Some("/height")),
            (2576, 256, Some("/width")),
            (256, 2576, Some("/height")),
            (2560, 1648, Some("/height")),
            (2560, 2560, Some("/height")),
        ] {
            let path = fixture.request("size.json", json!({}), width, height);
            let mut request: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
            request["model"] = model["model"].clone();
            request["revision"] = model["revision"].clone();
            fs::write(&path, serde_json::to_vec(&request).unwrap()).unwrap();
            let code = if field.is_some() {
                ErrorCode::InvalidInput
            } else {
                ErrorCode::Unavailable
            };
            let error = fixture.json(
                &[
                    "generate",
                    "--request",
                    path.to_str().unwrap(),
                    "--detach",
                    "--json",
                ],
                i32::from(code.exit_code()),
                "structured-error",
            );
            assert_eq!(error["code"], json!(code));
            if let Some(field) = field {
                assert_eq!(error["context"]["field"], field);
                let reason = if width * height > 4_194_304 {
                    "4194304 pixels"
                } else {
                    "256 to 2560 and divisible by 16"
                };
                assert!(error["message"].as_str().unwrap().contains(reason));
            }
        }
    }
    let jobs = fixture.json(&["job", "list", "--json"], 0, "ipc-response");
    assert_eq!(jobs["reply"]["jobs"], json!([]));
    fixture.stop();
}

#[test]
fn measurement_and_maintenance_leases_defer_competitors_and_release() {
    let fixture = Fixture::new();
    fixture.start();
    let (mut owner, granted) = fixture.hold_lease(&[
        "measurement",
        "lock",
        "external-session",
        "--ttl-seconds",
        "30",
        "--json",
    ]);
    let lease = &granted["measurement_lease"];
    assert_eq!(lease["holder"], "external-session");
    assert_eq!(
        lease["expires_unix_ms"].as_u64().unwrap() - lease["acquired_unix_ms"].as_u64().unwrap(),
        30_000
    );
    assert_eq!(granted["maintenance_locked"], false);
    assert_eq!(
        fixture.json(&["status", "--json"], 0, "daemon-status")["measurement_lease"],
        *lease
    );
    fixture.lifecycle_deferred(&["maintenance", "lock", "--json"]);
    fixture.lifecycle_deferred(&["maintenance", "drain", "--json"]);
    fixture.lifecycle_deferred(&["stop", "--json"]);
    fixture.lifecycle_deferred(&[
        "measurement",
        "lock",
        "other",
        "--ttl-seconds",
        "30",
        "--json",
    ]);
    let other_store = fixture.path("other-store");
    let remove = [
        "model",
        "remove",
        MODEL,
        "--revision",
        REVISION,
        "--store-root",
        other_store.to_str().unwrap(),
        "--json",
    ];
    fixture.lifecycle_deferred(&remove);
    assert!(!other_store.exists());

    owner.kill().unwrap();
    assert!(!owner.wait().unwrap().success());
    fixture.lease_released();
    let denied = fixture.json(&remove, 4, "structured-error");
    assert_eq!(denied["context"]["resource"], "daemon_running");

    let (mut expiring, _) = fixture.hold_lease(&[
        "measurement",
        "lock",
        "expiring",
        "--ttl-seconds",
        "1",
        "--json",
    ]);
    assert!(expiring.wait().unwrap().success());
    fixture.lease_released();

    let (mut activation, status) = fixture.hold_lease(&["maintenance", "lock", "--json"]);
    assert_eq!(status["maintenance_locked"], true);
    assert!(status["measurement_lease"].is_null());
    fixture.lifecycle_deferred(&[
        "measurement",
        "lock",
        "external-session",
        "--ttl-seconds",
        "30",
        "--json",
    ]);
    let workload = fixture.request("work.json", json!({}), 256, 256);
    fixture.lifecycle_deferred(&[
        "generate",
        "--request",
        workload.to_str().unwrap(),
        "--detach",
        "--json",
    ]);
    activation.kill().unwrap();
    activation.wait().unwrap();
    fixture.lease_released();
    fixture.stop();
    fixture.json(&remove, 0, "ipc-response");
}

#[test]
fn measurement_preserves_the_only_job_connection() {
    let mut fixture = Fixture::new();
    fixture.connections = 1;
    fixture.start();
    let (mut owner, _) = fixture.hold_lease(&[
        "measurement",
        "lock",
        "single-slot",
        "--ttl-seconds",
        "30",
        "--json",
    ]);
    let status = fixture.json(&["status", "--json"], 0, "daemon-status");
    assert_eq!(status["measurement_lease"]["holder"], "single-slot");
    let workload = fixture.request("work.json", json!({}), 256, 256);
    let response = fixture.json(
        &[
            "generate",
            "--request",
            workload.to_str().unwrap(),
            "--detach",
            "--json",
        ],
        i32::from(ErrorCode::Unavailable.exit_code()),
        "structured-error",
    );
    assert_eq!(response["code"], "unavailable");
    assert_eq!(response["context"]["field"], "/parameters/precision");
    assert!(
        response["message"]
            .as_str()
            .unwrap()
            .contains(&format!("resut model download {MODEL} --precision bf16"))
    );
    owner.kill().unwrap();
    owner.wait().unwrap();
    fixture.lease_released();
    fixture.stop();
}

#[test]
#[ignore = "set RESUT_GPU_TESTS=1 and select the model tier on the reference Mac"]
fn public_flux_daemon_acceptance() {
    assert_eq!(std::env::var("RESUT_GPU_TESTS").as_deref(), Ok("1"));
    let mut fixture = Fixture::with_cache(&[&FLUX]);
    // Keep a memory refusal within the valid geometry now that 2048² fits at 48 GiB.
    fixture.budget = Some(42 << 30);
    let epoch = fixture.start();
    let pear = repo().join("tests/fixtures/g5c/pear.json");
    let pear_document = fs::read(&pear).unwrap();
    check(
        &serde_json::from_slice(&pear_document).unwrap(),
        "generation-request",
    );
    let slow = fixture.request("long.json", json!({"steps":50}), 256, 256);

    let too_large = fixture.request("large.json", json!({}), 2048, 2048);
    let refusal = fixture.json(
        &[
            "generate",
            "--request",
            too_large.to_str().unwrap(),
            "--detach",
            "--json",
        ],
        7,
        "structured-error",
    );
    assert_eq!(refusal["code"], "resource_refused");
    assert_eq!(refusal["context"]["limit"], 42u64 << 30);
    assert!(refusal["message"].as_str().unwrap().contains(&format!(
        "with requested model alone (resident weights {FLUX_BYTES},"
    )));
    let unsupported = fixture.request("unsupported.json", json!({"precision":"f16"}), 256, 256);
    let result = fixture.json(
        &[
            "generate",
            "--request",
            unsupported.to_str().unwrap(),
            "--json",
        ],
        3,
        "structured-error",
    );
    assert_eq!(result["code"], "unsupported_capability");
    let params = fixture.request("steps.json", json!({"steps":51}), 256, 256);
    fixture.json(
        &["generate", "--request", params.to_str().unwrap(), "--json"],
        2,
        "structured-error",
    );
    assert_eq!(
        fixture.json(&["job", "list", "--json"], 0, "ipc-response")["reply"]["jobs"],
        json!([])
    );
    let state = fixture.json(&["model", "list", "--json"], 0, "ipc-response");
    assert_eq!(
        pinned(&state["reply"], MODEL, REVISION)["state"],
        "available"
    );

    let mut first_client = fixture
        .cli(&[
            "generate",
            "--request",
            pear.to_str().unwrap(),
            "--events",
            "jsonl",
        ])
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut line = String::new();
    let mut first_stdout = BufReader::new(first_client.stdout.take().unwrap());
    first_stdout.read_line(&mut line).unwrap();
    let queued: Value = serde_json::from_str(&line).unwrap();
    check(&queued, "job-event");
    assert_eq!(queued["event"]["type"], "queued");
    let first = queued["job_id"].as_str().unwrap().to_owned();
    first_client.kill().unwrap();
    first_client.wait().unwrap();
    drop(first_stdout);
    fixture.active(&first);
    let second = fixture.detach(&pear);
    let third = fixture.detach(&pear);
    let full = fixture.json(
        &[
            "generate",
            "--request",
            pear.to_str().unwrap(),
            "--detach",
            "--json",
        ],
        7,
        "structured-error",
    );
    assert_eq!(full["code"], "queue_full");
    let jobs = fixture.json(
        &["job", "list", "--limit", "2", "--json"],
        0,
        "ipc-response",
    );
    assert_eq!(jobs["reply"]["jobs"][0]["job_id"], first);
    assert_eq!(jobs["reply"]["jobs"][0]["state"], "running");
    assert_eq!(jobs["reply"]["jobs"][1]["job_id"], second);
    assert_eq!(jobs["reply"]["jobs"][1]["state"], "queued");
    let next = jobs["reply"]["next_cursor"].as_str().unwrap();
    let jobs = fixture.json(
        &["job", "list", "--cursor", next, "--json"],
        0,
        "ipc-response",
    );
    assert_eq!(jobs["reply"]["jobs"][0]["job_id"], third);

    let cancelled = fixture.json(&["job", "cancel", &third, "--json"], 0, "ipc-response");
    assert_eq!(cancelled["reply"]["job"]["state"], "cancelled");
    assert_eq!(
        fixture.json(&["job", "wait", &third, "--json"], 6, "generation-result")["outcome"]["state"],
        "cancelled"
    );

    let original = fixture.json(&["job", "wait", &first, "--json"], 0, "generation-result");
    let repeated = fixture.json(&["job", "wait", &second, "--json"], 0, "generation-result");
    check_allocator_peak(&original, 256, true);
    check_allocator_peak(&repeated, 256, false);
    let artifact = &original["outcome"]["outputs"][0];
    assert_eq!(
        original["outcome"]["effective_settings"]["hardware_path"],
        "apple_metal_mlx"
    );
    assert_eq!(original["engine"], epoch["engine"]);
    assert_eq!(artifact, &repeated["outcome"]["outputs"][0]);
    for result in [&original, &repeated] {
        let measurements = result["outcome"]["measurements"].as_array().unwrap();
        let loads = measurements
            .iter()
            .find(|m| m["metric"] == "model_loads")
            .unwrap();
        assert_eq!(loads["observation"]["value"], 1.0);
    }
    let artifact_id = artifact["id"].as_str().unwrap();
    let path = fixture.path(&format!("data/objects/{artifact_id}.png"));
    let mut bytes = fs::File::open(&path).unwrap();
    let mut header = [0; 24];
    bytes.read_exact(&mut header).unwrap();
    assert_eq!(&header[..8], b"\x89PNG\r\n\x1a\n");
    assert_eq!(u32::from_be_bytes(header[16..20].try_into().unwrap()), 256);
    assert_eq!(u32::from_be_bytes(header[20..24].try_into().unwrap()), 256);
    let png = Command::new("/usr/bin/sips")
        .args(["-g", "format", "-g", "pixelWidth", "-g", "pixelHeight"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(png.status.success());
    assert!(String::from_utf8_lossy(&png.stdout).contains("format: png"));
    let model = fixture.json(
        &["model", "inspect", MODEL, "--revision", REVISION, "--json"],
        0,
        "ipc-response",
    );
    assert_eq!(model["reply"]["model"]["state"], "resident");

    let running = fixture.detach(&slow);
    fixture.active(&running);
    let cancelled = fixture.json(&["job", "cancel", &running, "--json"], 0, "ipc-response");
    assert_eq!(cancelled["reply"]["job"]["state"], "cancelling");
    fixture.json(&["job", "wait", &running, "--json"], 6, "generation-result");
    let output = fixture.output(
        &[
            "generate",
            "--request",
            pear.to_str().unwrap(),
            "--events",
            "jsonl",
        ],
        0,
    );
    let events: Vec<Value> = String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .map(|line| {
            let event = serde_json::from_str(line).unwrap();
            check(&event, "job-event");
            event
        })
        .collect();
    assert_eq!(events[0]["event"]["type"], "queued");
    assert_eq!(events[0]["sequence"], 0);
    assert!(
        events
            .windows(2)
            .all(|pair| pair[0]["sequence"].as_u64() < pair[1]["sequence"].as_u64())
    );
    assert_eq!(events.last().unwrap()["event"]["type"], "result");
    assert_eq!(
        events.last().unwrap()["event"]["result"]["outcome"]["outputs"][0],
        *artifact
    );
    let before = fs::read(&path).unwrap();
    let mut different_seed: Value = serde_json::from_slice(&pear_document).unwrap();
    different_seed["seed"] = json!("000000000000002b");
    let different_seed_path = fixture.path("different-seed.json");
    fs::write(
        &different_seed_path,
        serde_json::to_vec(&different_seed).unwrap(),
    )
    .unwrap();
    let different = fixture.json(
        &[
            "generate",
            "--request",
            different_seed_path.to_str().unwrap(),
            "--json",
        ],
        0,
        "generation-result",
    );
    assert_ne!(
        different["outcome"]["outputs"][0]["sha256"],
        artifact["sha256"]
    );

    for size in [1024, 1536] {
        let request = fixture.request("peak.json", json!({"steps":4}), size, size);
        let result = fixture.json(
            &["generate", "--request", request.to_str().unwrap(), "--json"],
            0,
            "generation-result",
        );
        check_allocator_peak(&result, size, false);
    }

    let draining = fixture.detach(&pear);
    fixture.stop();
    fixture.start();
    assert_eq!(fixture.state(&draining), "succeeded");
    let drained_result = fixture.json(
        &["job", "wait", &draining, "--json"],
        0,
        "generation-result",
    );
    check_allocator_peak(&drained_result, 256, false);
    let restored = fixture.json(&["job", "status", &first, "--json"], 0, "ipc-response");
    let original_request: resut_contracts::GenerationRequest =
        serde_json::from_slice(&pear_document).unwrap();
    let restored_request: resut_contracts::GenerationRequest =
        serde_json::from_value(restored["reply"]["job"]["request"].clone()).unwrap();
    assert_eq!(restored_request, original_request);
    assert_eq!(
        restored["reply"]["job"]["effective_settings"],
        original["outcome"]["effective_settings"]
    );
    assert_eq!(restored["reply"]["job"]["engine"], original["engine"]);
    assert_eq!(fs::read(&path).unwrap(), before);
    let response = fixture.json(
        &["artifact", "inspect", artifact_id, "--json"],
        0,
        "ipc-response",
    );
    assert_eq!(response["reply"]["artifact"], *artifact);

    let orphan = fixture.detach(&slow);
    fixture.active(&orphan);
    let pending = fixture.detach(&pear);
    kill_peer(&fixture.stream());
    fixture.stopped_after_crash();
    fixture.start();
    for job in [&orphan, &pending] {
        assert_eq!(fixture.state(job), "interrupted");
        let result = fixture.json(&["job", "wait", job, "--json"], 6, "generation-result");
        assert_eq!(result["outcome"]["error"]["code"], "interrupted");
    }
    fixture.stop();
    assert_eq!(fs::read(path).unwrap(), before);
    println!(
        "FLUX pear PNG SHA-256 {artifact_id}; original and repeated jobs used the same single resident load"
    );
}

fn at_model_load(
    fixture: &Fixture,
    path: &Path,
) -> (Child, BufReader<std::process::ChildStdout>, String) {
    let mut child = fixture
        .cli(&[
            "generate",
            "--request",
            path.to_str().unwrap(),
            "--events",
            "jsonl",
        ])
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());
    for line in stdout.by_ref().lines() {
        let event: Value = serde_json::from_str(&line.unwrap()).unwrap();
        check(&event, "job-event");
        if event["event"]["stage"] == "model_load" {
            return (child, stdout, event["job_id"].as_str().unwrap().into());
        }
    }
    let status = child.wait().unwrap();
    panic!("expected model_load event, client exited with {status}");
}

fn metric(result: &Value, metric: &str) -> f64 {
    result["outcome"]["measurements"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["metric"] == metric)
        .unwrap()["observation"]["value"]
        .as_f64()
        .unwrap()
}

fn host_memory(label: &str) {
    let output = Command::new("/usr/sbin/sysctl")
        .args(["kern.memorystatus_vm_pressure_level", "vm.swapusage"])
        .output()
        .unwrap();
    assert!(output.status.success());
    println!("{label}\n{}", String::from_utf8_lossy(&output.stdout));
}

fn resized(fixture: &Fixture, original: &Path, name: &str, size: u32) -> PathBuf {
    let mut request: Value = serde_json::from_slice(&fs::read(original).unwrap()).unwrap();
    request["width"] = size.into();
    request["height"] = size.into();
    let path = fixture.path(name);
    fs::write(&path, serde_json::to_vec(&request).unwrap()).unwrap();
    path
}

fn valid_png(fixture: &Fixture, result: &Value, size: u32) -> Vec<u8> {
    let artifact = &result["outcome"]["outputs"][0];
    let path = fixture.path(&format!(
        "data/objects/{}.png",
        artifact["id"].as_str().unwrap()
    ));
    let output = Command::new("/usr/bin/sips")
        .args(["-g", "format", "-g", "pixelWidth", "-g", "pixelHeight"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(output.status.success());
    let info = String::from_utf8_lossy(&output.stdout);
    for expected in [
        String::from("format: png"),
        format!("pixelWidth: {size}"),
        format!("pixelHeight: {size}"),
    ] {
        assert!(info.contains(&expected), "{info}");
    }
    fs::read(&path).unwrap()
}

#[test]
#[ignore = "set RESUT_GPU_TESTS=1 and select the model tier on the reference Mac"]
fn public_two_model_daemon_acceptance() {
    assert_eq!(std::env::var("RESUT_GPU_TESTS").as_deref(), Ok("1"));
    let mut fixture = Fixture::with_cache(&[&FLUX, &Z_IMAGE]);
    // Exercise explicit dual residence. Default BF16 switching is qualified by G9d.
    fixture.budget = Some(48 << 30);
    let flux = repo().join("tests/fixtures/g5c/pear.json");
    let z = repo().join("tests/fixtures/g6c/pear-z-image.json");
    host_memory("Before Z-Image serving runs");
    fixture.start();

    let capabilities = fixture.json(&["capabilities", "--json"], 0, "capabilities");
    assert_eq!(capabilities["interfaces"]["evidence_bundle"], json!([1, 2]));
    assert_eq!(
        pinned(&capabilities, MODEL, REVISION)["admissible_max_square"],
        2048
    );
    let z_capability = pinned(&capabilities, Z_MODEL, Z_REVISION);
    assert_eq!(z_capability["admissible_max_square"], 2000);
    assert_eq!(z_capability["model"], Z_MODEL);
    assert_eq!(z_capability["revision"], Z_REVISION);
    assert_eq!(z_capability["state"], "available");
    assert_eq!(
        z_capability["width"],
        json!({"min":256,"max":2560,"multiple_of":16})
    );
    assert_eq!(z_capability["height"], z_capability["width"]);
    assert_eq!(z_capability["guidance"], json!({"min":0.0,"max":0.0}));
    assert_eq!(z_capability["steps"], json!({"min":2,"max":50}));
    assert_eq!(z_capability["schedulers"], json!(["z_image_euler"]));
    let page = fixture.json(
        &["model", "list", "--limit", "1", "--json"],
        0,
        "ipc-response",
    );
    assert_eq!(page["reply"]["models"][0]["model"], MODEL);
    let cursor = page["reply"]["next_cursor"].as_str().unwrap();
    let page = fixture.json(
        &["model", "list", "--cursor", cursor, "--json"],
        0,
        "ipc-response",
    );
    assert_eq!(page["reply"]["models"][0]["model"], Z_MODEL);

    let (mut measurement, lease_status) = fixture.hold_lease(&[
        "measurement",
        "lock",
        "two-models",
        "--ttl-seconds",
        "120",
        "--json",
    ]);
    let first = fixture.detach(&flux);
    fixture.active(&first);
    let second = fixture.detach(&z);
    let third = fixture.detach(&flux);
    let queued = fixture.json(&["job", "list", "--json"], 0, "ipc-response");
    let jobs = queued["reply"]["jobs"].as_array().unwrap();
    assert_eq!(
        jobs.iter()
            .map(|job| job["job_id"].as_str().unwrap())
            .collect::<Vec<_>>(),
        [&first, &second, &third]
    );
    assert_eq!(jobs[0]["state"], "running");
    assert_eq!(jobs[1]["state"], "queued");
    assert_eq!(jobs[2]["state"], "queued");
    let status = fixture.json(&["status", "--json"], 0, "daemon-status");
    assert_eq!(
        status["measurement_lease"],
        lease_status["measurement_lease"]
    );
    fixture.lifecycle_deferred(&["maintenance", "lock", "--json"]);
    assert_eq!(status["active_job"], first);
    assert_eq!(status["waiting_jobs"], 2);

    let first = fixture.wait(&first, 0);
    let second = fixture.wait(&second, 0);
    let third = fixture.wait(&third, 0);
    assert_eq!(
        fixture.json(&["status", "--json"], 0, "daemon-status")["measurement_lease"],
        lease_status["measurement_lease"],
    );
    measurement.kill().unwrap();
    measurement.wait().unwrap();
    fixture.lease_released();
    check_allocator_peak(&first, 256, true);
    check_allocator_peak(&second, 256, true);
    check_allocator_peak(&third, 256, false);
    assert_eq!(metric(&first, "resident_weights_bytes"), FLUX_BYTES as f64);
    for result in [&second, &third] {
        assert_eq!(
            metric(result, "resident_weights_bytes"),
            (FLUX_BYTES + Z_BYTES) as f64
        );
        assert_eq!(metric(result, "model_loads"), 1.0);
    }
    assert_eq!(
        metric(&second, "retained_other_model_bytes"),
        FLUX_BYTES as f64
    );
    assert_eq!(metric(&third, "retained_other_model_bytes"), Z_BYTES as f64);
    assert_eq!(first["outcome"]["outputs"], third["outcome"]["outputs"]);
    assert_eq!(second["outcome"]["effective_settings"]["steps"], 9);
    assert_eq!(second["outcome"]["effective_settings"]["guidance"], 0.0);
    assert_eq!(
        second["outcome"]["effective_settings"]["scheduler"],
        "z_image_euler"
    );
    let flux_png = valid_png(&fixture, &first, 256);
    let z_png = valid_png(&fixture, &second, 256);
    let artifact = &first["outcome"]["outputs"][0];
    let artifact_id = artifact["id"].as_str().unwrap();
    let directory = fixture.path("export");
    fs::create_dir(&directory).unwrap();
    let args = [
        "artifact",
        "export",
        artifact_id,
        "--directory",
        directory.to_str().unwrap(),
        "--json",
    ];
    let response = fixture.json(&args, 0, "ipc-response");
    let filename = format!("{artifact_id}.png");
    assert_eq!(
        response["reply"],
        json!({
            "kind": "artifact_export", "artifact": artifact, "path": filename,
        })
    );
    let exported_path = directory.join(filename);
    let exported = fs::read(&exported_path).unwrap();
    assert_eq!(exported, flux_png);
    assert_eq!(
        exported.len(),
        artifact["size_bytes"].as_u64().unwrap() as usize
    );
    let exported_sha = sha256(&exported);
    assert_eq!(exported_sha, artifact["sha256"].as_str().unwrap());
    assert_eq!(
        exported_sha,
        "03355bb3d520294e141e9254b53c107001e435b8eb4d77feeedbd2e18fc49097"
    );
    assert_eq!(
        sha256(&z_png),
        "288d8b89411af7fbe2e81a3ded4ffda7ed6f5b00ee8360012c4fe05e15a6f3d5"
    );
    let error = fixture.json(&args, 2, "structured-error");
    assert_eq!(error["code"], "invalid_input");
    assert_eq!(error["context"]["resource"], "export_target_exists");
    assert_eq!(fs::read(&exported_path).unwrap(), exported);
    assert_eq!(fs::read_dir(&directory).unwrap().count(), 1);
    assert_ne!(flux_png, z_png);
    let z_repeat = fixture.generate(&z);
    check_allocator_peak(&z_repeat, 256, false);
    assert_eq!(z_repeat["outcome"]["outputs"], second["outcome"]["outputs"]);
    assert_eq!(valid_png(&fixture, &z_repeat, 256), z_png);
    println!(
        "Z-Image pear PNG SHA-256 {}",
        second["outcome"]["outputs"][0]["sha256"]
    );

    let too_large = resized(&fixture, &z, "refuse.json", 2016);
    let error = fixture.json(
        &[
            "generate",
            "--request",
            too_large.to_str().unwrap(),
            "--detach",
            "--json",
        ],
        7,
        "structured-error",
    );
    assert_eq!(error["code"], "resource_refused");
    let message = error["message"].as_str().unwrap();
    assert!(
        message.contains(&format!("additional resident weights {FLUX_BYTES}")),
        "{error}"
    );
    println!("Combined residency refusal {message}");
    let jobs = fixture.json(&["job", "list", "--json"], 0, "ipc-response");
    assert_eq!(jobs["reply"]["jobs"].as_array().unwrap().len(), 4);
    let flux_large = resized(&fixture, &flux, "large-flux.json", 1536);
    let large_job = fixture.detach(&flux_large);
    fixture.active(&large_job);
    let queued_switch = fixture.detach(&z);
    assert_eq!(fixture.state(&queued_switch), "queued");
    let cancelled = fixture.json(
        &["job", "cancel", &queued_switch, "--json"],
        0,
        "ipc-response",
    );
    assert_eq!(cancelled["reply"]["job"]["state"], "cancelled");
    assert_eq!(
        fixture.wait(&queued_switch, 6)["outcome"]["state"],
        "cancelled"
    );
    let after_refusal = fixture.wait(&large_job, 0);
    check_allocator_peak(&after_refusal, 1536, false);
    assert_eq!(
        metric(&after_refusal, "unloaded_other_model_bytes"),
        Z_BYTES as f64
    );
    assert_eq!(
        metric(&after_refusal, "resident_weights_bytes"),
        FLUX_BYTES as f64
    );

    let z_large = resized(&fixture, &z, "large-z.json", 1536);
    let (mut client, stdout, switching) = at_model_load(&fixture, &z_large);
    let response = fixture.json(
        &["model", "inspect", MODEL, "--revision", REVISION, "--json"],
        0,
        "ipc-response",
    );
    assert_eq!(response["reply"]["model"]["state"], "available");
    let cancelled = fixture.json(&["job", "cancel", &switching, "--json"], 0, "ipc-response");
    assert_eq!(cancelled["reply"]["job"]["state"], "cancelling");
    let last: Value = serde_json::from_str(&stdout.lines().last().unwrap().unwrap()).unwrap();
    assert_eq!(last["event"]["result"]["outcome"]["state"], "cancelled");
    assert_eq!(client.wait().unwrap().code(), Some(6));
    let z_after_cancel = fixture.generate(&z_large);
    check_allocator_peak(&z_after_cancel, 1536, true);
    valid_png(&fixture, &z_after_cancel, 1536);

    let (mut client, stdout, orphan) = at_model_load(&fixture, &flux);
    let pending = fixture.detach(&z);
    assert_eq!(fixture.state(&pending), "queued");
    kill_peer(&fixture.stream());
    drop(stdout);
    client.wait().unwrap();
    fixture.stopped_after_crash();
    fixture.start();
    for job in [&orphan, &pending] {
        assert_eq!(fixture.state(job), "interrupted");
        assert_eq!(
            fixture.wait(job, 6)["outcome"]["error"]["code"],
            "interrupted"
        );
    }
    assert_eq!(valid_png(&fixture, &second, 256), z_png);
    fixture.stop();
    host_memory("After Z-Image serving runs and daemon stop");
}

fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

#[test]
#[ignore = "set RESUT_GPU_TESTS=1 and select the model tier on the reference Mac"]
fn public_flux_2048_with_explicit_budget() {
    public_2048(&FLUX, "tests/fixtures/g5c/pear.json", 56 << 30);
}

#[test]
#[ignore = "set RESUT_GPU_TESTS=1 and select the model tier on the reference Mac"]
fn public_z_image_2048_with_explicit_budget() {
    public_2048(&Z_IMAGE, "tests/fixtures/g6c/pear-z-image.json", 61 << 30);
}

fn public_2048(bundle: &Bundle, workload: &str, budget: u64) {
    assert_eq!(std::env::var("RESUT_GPU_TESTS").as_deref(), Ok("1"));
    let mut fixture = Fixture::with_cache(&[bundle]);
    fixture.budget = Some(budget);
    host_memory(&format!("Before 2048 job at budget {budget}"));
    fixture.start();
    let pear = repo().join(workload);
    let workload = serde_json::from_slice::<Value>(&fs::read(&pear).unwrap()).unwrap();
    let capabilities = fixture.json(&["capabilities", "--json"], 0, "capabilities");
    let model = capabilities["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|model| model["model"] == workload["model"])
        .unwrap();
    assert_eq!(model["admissible_max_square"], 2048);
    let large = resized(&fixture, &pear, "large.json", 2048);
    let result = fixture.generate(&large);
    check_allocator_peak(&result, 2048, true);
    valid_png(&fixture, &result, 2048);
    fixture.stop();
    host_memory("After 2048 job and daemon stop");
}

#[test]
#[ignore = "set RESUT_GPU_TESTS=1 and select the model tier on the reference Mac"]
fn public_observability_variants() {
    assert_eq!(std::env::var("RESUT_GPU_TESTS").as_deref(), Ok("1"));
    let fixture = Fixture::with_cache(&[&FLUX]);
    let pear = fixture.request("observed.json", json!({"steps":1}), 256, 256);
    fixture.start();
    let default = fixture.wait(&fixture.detach(&pear), 0);
    fixture.stop();
    let hash = &default["outcome"]["outputs"][0]["sha256"];
    assert!(hash.is_string());

    if !cfg!(feature = "telemetry") {
        assert!(default["outcome"].get("measurements").is_none());
        return;
    }
    for stage in [
        "queue",
        "run",
        "model_load",
        "text_encoder",
        "denoising_step_01",
        "vae",
        "pixels",
        "png",
    ] {
        let timing = default["outcome"]["measurements"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["metric"] == "stage_duration_ns" && m["stage"] == stage)
            .unwrap();
        assert_eq!(timing["unit"], "nanoseconds");
        assert_eq!(timing["observation"]["method"]["clock"], "host_monotonic");
        assert!(timing["observation"]["value"].as_f64().unwrap() > 0.0);
    }
    let measurements = default["outcome"]["measurements"].as_array().unwrap();
    assert!(
        measurements
            .iter()
            .all(|m| m["source"] != "mlx_tensor_metadata")
    );
    assert_eq!(metric(&default, "collector_dropped_events"), 0.0);
    assert_eq!(metric(&default, "collector_failures"), 0.0);
    if cfg!(feature = "profiling") {
        assert!(
            measurements
                .iter()
                .any(|m| m["metric"] == "operation_elapsed_ns")
        );
        assert!(
            measurements
                .iter()
                .any(|m| m["metric"] == "residency_no_other_model")
        );
        assert!(
            measurements
                .iter()
                .any(|m| m["metric"] == "kernel_device_duration_ns"
                    && m["observation"]["availability"] == "unavailable")
        );
    }

    let start = fixture
        .cli(&["start", "--json"])
        .env("RESUT_TRACE_CAPACITY", "1")
        .env("RESUT_DIAGNOSTICS", "1")
        .env("RESUT_TRACE_EVERY", "2")
        .output()
        .unwrap();
    expect_status(&start, 0, &["start"]);
    let sampled = fixture.wait(&fixture.detach(&pear), 0);
    let skipped = fixture.wait(&fixture.detach(&pear), 0);
    assert!(metric(&sampled, "collector_dropped_events") > 0.0);
    assert_eq!(metric(&sampled, "collector_failures"), 0.0);
    assert!(skipped["outcome"].get("measurements").is_none());
    fixture.stop();

    let start = fixture
        .cli(&["start", "--json"])
        .env("RESUT_TELEMETRY", "0")
        .env("RESUT_PROFILING", "0")
        .env(
            "RESUT_DIAGNOSTICS",
            if cfg!(feature = "diagnostics") {
                "1"
            } else {
                "0"
            },
        )
        .output()
        .unwrap();
    expect_status(&start, 0, &["start"]);
    let toggled = fixture.wait(&fixture.detach(&pear), 0);
    if cfg!(feature = "diagnostics") {
        let many_steps = fixture.request("many-steps.json", json!({"steps":20}), 256, 256);
        let events = fixture.output(
            &[
                "generate",
                "--request",
                many_steps.to_str().unwrap(),
                "--events",
                "jsonl",
            ],
            0,
        );
        let terminal = events
            .stdout
            .split(|byte| *byte == b'\n')
            .rfind(|line| !line.is_empty())
            .unwrap();
        let terminal: Value = serde_json::from_slice(terminal).unwrap();
        check(&terminal, "job-event");
        let result = &terminal["event"]["result"];
        assert_eq!(metric(result, "collector_dropped_events"), 0.0);
        assert_eq!(metric(result, "collector_failures"), 0.0);
        assert_eq!(result["outcome"]["state"], "succeeded");
        let folded = result["outcome"]["measurements"].as_array().unwrap();
        for stage in ["denoiser_steps_01_to_20", "denoising_steps_01_to_20"] {
            assert!(
                folded
                    .iter()
                    .any(|m| m["metric"] == "tensor_dimension_0" && m["stage"] == stage)
            );
        }
        assert!(
            folded
                .iter()
                .any(|m| m["metric"] == "tensor_dimension_0" && m["stage"] == "pixels")
        );
        let measurements = toggled["outcome"]["measurements"].as_array().unwrap();
        assert!(
            measurements
                .iter()
                .any(|m| m["metric"] == "tensor_dimension_0")
        );
        assert!(measurements.iter().any(
            |m| m["metric"] == "tensor_mean" && m["observation"]["availability"] == "measured"
        ));
        assert!(measurements.iter().any(
            |m| m["metric"] == "tensor_reference_delta" && m["observation"]["value"].is_null()
        ));
        assert!(
            measurements.iter().all(
                |m| m["metric"] != "stage_duration_ns" && m["metric"] != "operation_elapsed_ns"
            )
        );
    } else {
        assert!(toggled["outcome"].get("measurements").is_none());
    }
    fixture.stop();
    for result in [sampled, skipped, toggled] {
        assert_eq!(&result["outcome"]["outputs"][0]["sha256"], hash);
    }
}

#[test]
#[ignore = "set RESUT_GPU_TESTS=1 and prepare the G8b quantized store"]
fn public_q8_daemon_acceptance() {
    packed_daemon_acceptance("build/g8b-model-store", "u8", "u4", "affine_q8");
}

#[test]
#[ignore = "set RESUT_GPU_TESTS=1 and prepare the G8c quantized store"]
fn public_q4_daemon_acceptance() {
    packed_daemon_acceptance("build/g8c-model-store", "u4", "u8", "affine_q4");
}

fn packed_daemon_acceptance(store: &str, dtype: &str, other_dtype: &str, optimization: &str) {
    assert_eq!(std::env::var("RESUT_GPU_TESTS").as_deref(), Ok("1"));
    let root = repo().join(store);
    assert!(root.is_dir(), "missing converted packed store");
    let mut fixture = Fixture::new();
    fixture.model_store = Some(root);
    fixture.budget = Some(20 << 30);
    fixture.start();
    let capabilities = fixture.json(&["capabilities", "--json"], 0, "capabilities");
    for (index, request) in [
        "tests/fixtures/g5c/pear.json",
        "tests/fixtures/g6c/pear-z-image.json",
    ]
    .into_iter()
    .enumerate()
    {
        let path = repo().join(request);
        let rejected = fixture.json(
            &["generate", "--request", path.to_str().unwrap(), "--json"],
            3,
            "structured-error",
        );
        assert_eq!(rejected["code"], "unsupported_capability");

        let packed_request = fixture.path(&format!("{dtype}-{index}.json"));
        let mut document: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
        let mode = pinned(
            &capabilities,
            document["model"].as_str().unwrap(),
            document["revision"].as_str().unwrap(),
        );
        assert_eq!(mode["precision"], json!([dtype]));
        assert_eq!(mode["profiles"], json!(["optimized"]));
        assert!(mode["admissible_max_square"].as_u64().unwrap() >= 512);
        document["profile"] = json!("optimized");
        document["parameters"]["precision"] = json!(other_dtype);
        fs::write(&packed_request, serde_json::to_vec(&document).unwrap()).unwrap();
        let rejected = fixture.json(
            &[
                "generate",
                "--request",
                packed_request.to_str().unwrap(),
                "--json",
            ],
            3,
            "structured-error",
        );
        assert_eq!(rejected["code"], "unsupported_capability");
        document["parameters"]["precision"] = json!(dtype);
        fs::write(&packed_request, serde_json::to_vec(&document).unwrap()).unwrap();
        let result = fixture.generate(&packed_request);
        let outcome = &result["outcome"];
        assert_eq!(outcome["state"], "succeeded");
        let effective = &outcome["effective_settings"];
        assert_eq!(effective["profile"], "optimized");
        assert_eq!(effective["optimizations"][optimization], true);
        let precision = effective["precision"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["component"] == "denoiser")
            .unwrap();
        assert_eq!(precision["weights"], dtype);
        assert_eq!(precision["arithmetic"], "bf16");
        assert_eq!(outcome["outputs"][0]["image"]["width"], document["width"]);
        assert_eq!(
            fixture.generate(&packed_request)["outcome"]["outputs"][0]["sha256"],
            outcome["outputs"][0]["sha256"]
        );

        let admitted = mode["admissible_max_square"].as_u64().unwrap();
        let max = mode["width"]["max"]
            .as_u64()
            .unwrap()
            .min(mode["max_image_area"].as_u64().unwrap().isqrt());
        assert!(admitted < max);
        document["width"] = json!(max);
        document["height"] = json!(max);
        fs::write(&packed_request, serde_json::to_vec(&document).unwrap()).unwrap();
        let refused = fixture.json(
            &[
                "generate",
                "--request",
                packed_request.to_str().unwrap(),
                "--json",
            ],
            7,
            "structured-error",
        );
        assert_eq!(refused["code"], "resource_refused");
        assert_eq!(refused["context"]["limit"], 20u64 << 30);
    }
    fixture.stop();
}

fn third_request(fixture: &Fixture, parameters: Value, prompt: &str) -> PathBuf {
    let path = fixture.path("third.json");
    let mut request: Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/n4-pear.json")).unwrap();
    request["parameters"] = parameters;
    request["prompt"] = prompt.into();
    fs::write(&path, serde_json::to_vec(&request).unwrap()).unwrap();
    path
}

fn refused(fixture: &Fixture, path: &Path, code: ErrorCode) -> Value {
    let error = fixture.json(
        &[
            "generate",
            "--request",
            path.to_str().unwrap(),
            "--detach",
            "--json",
        ],
        i32::from(code.exit_code()),
        "structured-error",
    );
    assert_eq!(error["code"], json!(code));
    error
}

#[test]
fn public_distilled_profile_checks_options_before_missing_installation() {
    let f = Fixture::new();
    f.start();
    let bundle = &resut_model_store::FLUX3;
    let caps = f.json(&["capabilities", "--json"], 0, "capabilities");
    let profile = pinned(&caps, bundle.model, bundle.revision);
    assert_eq!(profile["state"], "absent");
    assert_eq!(profile["admissible_max_square"], 0);
    assert_eq!(profile["precision"], json!(["bf16"]));
    assert!(profile.get("guidance").is_none());
    assert_eq!(profile["max_prompt_tokens"], 8192);
    assert_eq!(profile["steps"], json!({"min":16,"max":16}));
    for (params, code, field) in [
        (
            json!({"guidance":0}),
            ErrorCode::UnsupportedCapability,
            "guidance",
        ),
        (json!({"steps":15}), ErrorCode::InvalidInput, "steps"),
        (
            json!({"precision":"u4"}),
            ErrorCode::UnsupportedCapability,
            "precision",
        ),
        (
            json!({"scheduler":"flux2_euler"}),
            ErrorCode::UnsupportedCapability,
            "scheduler",
        ),
    ] {
        let error = refused(&f, &third_request(&f, params, "test"), code);
        assert_eq!(error["context"]["field"], format!("/parameters/{field}"));
    }
    let missing = refused(
        &f,
        &third_request(&f, json!({}), "test"),
        ErrorCode::Unavailable,
    );
    assert!(missing["message"].as_str().unwrap().contains("--offline"));
    refused(
        &f,
        &third_request(&f, json!({"steps":16}), "test"),
        ErrorCode::Unavailable,
    );
    assert_eq!(
        f.json(&["job", "list", "--json"], 0, "ipc-response")["reply"]["jobs"],
        json!([])
    );
    f.stop();
}

#[test]
#[ignore = "RESUT_GPU_TESTS=1 and complete FLUX.2, Z-Image and FLUX 3 snapshots"]
fn public_three_model_daemon_acceptance() {
    assert_eq!(std::env::var("RESUT_GPU_TESTS").as_deref(), Ok("1"));
    let f = Fixture::with_cache(&[&FLUX, &Z_IMAGE, &FLUX3]);
    f.start();
    let bundle = &resut_model_store::FLUX3;
    let caps = f.json(&["capabilities", "--json"], 0, "capabilities");
    assert_eq!(
        pinned(&caps, bundle.model, bundle.revision)["admissible_max_square"],
        2048
    );
    assert_eq!(
        pinned(&caps, bundle.model, bundle.revision)["max_prompt_tokens"],
        8192
    );
    let error = refused(
        &f,
        &third_request(&f, json!({}), &" apple".repeat(8185)),
        ErrorCode::InvalidInput,
    );
    assert_eq!(error["context"]["field"], "/prompt");
    assert_eq!(
        error["message"],
        "rendered prompt has 8193 tokens, maximum is 8192"
    );
    refused(
        &f,
        &third_request(&f, json!({"guidance":1}), "test"),
        ErrorCode::UnsupportedCapability,
    );
    let list = f.json(&["model", "list", "--json"], 0, "ipc-response");
    assert_eq!(
        pinned(&list["reply"], bundle.model, bundle.revision)["state"],
        "available"
    );
    assert_eq!(
        f.json(&["job", "list", "--json"], 0, "ipc-response")["reply"]["jobs"],
        json!([])
    );
    let scene = third_request(
        &f,
        json!({}),
        include_str!("../../../tests/fixtures/n4-bakery.txt"),
    );
    let mut first = None;
    for path in [
        &scene,
        &repo().join("tests/fixtures/g5c/pear.json"),
        &repo().join("tests/fixtures/g6c/pear-z-image.json"),
        &scene,
    ] {
        let result = f.generate(path);
        let png = valid_png(&f, &result, 256);
        let peak = metric(&result, "mlx_peak_bytes");
        let plan = metric(&result, "estimated_peak_bytes");
        println!(
            "{} peak={peak} plan={plan} retained={} unloaded={}",
            path.file_name().unwrap().to_string_lossy(),
            metric(&result, "retained_other_model_bytes"),
            metric(&result, "unloaded_other_model_bytes")
        );
        assert!(peak > 0. && peak <= plan && plan <= (48_u64 << 30) as f64);
        if path == &scene {
            let settings = &result["outcome"]["effective_settings"];
            assert_eq!(settings["steps"], 16);
            assert_eq!(
                settings["optimizations"],
                json!({"accelerated_fp32_products":true})
            );
            for (name, count) in [
                ("arithmetic_dtype_f32", 2),
                ("accelerated_fp32_products", 3),
                ("stored_weights_bf16", 2),
                ("stored_weights_f32", 1),
            ] {
                let metrics = result["outcome"]["measurements"].as_array().unwrap();
                assert_eq!(
                    metrics
                        .iter()
                        .filter(|event| event["metric"] == name)
                        .count(),
                    count
                );
            }
            let precision = settings["precision"].as_array().unwrap();
            assert_eq!(precision.len(), 5);
            for row in precision {
                let weights = match row["component"].as_str().unwrap() {
                    "text_encoder" | "denoiser" => "bf16",
                    "scheduler" | "vae" | "pixels" => "f32",
                    _ => panic!("unknown component"),
                };
                assert_eq!(row["weights"], weights);
                assert_eq!(row["arithmetic"], "f32");
                assert_eq!(row["accumulator"], "f32");
            }
            if let Some(original) = first.take() {
                assert_eq!(png, original)
            } else {
                first = Some(png)
            }
        }
    }
    let job = f.detach(&resized(&f, &scene, "cancel.json", 1024));
    f.active(&job);
    thread::sleep(Duration::from_secs(2));
    f.json(&["job", "cancel", &job, "--json"], 0, "ipc-response");
    assert_eq!(f.wait(&job, 6)["outcome"]["state"], "cancelled");
    f.stop();
}

#[test]
#[ignore = "RESUT_GPU_TESTS=1 and complete Qwen-Image-2.1 and FLUX 3 snapshots"]
fn public_flux3_preserves_qwen_products_in_one_daemon() {
    use std::os::unix::fs::MetadataExt;

    assert_eq!(std::env::var("RESUT_GPU_TESTS").as_deref(), Ok("1"));
    let qwen = &resut_model_store::QWEN_IMAGE;
    let f = Fixture::with_cache(&[qwen, &FLUX3]);
    let prompt = "A green pear on a white ceramic plate, side view, soft daylight.";
    let qwen_request = f.path("qwen.json");
    fs::write(
        &qwen_request,
        serde_json::to_vec(&json!({
            "request_revision": 1, "task": "text_to_image",
            "model": qwen.model, "revision": qwen.revision, "prompt": prompt,
            "width": 256, "height": 256, "seed": "000000000000002a",
            "profile": "reference", "parameters": {}
        }))
        .unwrap(),
    )
    .unwrap();
    let flux3_request = third_request(&f, json!({}), prompt);
    f.start();
    let socket_inode = fs::symlink_metadata(f.socket()).unwrap().ino();
    let first = f.generate(&qwen_request);
    let original = valid_png(&f, &first, 256);
    let flux3 = f.generate(&flux3_request);
    valid_png(&f, &flux3, 256);
    assert_eq!(
        flux3["outcome"]["effective_settings"]["optimizations"],
        json!({"accelerated_fp32_products":true})
    );
    let last = f.generate(&qwen_request);
    for result in [&first, &last] {
        assert_eq!(
            result["outcome"]["effective_settings"]["optimizations"],
            json!({})
        );
    }
    assert_eq!(valid_png(&f, &last, 256), original);
    assert_eq!(
        fs::symlink_metadata(f.socket()).unwrap().ino(),
        socket_inode
    );
    f.stop();
}

#[test]
fn live_inventory_uses_the_starters_cache_until_restart() {
    let f = Fixture::new();
    f.start();
    let state = || {
        let output = f
            .cli(&["model", "list", "--json"])
            .env("HF_HUB_CACHE", f.path("other"))
            .output()
            .unwrap();
        assert!(output.status.success());
        let reply: Value = serde_json::from_slice(&output.stdout).unwrap();
        pinned(&reply["reply"], MODEL, REVISION)["state"].clone()
    };
    assert_eq!(state(), "absent");
    let snapshot = f
        .path("hub/models--black-forest-labs--FLUX.2-klein-4B/snapshots")
        .join(REVISION);
    fs::create_dir_all(&snapshot).unwrap();
    assert_eq!(state(), "error");
    let inspect = ["model", "inspect", MODEL, "--revision", REVISION, "--json"];
    let missing = f.cli(&inspect).output().unwrap();
    assert!(!missing.status.success());
    let missing: Value = serde_json::from_slice(&missing.stdout).unwrap();
    assert_eq!(missing["code"], "integrity_failed");
    assert_eq!(missing["context"]["field"], "model_index.json");
    assert_eq!(
        missing["message"],
        "model_index.json: required file is missing"
    );
    fs::write(snapshot.join("model_index.json"), b"truncated").unwrap();
    assert_eq!(state(), "error");
    for extra in [None, Some("--rehash")] {
        let mut args = vec!["model", "inspect", MODEL, "--revision", REVISION, "--json"];
        args.extend(extra);
        let output = f.cli(&args).output().unwrap();
        assert!(!output.status.success());
        let error: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(error["code"], "integrity_failed");
        assert_eq!(error["context"]["field"], "model_index.json");
    }
    fs::remove_dir_all(snapshot).unwrap();
    assert_eq!(state(), "absent");
    f.stop();
}

#[test]
fn failing_cache_entry_does_not_break_list_or_capabilities() {
    let f = Fixture::new();
    let dir = f
        .path("hub/models--black-forest-labs--FLUX.2-klein-4B/snapshots")
        .join(REVISION);
    fs::create_dir_all(&dir).unwrap();
    let _socket = std::os::unix::net::UnixListener::bind(f.path("bad")).unwrap();
    fs::rename(f.path("bad"), dir.join("model_index.json")).unwrap();
    let check = |document: &Value| {
        assert_eq!(pinned(document, MODEL, REVISION)["state"], "error");
        assert_eq!(pinned(document, Z_MODEL, Z_REVISION)["state"], "absent");
        assert_eq!(document["models"].as_array().unwrap().len(), 4);
    };
    let list = || f.json(&["model", "list", "--json"], 0, "ipc-response");
    check(&list()["reply"]);
    f.start();
    check(&list()["reply"]);
    check(&f.json(&["capabilities", "--json"], 0, "capabilities"));
    f.stop();
}

#[test]
fn public_qwen_profile_exposes_license_and_accepts_only_the_fixed_count() {
    let f = Fixture::new();
    f.start();
    let b = &resut_model_store::QWEN_IMAGE;
    let caps = f.json(&["capabilities", "--json"], 0, "capabilities");
    let row = pinned(&caps, b.model, b.revision);
    let list = f.json(&["model", "list", "--json"], 0, "ipc-response");
    assert_eq!(
        row["license"],
        pinned(&list["reply"], b.model, b.revision)["license"]
    );
    for detail in [
        "Qwen Research License Agreement",
        "Research and evaluation use only",
        "/LICENSE",
    ] {
        assert!(row["license"].as_str().unwrap().contains(detail));
    }
    assert_eq!(row["width"], json!({"min":256,"max":2560,"multiple_of":32}));
    assert_eq!(row["height"], row["width"]);
    assert_eq!(row["max_image_area"], 4194304);
    assert_eq!(row["steps"], json!({"min":40,"max":40}));
    assert_eq!(row["max_prompt_tokens"], 8205);
    assert!(row.get("guidance").is_none());
    assert_eq!(row["precision"], json!(["bf16"]));
    assert_eq!(row["schedulers"], json!(["qwen_image_euler"]));
    assert_eq!(row["profiles"], json!(["reference"]));
    let path = f.path("fixed.json");
    let request = |width, height, parameters: Value, code| {
        let doc = json!({"request_revision":1,"task":"text_to_image","model":b.model,"revision":b.revision,"prompt":"","width":width,"height":height,"seed":"000000000000002a","profile":"reference","parameters":parameters});
        fs::write(&path, serde_json::to_vec(&doc).unwrap()).unwrap();
        refused(&f, &path, code)
    };
    for steps in [39, 41] {
        let err = request(256, 256, json!({"steps":steps}), ErrorCode::InvalidInput);
        assert_eq!(err["context"]["field"], "/parameters/steps");
        assert!(err["message"].as_str().unwrap().contains("40"));
    }
    let err = request(
        256,
        256,
        json!({"guidance":0}),
        ErrorCode::UnsupportedCapability,
    );
    assert_eq!(err["context"]["field"], "/parameters/guidance");
    for (w, h, field) in [
        (272, 256, "/width"),
        (1280, 720, "/height"),
        (2560, 1664, "/height"),
    ] {
        let err = request(w, h, json!({}), ErrorCode::InvalidInput);
        assert_eq!(err["context"]["field"], field);
        let reason = if w == 2560 {
            "4194304 pixels"
        } else {
            "256 to 2560 and divisible by 32"
        };
        assert!(err["message"].as_str().unwrap().contains(reason));
    }
    let missing = request(2048, 2048, json!({}), ErrorCode::Unavailable);
    assert_eq!(
        missing,
        request(2048, 2048, json!({"steps":40}), ErrorCode::Unavailable)
    );
    let snapshot = f
        .path("hub/models--Qwen--Qwen-Image-2.1/snapshots")
        .join(b.revision);
    fs::create_dir_all(snapshot).unwrap();
    let partial = request(1280, 736, json!({}), ErrorCode::IntegrityFailed);
    assert!(
        partial["message"]
            .as_str()
            .unwrap()
            .contains("required file is missing")
    );
    for detail in [
        "hf download Qwen/Qwen-Image-2.1 --revision d26bb61231c349cf6b7896fa83353113880e1ba3\n",
        "33,131,616,761",
        row["license"].as_str().unwrap(),
    ] {
        assert!(missing["message"].as_str().unwrap().contains(detail));
        assert!(partial["message"].as_str().unwrap().contains(detail));
    }
    f.stop();
}
