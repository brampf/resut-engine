mod catalog;
mod files;
mod tools;

use std::{
    io::{self, BufRead, Write},
    path::Path,
    process::ExitCode,
    time::{Duration, Instant},
};

use resut_contracts::Identifier;
use serde_json::{Value, json};

use catalog::{Fault, Kind, MAX_DATA_BYTES, Root, Roots};

const PROTOCOL: &str = "2025-11-25";
const MAX_REQUEST: usize = 64 * 1024;

#[derive(Default, PartialEq)]
enum Phase {
    #[default]
    New,
    Initializing,
    Ready,
}

struct ToolRate {
    window: Instant,
    calls: u16,
}

impl ToolRate {
    const LIMIT: u16 = 128;

    fn allow(&mut self, now: Instant) -> bool {
        if now.duration_since(self.window) >= Duration::from_secs(1) {
            self.window = now;
            self.calls = 0;
        }
        if self.calls == Self::LIMIT {
            return false;
        }
        self.calls += 1;
        true
    }
}

fn error(id: &Value, code: i32, message: &str) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}})
}

fn tool_result(result: Result<Value, Fault>) -> Value {
    let result = result.and_then(|data| {
        if data.to_string().len() > MAX_DATA_BYTES {
            Err(Fault::new("limit_exceeded"))
        } else {
            Ok(data)
        }
    });
    let (data, failed) = match result {
        Ok(data) => (data, false),
        Err(fault) => (fault.value(), true),
    };
    json!({
        "content": [{"type": "text", "text": data.to_string()}],
        "structuredContent": data,
        "isError": failed
    })
}

fn dispatch(roots: &Roots, phase: &mut Phase, rate: &mut ToolRate, bytes: &[u8]) -> Option<Value> {
    let message: Value = match resut_contracts::json::decode_object(bytes) {
        Ok(message) => message,
        Err(_) => {
            let code = if serde_json::from_slice::<Value>(bytes).is_ok() {
                -32600
            } else {
                -32700
            };
            return Some(error(
                &Value::Null,
                code,
                if code == -32700 {
                    "Parse error"
                } else {
                    "Invalid request"
                },
            ));
        }
    };
    let id = message.get("id").filter(|id| {
        id.as_str().is_some_and(|value| value.len() <= 128) || id.is_i64() || id.is_u64()
    });
    let Some(method) = message["method"]
        .as_str()
        .filter(|_| message["jsonrpc"] == "2.0")
    else {
        return Some(error(id.unwrap_or(&Value::Null), -32600, "Invalid request"));
    };
    let params = message.get("params");
    let Some(id) = id else {
        if message.get("id").is_some() {
            return Some(error(&Value::Null, -32600, "Invalid request ID"));
        }
        if method == "notifications/initialized" && *phase == Phase::Initializing {
            *phase = Phase::Ready;
        }
        return None;
    };
    let invalid_params = || error(id, -32602, "Invalid params");
    if params.is_some_and(|value| !value.is_object()) {
        return Some(invalid_params());
    }
    let result = match method {
        "ping" => json!({}),
        "initialize" if *phase == Phase::New => {
            if !params.is_some_and(|params| {
                params["protocolVersion"].is_string()
                    && params["capabilities"].is_object()
                    && params["clientInfo"]["name"].is_string()
                    && params["clientInfo"]["version"].is_string()
            }) {
                return Some(invalid_params());
            }
            // Offer the one supported revision even if the client requested another.
            *phase = Phase::Initializing;
            json!({
                "protocolVersion": PROTOCOL,
                "capabilities": {"tools": {"listChanged": false}},
                "serverInfo": {"name": "resut-mcp", "version": env!("CARGO_PKG_VERSION")}
            })
        }
        _ if *phase != Phase::Ready => return Some(error(id, -32002, "Server not initialized")),
        "tools/list" => {
            if params.is_some_and(|params| params.get("cursor").is_some()) {
                return Some(invalid_params());
            }
            tools::list()
        }
        "tools/call" => {
            let Some(name) = params.and_then(|params| params["name"].as_str()) else {
                return Some(invalid_params());
            };
            let arguments = params.and_then(|params| params.get("arguments"));
            if arguments.is_some_and(|arguments| !arguments.is_object()) {
                return Some(invalid_params());
            }
            if !tools::known(name) {
                return Some(error(id, -32602, "Unknown tool"));
            }
            if !rate.allow(Instant::now()) {
                return Some(error(id, -32000, "Tool rate limit exceeded"));
            }
            tool_result(tools::call(roots, name, arguments))
        }
        _ => return Some(error(id, -32601, "Method not found")),
    };
    Some(json!({"jsonrpc": "2.0", "id": id, "result": result}))
}

fn serve(roots: &Roots, mut input: impl BufRead, mut output: impl Write) -> io::Result<()> {
    let mut phase = Phase::default();
    let mut rate = ToolRate {
        window: Instant::now(),
        calls: 0,
    };
    let mut request = Vec::new();
    let mut oversized = false;
    loop {
        let available = input.fill_buf()?;
        if available.is_empty() {
            return Ok(());
        }
        let newline = available.iter().position(|byte| *byte == b'\n');
        let size = newline.map_or(available.len(), |index| index + 1);
        if !oversized {
            if request.len() + size <= MAX_REQUEST {
                request.extend_from_slice(&available[..size]);
            } else {
                oversized = true;
            }
        }
        input.consume(size);
        if newline.is_none() {
            continue;
        }
        let reply = if oversized {
            Some(error(&Value::Null, -32600, "Message size limit exceeded"))
        } else {
            dispatch(roots, &mut phase, &mut rate, &request)
        };
        request.clear();
        oversized = false;
        if let Some(reply) = reply {
            serde_json::to_writer(&mut output, &reply)?;
            output.write_all(b"\n")?;
            output.flush()?;
        }
    }
}

const USAGE: &str = "Usage: resut-mcp [--engine-root ID ABSOLUTE_DIR | --bundle-root ID ABSOLUTE_DIR | --bundle ID ABSOLUTE_DIR]...";

fn configure(args: &[String]) -> Result<Roots, &'static str> {
    let mut roots = Roots::new();
    let (triples, remainder) = args.as_chunks::<3>();
    if !remainder.is_empty() || args.is_empty() || args.len() > 96 {
        return Err("Supply 1 to 32 evidence roots.");
    }
    for args in triples {
        let kind = match args[0].as_str() {
            "--engine-root" => Kind::Engine,
            "--bundle-root" => Kind::BundleRoot,
            "--bundle" => Kind::Bundle,
            _ => return Err("Unknown root option."),
        };
        let alias = &args[1];
        if Identifier::new(alias.clone()).is_err() || roots.contains_key(alias) {
            return Err("Root IDs must be unique identifiers.");
        }
        let directory =
            files::root(Path::new(&args[2])).map_err(|_| "Cannot authorize evidence root.")?;
        roots.insert(alias.clone(), Root { kind, directory });
    }
    Ok(roots)
}

fn main() -> ExitCode {
    let Some(args) = std::env::args_os()
        .skip(1)
        .map(|arg| arg.into_string().ok())
        .collect::<Option<Vec<_>>>()
    else {
        eprintln!("resut-mcp requires UTF-8 arguments.");
        return ExitCode::from(2);
    };
    if args == ["--help"] {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let roots = match configure(&args) {
        Ok(roots) => roots,
        Err(error) => {
            eprintln!("{error}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    match serve(&roots, io::stdin().lock(), io::stdout().lock()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) if error.kind() == io::ErrorKind::BrokenPipe => ExitCode::SUCCESS,
        Err(_) => {
            eprintln!("resut-mcp could not complete stdio I/O.");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_budget_resets_after_a_second() {
        let start = Instant::now();
        let mut rate = ToolRate {
            window: start,
            calls: 0,
        };
        for _ in 0..ToolRate::LIMIT {
            assert!(rate.allow(start));
        }
        assert!(!rate.allow(start + Duration::from_millis(999)));
        assert!(rate.allow(start + Duration::from_secs(1)));
    }
}
