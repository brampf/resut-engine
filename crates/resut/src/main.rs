#![forbid(unsafe_code)]

mod live_cli;

use std::{
    env,
    io::{self, Write},
    path::{Path, PathBuf},
    process::ExitCode,
};

use resut_contracts::{
    AbsolutePath, Command, ErrorCode, ErrorContext, GitHash, Identifier, IpcResponse, Message,
    ModelId, Page, Positive, Reply, Revision1, StructuredError,
};

const USAGE: &str = "\
Usage:
  resut model list [--limit N] [--cursor CURSOR] [--store-root PATH] [--rehash] [--json]
  resut model inspect MODEL --revision SHA [--store-root PATH] [--rehash] [--json]
  resut model convert MODEL --revision SHA [--q8 | --q4] [--store-root PATH] [--json]
  resut model remove MODEL --revision SHA [--store-root PATH] [--json]
  resut model import MODEL --revision SHA --directory PATH [--store-root PATH] [--json]
";

fn main() -> ExitCode {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if args == ["--help"] || args == ["model", "--help"] {
        print!("{USAGE}{}", live_cli::help());
        return ExitCode::SUCCESS;
    }
    let machine = args.iter().any(|arg| arg == "--json");
    if args.first().is_none_or(|arg| arg != "model") {
        let mut streaming = false;
        match live_cli::run(&args, &mut streaming) {
            Ok(exit) => return ExitCode::from(exit),
            Err(error) => {
                if streaming {
                    eprintln!("{}", error.message.as_str());
                } else if let Err(write_error) = write_json(&error) {
                    eprintln!("write structured error: {write_error}");
                }
                return ExitCode::from(error.code.exit_code());
            }
        }
    }
    let result = parse(&args)
        .map_err(|message| Box::new(error(ErrorCode::InvalidInput, message)))
        .and_then(run_model);

    match result {
        Ok(response) => {
            let output = if machine {
                write_json(&response)
            } else {
                write_human(&response)
            };
            match output {
                Ok(()) => ExitCode::SUCCESS,
                Err(error) => {
                    eprintln!("write response: {error}");
                    ExitCode::from(ErrorCode::ExecutionFailed.exit_code())
                }
            }
        }
        Err(error) => {
            if machine {
                if let Err(write_error) = write_json(&error) {
                    eprintln!("write structured error: {write_error}");
                }
            } else {
                eprintln!("{}", error.message.as_str());
            }
            ExitCode::from(error.code.exit_code())
        }
    }
}

struct ModelOperation {
    command: Command,
    root: PathBuf,
    explicit_root: bool,
    rehash: bool,
    quantized: Option<resut_contracts::QuantizedBits>,
}

fn run_model(operation: ModelOperation) -> resut_daemon::client::Result<IpcResponse> {
    use resut_daemon::client;
    let ModelOperation {
        command,
        root,
        explicit_root,
        rehash,
        quantized,
    } = operation;
    let result = if matches!(
        command,
        Command::ModelList { .. } | Command::ModelInspect { .. }
    ) {
        if !rehash
            && !explicit_root
            && client::status()
                .is_ok_and(|status| status.state != resut_contracts::DaemonState::Stopped)
        {
            return client::operation(command);
        }
        match client::verification_cache_root() {
            Ok(cache) => resut_model_store::execute_cached(&root, command, &cache, rehash),
            Err(_) => resut_model_store::execute(&root, command),
        }
    } else {
        let _guard = client::model_mutation_guard()?;
        match command {
            Command::ModelConvert { model, revision } if let Some(bits) = quantized => {
                resut_daemon::runtime::convert_affine(&root, model, revision, bits)
            }
            command => resut_model_store::execute(&root, command),
        }
    };
    result.map_err(|failure| Box::new(failure.structured()))
}

fn error(code: ErrorCode, message: &'static str) -> StructuredError {
    StructuredError {
        error_revision: Revision1::V1,
        code,
        message: Message::new(message.into()).unwrap(),
        retryable: false,
        context: ErrorContext::default(),
    }
}

fn parse(args: &[std::ffi::OsString]) -> Result<ModelOperation, &'static str> {
    let mut args = args
        .iter()
        .map(|arg| arg.to_str().ok_or("arguments must be UTF-8"));
    if args.next().transpose()? != Some("model") {
        return Err("expected resut model; see resut --help");
    }
    let operation = args.next().transpose()?.ok_or("missing model operation")?;
    let model = if operation == "list" {
        None
    } else {
        let value = args.next().transpose()?.ok_or("missing model ID")?;
        Some(ModelId::new(value.into()).map_err(|_| "invalid model ID")?)
    };
    let mut revision = None;
    let mut directory = None;
    let mut store_root = None;
    let mut limit = None;
    let mut cursor = None;
    let mut json = false;
    let mut rehash = false;
    let mut quantized = None;
    while let Some(flag) = args.next().transpose()? {
        if flag == "--json" && !json {
            json = true;
            continue;
        }
        if flag == "--rehash" && !rehash && matches!(operation, "list" | "inspect") {
            rehash = true;
            continue;
        }
        if matches!(flag, "--q8" | "--q4") && quantized.is_none() && operation == "convert" {
            quantized = Some(match flag {
                "--q4" => resut_contracts::QuantizedBits::Int4,
                _ => resut_contracts::QuantizedBits::Int8,
            });
            continue;
        }
        let destination = match flag {
            "--revision" if model.is_some() => &mut revision,
            "--directory" if operation == "import" => &mut directory,
            "--store-root" => &mut store_root,
            "--limit" if operation == "list" => &mut limit,
            "--cursor" if operation == "list" => &mut cursor,
            _ => return Err("unknown, duplicate or misplaced option; see resut --help"),
        };
        if destination.is_some() {
            return Err("duplicate option");
        }
        *destination = Some(
            args.next()
                .transpose()?
                .filter(|value| !value.starts_with("--"))
                .ok_or("missing option value")?,
        );
    }

    let command = if let Some(model) = model {
        let revision = GitHash::new(revision.ok_or("missing --revision")?.into())
            .map_err(|_| "--revision must be a lowercase 40-digit Git hash")?;
        match operation {
            "inspect" => Command::ModelInspect { model, revision },
            "import" => Command::ModelImport {
                model,
                revision,
                directory: AbsolutePath::new(directory.ok_or("missing --directory")?.into())
                    .map_err(|_| "--directory must be an absolute path")?,
            },
            "convert" => Command::ModelConvert { model, revision },
            "remove" => Command::ModelRemove { model, revision },
            _ => return Err("unknown model operation; see resut --help"),
        }
    } else {
        let number = limit
            .unwrap_or("25")
            .parse()
            .map_err(|_| "--limit must be an integer from 1 to 100")?;
        Command::ModelList {
            page: Page {
                limit: Positive::new(number)
                    .map_err(|_| "--limit must be an integer from 1 to 100")?,
                cursor: cursor
                    .map(|value| Identifier::new(value.into()).map_err(|_| "invalid --cursor"))
                    .transpose()?,
            },
        }
    };
    let explicit_root = store_root.is_some();
    let root = match store_root {
        Some(path) => PathBuf::from(path),
        None if env::var_os("RESUT_MODEL_STORE_ROOT").is_some() => {
            PathBuf::from(env::var_os("RESUT_MODEL_STORE_ROOT").unwrap())
        }
        None if env::var_os("RESUT_DATA_ROOT").is_some() => {
            PathBuf::from(env::var_os("RESUT_DATA_ROOT").unwrap())
        }
        None => {
            let home = env::var_os("HOME")
                .filter(|home| Path::new(home).is_absolute())
                .ok_or("HOME must be an absolute path; supply --store-root to override")?;
            resut_model_store::default_root(Path::new(&home))
        }
    };
    Ok(ModelOperation {
        command,
        root,
        explicit_root,
        rehash,
        quantized,
    })
}

fn write_json(document: &impl serde::Serialize) -> io::Result<()> {
    let bytes = serde_json::to_vec(document)?;
    if bytes.len() > resut_contracts::framing::RESPONSE_BYTES as usize {
        return Err(io::Error::other("model reply exceeds the 1 MiB limit"));
    }
    let mut stdout = io::stdout().lock();
    stdout.write_all(&bytes)?;
    stdout.write_all(b"\n")
}

fn write_human(response: &IpcResponse) -> io::Result<()> {
    let mut stdout = io::stdout().lock();
    let mut show_model = |model: &resut_contracts::ModelSummary| {
        let state = match model.state {
            resut_contracts::ModelState::Absent if model.store_bytes.get() > 0 => "imported",
            resut_contracts::ModelState::Absent => "absent",
            resut_contracts::ModelState::Available => "available",
            resut_contracts::ModelState::Loading => "loading",
            resut_contracts::ModelState::Resident => "resident",
            resut_contracts::ModelState::Unloading => "unloading",
            resut_contracts::ModelState::Error => "error",
        };
        writeln!(
            stdout,
            "{} @ {}  {state}  {} bytes in store",
            model.model.as_str(),
            model.revision.as_str(),
            model.store_bytes.get()
        )
    };
    match &response.reply {
        Reply::Models {
            models,
            next_cursor,
        } => {
            for model in models {
                show_model(model)?;
            }
            if let Some(cursor) = next_cursor {
                writeln!(stdout, "Next page --cursor {}", cursor.as_str())?;
            }
        }
        Reply::Model { model, manifest } => {
            show_model(model)?;
            if let Some(manifest) = manifest {
                writeln!(stdout, "License {}", manifest.license.as_str())?;
                for file in manifest.files.iter().chain(
                    manifest
                        .conversion
                        .iter()
                        .flat_map(|conversion| &conversion.files),
                ) {
                    writeln!(
                        stdout,
                        "{}  {} bytes  {}",
                        file.path.as_str(),
                        file.size_bytes.get(),
                        file.sha256.as_str()
                    )?;
                }
            }
        }
        _ => unreachable!("offline model reply"),
    }
    Ok(())
}
