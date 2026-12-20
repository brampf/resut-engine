#![deny(unsafe_code)]

mod live_cli;
mod model_events;

use std::{
    env,
    io::{self, Write},
    path::{Path, PathBuf},
    process::ExitCode,
};

use resut_contracts::{
    AbsolutePath, Command, DType, DownloadPlan, DownloadResult, ErrorCode, ErrorContext, GitHash,
    Identifier, IpcResponse, Message, ModelId, ModelOutput, Page, Positive, QuantizedBits, Reply,
    Revision1, StructuredError,
};
use resut_model_store::{Acquisition, Failure, Removal};

const USAGE: &str = "\
Usage:
  resut model list [--limit N] [--cursor CURSOR] [--rehash]
  resut model inspect MODEL --revision SHA [--rehash]
  resut model download SOURCE [--plan | --offline] [--precision bf16|u8|u4]...
  resut model convert MODEL --revision SHA [--q8 | --q4 | --precision PRECISION]
  resut model remove MODEL --revision SHA [--precision PRECISION | --originals | --partial]
  resut model import MODEL --revision SHA --directory PATH
  Model commands accept [--store-root PATH] [--json | --events jsonl].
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
    let events = args.iter().any(|arg| arg == "--events");
    let result = parse(&args)
        .map_err(|message| Box::new(error(ErrorCode::InvalidInput, message)))
        .and_then(|operation| model_events::run(events, || run_model(operation, events)));

    let code = result
        .as_ref()
        .map_or_else(|error| error.code.exit_code(), |_| 0);
    let output = if events {
        model_events::finish(result)
    } else {
        match result {
            Ok(output) if machine => write_json(&output),
            Ok(ModelOutput::Model(response)) => write_human(&response),
            Ok(ModelOutput::Plan(plan)) => write_plan(&plan),
            Ok(ModelOutput::Downloaded(result)) => {
                write_plan(&result.download).and_then(|()| write_human(&result.response))
            }
            Err(error) if machine => write_json(&error),
            Err(error) => {
                eprintln!("{}", error.message.as_str());
                Ok(())
            }
        }
    };
    if let Err(error) = output {
        eprintln!("write response: {error}");
        return ExitCode::from(ErrorCode::ExecutionFailed.exit_code());
    }
    ExitCode::from(code)
}

struct ModelOperation {
    action: ModelAction,
    root: PathBuf,
    explicit_root: bool,
    rehash: bool,
}

enum ModelAction {
    Existing {
        command: Box<Command>,
        precision: DType,
        removal: Removal,
    },
    Download {
        source: String,
        plan: bool,
        offline: bool,
        precisions: Vec<DType>,
    },
}

fn convert(
    root: &Path,
    model: ModelId,
    revision: GitHash,
    precision: DType,
) -> Result<IpcResponse, Failure> {
    let bits = match precision {
        DType::U8 => QuantizedBits::Int8,
        DType::U4 => QuantizedBits::Int4,
        DType::Bf16 => {
            return resut_model_store::execute(root, Command::ModelConvert { model, revision });
        }
        _ => unreachable!("CLI precision"),
    };
    resut_daemon::runtime::convert_affine(root, model, revision, bits)
}

fn run_model(operation: ModelOperation, events: bool) -> resut_daemon::client::Result<ModelOutput> {
    use resut_daemon::client;
    let ModelOperation {
        action,
        root,
        explicit_root,
        rehash,
    } = operation;
    let failure = |failure: Failure| Box::new(failure.structured());
    let (command, precision, removal) = match action {
        ModelAction::Existing {
            command,
            precision,
            removal,
        } => (*command, precision, removal),
        ModelAction::Download {
            source,
            plan,
            offline,
            precisions,
        } => {
            let acquisition = Acquisition::parse(&source, precisions).map_err(failure)?;
            if plan {
                return acquisition
                    .plan(&root)
                    .map(ModelOutput::Plan)
                    .map_err(failure);
            }
            let download = acquisition.acquire(&root, offline).map_err(failure)?;
            let _guard = if download.precisions.iter().any(|p| *p != DType::Bf16)
                || download.conversion_bytes_needed > 0
            {
                Some(client::model_mutation_guard()?)
            } else {
                None
            };
            let mut responses = download.precisions.iter().map(|&precision| {
                if precision == DType::Bf16
                    && (download.conversion_bytes_needed == 0
                        || download.cache_bytes > 0
                        || download.original_bytes_needed > 0)
                {
                    let response = resut_model_store::execute(
                        &root,
                        Command::ModelInspect {
                            model: download.model.clone(),
                            revision: download.revision.clone(),
                        },
                    )
                    .map_err(failure)?;
                    if let Reply::Model { model, .. } = &response.reply
                        && model.installed_precisions.iter().flatten().any(|row| row.precision == precision)
                    {
                        return Ok(response);
                    }
                    return Err(Box::new(error(
                        ErrorCode::Unavailable,
                        "The verified BF16 source disappeared. Check the pinned snapshot in the shared Hugging Face cache.",
                    )));
                }
                convert(
                    &root,
                    download.model.clone(),
                    download.revision.clone(),
                    precision,
                )
                .map_err(failure)
            });
            let first = responses.next().expect("at least one precision")?;
            let response = responses.try_fold(first, |_, response| response)?;
            return Ok(ModelOutput::Downloaded(DownloadResult {
                download,
                response,
            }));
        }
    };
    let result = if matches!(
        command,
        Command::ModelList { .. } | Command::ModelInspect { .. }
    ) {
        if !events
            && !rehash
            && !explicit_root
            && client::status()
                .is_ok_and(|status| status.state != resut_contracts::DaemonState::Stopped)
        {
            return client::operation(command).map(ModelOutput::Model);
        }
        match client::verification_cache_root() {
            Ok(cache) => resut_model_store::execute_cached(&root, command, &cache, rehash),
            Err(_) => resut_model_store::execute(&root, command),
        }
    } else {
        let selected = match (&command, removal) {
            (Command::ModelConvert { model, revision }, _)
            | (Command::ModelRemove { model, revision }, Removal::Precision(_)) => {
                resut_model_store::lookup(model.as_str(), revision.as_str())
            }
            _ => None,
        };
        if let Some(bundle) = selected {
            bundle.require_precision(precision).map_err(failure)?;
        }
        let _guard = client::model_mutation_guard()?;
        match command {
            Command::ModelConvert { model, revision } => convert(&root, model, revision, precision),
            Command::ModelRemove { .. } => resut_model_store::remove(&root, command, removal),
            command => resut_model_store::execute(&root, command),
        }
    };
    result.map(ModelOutput::Model).map_err(failure)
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
    let source = if operation == "list" {
        None
    } else {
        Some(args.next().transpose()?.ok_or("missing model or source")?)
    };
    let mut revision = None;
    let mut directory = None;
    let mut store_root = None;
    let mut limit = None;
    let mut cursor = None;
    let mut json = false;
    let mut rehash = false;
    let mut precisions = Vec::new();
    let mut removal = Removal::All;
    let mut plan = false;
    let mut offline = false;
    let mut events = false;
    while let Some(flag) = args.next().transpose()? {
        if flag == "--json" && !json {
            json = true;
            continue;
        }
        if flag == "--rehash" && !rehash && matches!(operation, "list" | "inspect") {
            rehash = true;
            continue;
        }
        if flag == "--events" && !events {
            if args.next().transpose()? != Some("jsonl") {
                return Err("--events requires jsonl");
            }
            events = true;
            continue;
        }
        if flag == "--plan" && operation == "download" && !plan {
            plan = true;
            continue;
        }
        if flag == "--offline" && operation == "download" && !offline {
            offline = true;
            continue;
        }
        if matches!(flag, "--originals" | "--partial")
            && operation == "remove"
            && matches!(removal, Removal::All)
            && precisions.is_empty()
        {
            removal = if flag == "--originals" {
                Removal::Originals
            } else {
                Removal::Partial
            };
            continue;
        }
        if (flag == "--precision" && matches!(operation, "download" | "convert" | "remove"))
            || (matches!(flag, "--q8" | "--q4") && operation == "convert")
        {
            let value = if flag == "--precision" {
                args.next().transpose()?.ok_or("missing precision")?
            } else {
                &flag[2..]
            };
            let precision = match value {
                "bf16" => DType::Bf16,
                "u8" | "q8" | "8-bit" => DType::U8,
                "u4" | "q4" | "4-bit" => DType::U4,
                _ => return Err("precision must be bf16, u8 or u4"),
            };
            if precisions.contains(&precision)
                || (operation != "download" && !precisions.is_empty())
                || !matches!(removal, Removal::All)
            {
                return Err("duplicate or conflicting precision or removal");
            }
            precisions.push(precision);
            continue;
        }
        let destination = match flag {
            "--revision" if source.is_some() && operation != "download" => &mut revision,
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

    if json && events {
        return Err("--json and --events are mutually exclusive");
    }
    if plan && offline {
        return Err("--plan and --offline are mutually exclusive");
    }
    let action = if operation == "download" {
        if precisions.is_empty() {
            precisions.push(DType::Bf16);
        }
        ModelAction::Download {
            source: source.expect("required source").into(),
            plan,
            offline,
            precisions,
        }
    } else {
        let command = if let Some(model) = source {
            let model = ModelId::new(model.into()).map_err(|_| "invalid model ID")?;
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
        if operation == "remove"
            && let Some(&precision) = precisions.first()
        {
            removal = Removal::Precision(precision);
        }
        ModelAction::Existing {
            command: Box::new(command),
            precision: precisions.first().copied().unwrap_or(DType::Bf16),
            removal,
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
        action,
        root,
        explicit_root,
        rehash,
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
        )?;
        if let Some(license) = &model.license {
            writeln!(stdout, "  License {}", license.as_str())?;
        }
        if let Some(bytes) = model.cache_bytes.filter(|bytes| bytes.get() > 0) {
            writeln!(
                stdout,
                "  {} bytes belong to the shared Hugging Face cache. Engine removal leaves these files intact.",
                bytes.get()
            )?;
        }
        for variant in model.installed_precisions.iter().flatten() {
            if variant.source == Some(resut_contracts::ModelSource::HuggingFaceCache) {
                writeln!(
                    stdout,
                    "  {:?}  {:?}  Hugging Face cache",
                    variant.precision, variant.state
                )?;
                continue;
            }
            writeln!(
                stdout,
                "  {:?}  {:?}  {} bytes",
                variant.precision,
                variant.state,
                variant.store_bytes.get()
            )?;
        }
        if let (Some(originals), Some(partial)) = (model.original_bytes, model.partial_bytes) {
            writeln!(
                stdout,
                "  {} original bytes, {} partial bytes",
                originals.get(),
                partial.get()
            )?;
        }
        Ok::<(), io::Error>(())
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
                if model.license.is_none() {
                    writeln!(stdout, "License {}", manifest.license.as_str())?;
                }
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

fn write_plan(plan: &DownloadPlan) -> io::Result<()> {
    let mut stdout = io::stdout().lock();
    writeln!(
        stdout,
        "{} @ {} ({})",
        plan.model.as_str(),
        plan.revision.as_str(),
        plan.license
    )?;
    if plan.revision_defaulted {
        writeln!(stdout, "Using the pinned revision for the repository link.")?;
    }
    for file in &plan.files {
        writeln!(
            stdout,
            "{}  {} bytes  {}",
            file.file,
            file.size_bytes,
            file.sha256.as_str()
        )?;
    }
    writeln!(
        stdout,
        "{} bytes to transfer, {} bytes from the Hugging Face cache, {} bytes staged",
        plan.transfer_bytes, plan.cache_bytes, plan.staged_bytes,
    )?;
    writeln!(
        stdout,
        "{} bytes estimated for new conversions, {} bytes needed free, {} bytes free",
        plan.conversion_bytes_needed, plan.required_free_bytes, plan.free_bytes,
    )
}
