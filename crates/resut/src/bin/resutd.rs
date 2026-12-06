use std::process::ExitCode;

fn main() -> ExitCode {
    if std::env::args_os().nth(1).as_deref() != Some(std::ffi::OsStr::new("--serve-local")) {
        eprintln!("Start the Engine with resut start.");
        return ExitCode::FAILURE;
    }
    match resut_daemon::runtime::serve() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("resutd: {error}");
            ExitCode::FAILURE
        }
    }
}
