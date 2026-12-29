#![allow(unsafe_code)]

use std::{
    io,
    sync::atomic::{AtomicBool, Ordering},
};

use resut_contracts::{
    ErrorCode, ModelEvent, ModelOperationEvent, ModelOperationResult, ModelOutput, Revision1,
};
use resut_model_store::{Observer, Phase};

use crate::{error, write_json};

static CANCELLED: AtomicBool = AtomicBool::new(false);
static STREAM_STARTED: AtomicBool = AtomicBool::new(false);
static EVENTS: AtomicBool = AtomicBool::new(false);

extern "C" fn cancel(_: libc::c_int) {
    CANCELLED.store(true, Ordering::Relaxed);
}

pub fn run<T>(
    events: bool,
    operation: impl FnOnce() -> resut_daemon::client::Result<T>,
) -> resut_daemon::client::Result<T> {
    // The CLI runs one model command and exits. The handler performs only a
    // lock-free atomic store and owns no resources from the interrupted code.
    for signal in [libc::SIGINT, libc::SIGTERM] {
        let installed = unsafe {
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = cancel as *const () as libc::sighandler_t;
            action.sa_flags = libc::SA_RESTART;
            libc::sigemptyset(&mut action.sa_mask);
            libc::sigaction(signal, &action, std::ptr::null_mut())
        };
        if installed != 0 {
            return Err(Box::new(error(
                ErrorCode::ExecutionFailed,
                "could not install model cancellation handlers",
            )));
        }
    }
    EVENTS.store(events, Ordering::Relaxed);
    resut_model_store::observe(
        Observer {
            cancelled: &CANCELLED,
            report,
        },
        operation,
    )
}

pub fn started() -> bool {
    STREAM_STARTED.load(Ordering::Relaxed)
}

fn report(phase: Phase, file: &str, completed_bytes: u64, total_bytes: u64) {
    if !EVENTS.load(Ordering::Relaxed) {
        return;
    }
    if emit(ModelEvent::Progress {
        phase,
        file: file.into(),
        completed_bytes,
        total_bytes,
    })
    .is_ok()
    {
        STREAM_STARTED.store(true, Ordering::Relaxed);
    } else {
        CANCELLED.store(true, Ordering::Relaxed);
    }
}

pub fn finish(result: resut_daemon::client::Result<ModelOutput>) -> io::Result<()> {
    match result {
        Ok(result) => emit(ModelEvent::Result {
            result: ModelOperationResult::Succeeded {
                output: Box::new(result),
            },
        }),
        Err(error) if started() => emit(ModelEvent::Result {
            result: ModelOperationResult::Failed { error },
        }),
        Err(error) => write_json(&error),
    }
}

fn emit(event: ModelEvent) -> io::Result<()> {
    write_json(&ModelOperationEvent {
        event_revision: Revision1::V1,
        event,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_signals_request_cooperative_cancellation() {
        run(false, || {
            for signal in [libc::SIGINT, libc::SIGTERM] {
                // Both signals have a handler installed on this test process.
                assert_eq!(unsafe { libc::raise(signal) }, 0);
                assert!(CANCELLED.swap(false, Ordering::Relaxed));
            }
            Ok(())
        })
        .unwrap();
    }
}
