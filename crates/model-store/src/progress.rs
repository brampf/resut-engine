use std::{
    cell::RefCell,
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

use resut_contracts::ErrorCode;

use crate::{Failure, Result};

pub use resut_contracts::ModelOperationPhase as Phase;

/// A CLI operation owns this scope on its calling thread.
pub struct Observer {
    pub cancelled: &'static AtomicBool,
    pub report: fn(Phase, &str, u64, u64),
}

thread_local! {
    static OPERATION: RefCell<Option<Operation>> = const { RefCell::new(None) };
}

struct Operation {
    observer: Observer,
    last: Option<Instant>,
    file: Option<(Phase, String, u64, u64)>,
}

pub fn observe<T>(observer: Observer, run: impl FnOnce() -> T) -> T {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            OPERATION.with(|operation| operation.take());
        }
    }

    OPERATION.with(|operation| {
        assert!(operation.borrow().is_none());
        operation.replace(Some(Operation {
            observer,
            last: None,
            file: None,
        }));
    });
    let _reset = Reset;
    run()
}

pub(crate) fn check() -> Result<()> {
    OPERATION.with(|operation| {
        if operation
            .borrow()
            .as_ref()
            .is_some_and(|op| op.observer.cancelled.load(Ordering::Relaxed))
        {
            return Err(Failure::new(
                ErrorCode::Cancelled,
                "model operation cancelled",
            ));
        }
        Ok(())
    })
}

pub(crate) fn begin(phase: Phase, file: &str, total: u64) {
    OPERATION.with(|operation| {
        if let Some(op) = operation.borrow_mut().as_mut() {
            op.file = Some((phase, file.into(), 0, total));
        }
    });
    advance(0);
}

pub(crate) fn advance(bytes: u64) {
    OPERATION.with(|operation| {
        if let Some(op) = operation.borrow_mut().as_mut()
            && let Some((phase, file, completed, total)) = &mut op.file
        {
            *completed = completed.saturating_add(bytes).min(*total);
            if op
                .last
                .is_none_or(|last| last.elapsed() >= Duration::from_millis(200))
            {
                op.last = Some(Instant::now());
                (op.observer.report)(*phase, file, *completed, *total);
            }
        }
    });
}
