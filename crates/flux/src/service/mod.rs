//! Typed adapter from the shared job contracts to the pinned FLUX pipeline.
mod admission;
mod inference;
// The system zlib ABI is isolated to the PNG encoder.
#[allow(unsafe_code)]
mod png;

pub use crate::Result;
pub use admission::{MemoryPlan, effective, model};
pub use inference::{Image, Inference, clear_cache, configure};

use resut_contracts::*;

fn id(value: &str) -> Identifier {
    Identifier::new(value.into()).expect("valid FLUX identifier")
}

fn count(value: u64) -> Count {
    Count::new(value).expect("FLUX count fits the wire range")
}

fn positive(value: u64) -> Positive {
    Positive::new(value).expect("positive FLUX limit")
}

fn message(value: &str) -> Message {
    Message::new(value.into()).expect("valid FLUX message")
}

fn failure(code: ErrorCode, text: &str) -> StructuredError {
    StructuredError {
        error_revision: Revision1::V1,
        code,
        message: message(text),
        retryable: false,
        context: ErrorContext::default(),
    }
}
