//! CPU inputs for the pinned FLUX 3 Image Klein distilled profile.
#![forbid(unsafe_code)]

mod inputs;
mod noise;

pub use inputs::{
    ConditioningInput, Geometry, PACKED_FEATURES, PromptTokenizer, STEPS, Schedule, TEXT_LIMIT,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
