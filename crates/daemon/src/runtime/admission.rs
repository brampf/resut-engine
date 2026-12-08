use resut_contracts::*;
use serde::{Deserialize, Serialize};

#[cfg(feature = "telemetry")]
use crate::message;
use crate::{count, failure, id};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Residency {
    #[default]
    NoOtherModel,
    RetainOther,
    UnloadOther,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct MemoryPlan {
    resident_bytes: u64,
    activation_bytes: u64,
    peak_bytes: u64,
    headroom_bytes: u64,
    // The dispatch decision lives in an additive job index column.
    #[serde(skip)]
    pub residency: Residency,
    #[serde(skip)]
    pub other_bytes: u64,
}

impl MemoryPlan {
    pub fn new(
        requested: u64,
        other: u64,
        requested_is_resident: bool,
        activation: u64,
        cache: u64,
        budget: u64,
    ) -> Result<Self, Box<StructuredError>> {
        let solo = requested + activation + cache;
        let combined = solo + other;
        if solo > budget {
            let mut error = failure(
                ErrorCode::ResourceRefused,
                &format!(
                    "estimated peak {solo} bytes with requested model alone (resident weights {requested}, activations {activation}, allocator cache {cache}) exceeds budget {budget}; retaining the other model would require {combined} bytes (additional resident weights {other}); reduce image size or review the daemon memory budget"
                ),
            );
            error.context.resource = Some(id("unified_memory"));
            error.context.limit = Some(count(budget));
            return Err(Box::new(error));
        }
        let (residency, retained) = if other == 0 {
            (Residency::NoOtherModel, 0)
        } else if combined <= budget {
            (Residency::RetainOther, other)
        } else {
            (Residency::UnloadOther, 0)
        };
        // A switch's peak also spans the original residency before unloading.
        let starting_weights = other + if requested_is_resident { requested } else { 0 };
        let peak_bytes = (solo + retained).max(starting_weights + cache);
        Ok(Self {
            resident_bytes: requested + retained,
            activation_bytes: activation,
            peak_bytes,
            headroom_bytes: budget - peak_bytes,
            residency,
            other_bytes: other,
        })
    }

    #[cfg(feature = "telemetry")]
    pub fn measurements(self) -> impl Iterator<Item = Measurement> {
        let retained = self.residency == Residency::RetainOther;
        [
            ("resident_weights_bytes", self.resident_bytes),
            ("activation_allowance_bytes", self.activation_bytes),
            ("estimated_peak_bytes", self.peak_bytes),
            ("estimated_headroom_bytes", self.headroom_bytes),
            ("retained_other_model_bytes", if retained { self.other_bytes } else { 0 }),
            ("unloaded_other_model_bytes", if self.residency == Residency::UnloadOther { self.other_bytes } else { 0 }),
        ]
        .into_iter()
        .map(|(metric, value)| Measurement {
            metric: id(metric),
            source: id("admission_plan"),
            unit: Unit::Bytes,
            stage: None,
            observation: Observation::Estimated {
                value: FiniteNumber::new(value as f64).unwrap(),
                method: MeasurementMethod::HighWater { clock: Clock::None },
                reason: message("full converted resident weights, shape-dependent workspace and bounded allocator cache"),
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_residents_are_charged_at_the_budget_boundary() {
        let keep = MemoryPlan::new(15, 20, false, 6, 1, 42).unwrap();
        assert_eq!(keep.residency, Residency::RetainOther);
        assert_eq!(keep.resident_bytes, 35);
        assert_eq!(keep.peak_bytes, 42);
        assert_eq!(keep.headroom_bytes, 0);

        let unload = MemoryPlan::new(15, 20, false, 6, 1, 41).unwrap();
        assert_eq!(unload.residency, Residency::UnloadOther);
        assert_eq!(unload.resident_bytes, 15);
        assert_eq!(unload.peak_bytes, 22);
        assert_eq!(unload.headroom_bytes, 19);

        let warm = MemoryPlan::new(15, 20, true, 6, 1, 41).unwrap();
        assert_eq!(warm.residency, Residency::UnloadOther);
        assert_eq!(warm.peak_bytes, 36);

        let error = MemoryPlan::new(15, 20, false, 6, 1, 21).err().unwrap();
        assert_eq!(error.code, ErrorCode::ResourceRefused);
        assert!(error.message.as_str().contains("would require 42 bytes"));
    }

    #[test]
    fn existing_plan_records_decode() {
        let old =
            r#"{"resident_bytes":15,"activation_bytes":6,"peak_bytes":22,"headroom_bytes":0}"#;
        let plan: MemoryPlan = serde_json::from_str(old).unwrap();
        assert_eq!(plan.residency, Residency::NoOtherModel);
        assert_eq!(plan.other_bytes, 0);

        let switched = MemoryPlan::new(15, 20, false, 6, 1, 41).unwrap();
        let encoded = serde_json::to_value(switched).unwrap();
        assert_eq!(
            encoded,
            serde_json::json!({
                "resident_bytes": 15,
                "activation_bytes": 6,
                "peak_bytes": 22,
                "headroom_bytes": 19,
            })
        );
    }
}
