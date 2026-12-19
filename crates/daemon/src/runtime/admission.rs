use std::time::Duration;

use resut_contracts::*;
use serde::{Deserialize, Serialize};

#[cfg(feature = "telemetry")]
use crate::message;
use crate::{count, failure, id};

pub(super) const PRESSURE_POLL: Duration = Duration::from_millis(100);
pub(super) const PRESSURE_GRACE: Duration = Duration::from_secs(2);

#[derive(Clone, Copy)]
pub(super) struct MemoryLimits {
    pub budget: u64,
    retain: u64,
}

impl MemoryLimits {
    pub fn new(physical: u64, budget: u64, explicit: bool) -> Self {
        Self {
            budget,
            retain: if explicit { budget } else { physical / 2 },
        }
    }
}

pub(super) fn idle_resident(resident: ModelState, needed: bool) -> bool {
    resident == ModelState::Resident && !needed
}

// Use the last pressure reading when the grace period expires.
pub(super) fn recheck(
    pressure: Result<(), String>,
    remaining: Duration,
) -> Result<Option<Duration>, String> {
    match pressure {
        Ok(()) => Ok(None),
        Err(_) if !remaining.is_zero() => Ok(Some(remaining.min(PRESSURE_POLL))),
        Err(reason) => Err(reason),
    }
}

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
    #[serde(skip)]
    retained_bytes: u64,
}

impl MemoryPlan {
    pub fn new(
        requested: u64,
        other: u64,
        requested_is_resident: bool,
        activation: u64,
        cache: u64,
        limits: MemoryLimits,
        protected: u64,
    ) -> Result<Self, Box<StructuredError>> {
        let budget = limits.budget;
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
        } else if combined <= limits.retain {
            (Residency::RetainOther, other)
        } else if protected > 0 && solo + protected > limits.retain {
            let mut error = failure(
                ErrorCode::ResourceRefused,
                "resident conversions needed by queued jobs exceed the combined residency limit",
            );
            error.context.resource = Some(id("unified_memory"));
            error.context.limit = Some(count(limits.retain));
            return Err(Box::new(error));
        } else {
            (Residency::UnloadOther, protected)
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
            retained_bytes: retained,
        })
    }

    pub fn record_pressure_unload(&mut self, bytes: u64) {
        if bytes > 0 {
            self.resident_bytes -= bytes;
            self.retained_bytes -= bytes;
            self.residency = Residency::UnloadOther;
        }
    }

    #[cfg(feature = "telemetry")]
    pub fn measurements(self) -> impl Iterator<Item = Measurement> {
        [
            ("resident_weights_bytes", self.resident_bytes),
            ("activation_allowance_bytes", self.activation_bytes),
            ("estimated_peak_bytes", self.peak_bytes),
            ("estimated_headroom_bytes", self.headroom_bytes),
            ("retained_other_model_bytes", self.retained_bytes),
            ("unloaded_other_model_bytes", self.other_bytes - self.retained_bytes),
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

    fn limits(budget: u64) -> MemoryLimits {
        MemoryLimits::new(64, budget, true)
    }

    #[test]
    fn qhd_admission_counts_the_entire_solo_plan() {
        use super::super::backend::{CACHE_BYTES, Model};
        for (model, (weights, peak)) in Model::ALL.into_iter().zip([
            (14_078_577_094, 41_984_330_182),
            (20_252_118_470, 49_226_370_502),
        ]) {
            let profile = model.profile();
            for (width, height) in [(2560, 1440), (1440, 2560)] {
                let activation = profile.activation_bytes(width, height, DType::Bf16);
                let plan = |budget| {
                    MemoryPlan::new(
                        weights,
                        0,
                        false,
                        activation,
                        CACHE_BYTES,
                        limits(budget),
                        0,
                    )
                };
                assert_eq!(plan(48 << 30).unwrap().peak_bytes, peak);
                assert_eq!(plan(peak).unwrap().headroom_bytes, 0);
                assert_eq!(
                    plan(peak - 1).err().unwrap().code,
                    ErrorCode::ResourceRefused
                );
                for packed in [DType::U8, DType::U4] {
                    assert_eq!(
                        profile.activation_bytes(width, height, packed),
                        profile.fixed_activation_bytes + 36_864_000_000
                    );
                }
            }
        }
    }

    #[test]
    fn both_residents_are_charged_at_the_budget_boundary() {
        let keep = MemoryPlan::new(15, 20, false, 6, 1, limits(42), 20).unwrap();
        assert_eq!(keep.residency, Residency::RetainOther);
        assert_eq!(keep.resident_bytes, 35);
        assert_eq!(keep.peak_bytes, 42);
        assert_eq!(keep.headroom_bytes, 0);

        let unload = MemoryPlan::new(15, 20, false, 6, 1, limits(41), 0).unwrap();
        assert_eq!(unload.residency, Residency::UnloadOther);
        assert_eq!(unload.resident_bytes, 15);
        assert_eq!(unload.peak_bytes, 22);
        assert_eq!(unload.headroom_bytes, 19);

        let warm = MemoryPlan::new(15, 20, true, 6, 1, limits(41), 0).unwrap();
        assert_eq!(warm.residency, Residency::UnloadOther);
        assert_eq!(warm.peak_bytes, 36);

        let error = MemoryPlan::new(15, 20, false, 6, 1, limits(21), 0)
            .err()
            .unwrap();
        assert_eq!(error.code, ErrorCode::ResourceRefused);
        assert!(error.message.as_str().contains("would require 42 bytes"));
    }

    #[test]
    fn default_retention_leaves_headroom_without_lowering_solo_budget() {
        let default = MemoryLimits::new(64, 48, false);
        assert_eq!(
            MemoryPlan::new(15, 10, false, 6, 1, default, 0)
                .unwrap()
                .residency,
            Residency::RetainOther
        );
        assert_eq!(
            MemoryPlan::new(15, 20, false, 6, 1, default, 0)
                .unwrap()
                .residency,
            Residency::UnloadOther
        );
        assert_eq!(
            MemoryPlan::new(20, 0, false, 26, 1, default, 0)
                .unwrap()
                .peak_bytes,
            47
        );
        let refused = MemoryPlan::new(15, 20, false, 6, 1, default, 20)
            .err()
            .unwrap();
        assert_eq!(refused.code, ErrorCode::ResourceRefused);
        assert_eq!(refused.context.limit, Some(count(32)));

        let selective = MemoryPlan::new(15, 20, false, 6, 1, default, 9).unwrap();
        assert_eq!(selective.residency, Residency::UnloadOther);
        assert_eq!(selective.resident_bytes, 24);
        assert_eq!(selective.peak_bytes, 31);
    }

    #[test]
    fn pressure_recovery_preserves_needed_handles_and_requires_normal_pressure() {
        assert!(idle_resident(ModelState::Resident, false));
        assert!(!idle_resident(ModelState::Resident, true));
        assert!(!idle_resident(ModelState::Loading, false));
        assert!(!idle_resident(ModelState::Unloading, false));
        let elevated = || Err("level 2".into());
        assert_eq!(recheck(elevated(), PRESSURE_GRACE), Ok(Some(PRESSURE_POLL)));
        assert_eq!(recheck(Ok(()), PRESSURE_POLL), Ok(None));
        assert_eq!(recheck(elevated(), Duration::ZERO), Err("level 2".into()));

        let mut plan = MemoryPlan::new(15, 20, false, 6, 1, limits(42), 0).unwrap();
        plan.record_pressure_unload(plan.other_bytes);
        assert_eq!(plan.residency, Residency::UnloadOther);
        assert_eq!(plan.resident_bytes, 15);
        assert_eq!(plan.peak_bytes, 42);
    }

    #[test]
    fn existing_plan_records_decode() {
        let old =
            r#"{"resident_bytes":15,"activation_bytes":6,"peak_bytes":22,"headroom_bytes":0}"#;
        let plan: MemoryPlan = serde_json::from_str(old).unwrap();
        assert_eq!(plan.residency, Residency::NoOtherModel);
        assert_eq!(plan.other_bytes, 0);

        let switched = MemoryPlan::new(15, 20, false, 6, 1, limits(41), 0).unwrap();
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
