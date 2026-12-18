//! Bounded, job-local measurements at the model adapters' existing evaluation boundaries.
use std::time::{Duration, Instant};

use resut_contracts::*;

#[derive(Clone, Copy, Default)]
pub struct Collectors {
    pub telemetry: bool,
    #[cfg(feature = "profiling")]
    pub profiling: bool,
    #[cfg(feature = "diagnostics")]
    pub diagnostics: bool,
}

impl Collectors {
    pub fn enabled(self) -> bool {
        let enabled = self.telemetry;
        #[cfg(feature = "profiling")]
        let enabled = enabled || self.profiling;
        #[cfg(feature = "diagnostics")]
        let enabled = enabled || self.diagnostics;
        enabled
    }
}

pub struct Trace {
    pub collectors: Collectors,
    capacity: usize,
    events: Vec<Measurement>,
    dropped: usize,
    failures: usize,
}

impl Trace {
    pub fn new(collectors: Collectors, capacity: usize) -> Self {
        Self {
            collectors,
            capacity,
            events: Vec::new(),
            dropped: 0,
            failures: 0,
        }
    }

    pub fn push(&mut self, event: Measurement) {
        self.push_covering(event, 1);
    }

    fn push_covering(&mut self, event: Measurement, observations: usize) {
        if self.events.len() < self.capacity {
            self.events.push(event);
        } else {
            self.dropped += observations;
        }
    }

    pub fn timing(&mut self, metric: &str, stage: &str, source: &str, elapsed: Duration) {
        self.push(duration(metric, stage, source, elapsed));
    }

    pub fn instant(
        &mut self,
        metric: &str,
        stage: Option<&str>,
        source: &str,
        unit: Unit,
        value: f64,
    ) {
        self.push(instant(metric, stage, source, unit, value));
    }

    pub fn unavailable(
        &mut self,
        metric: &str,
        stage: Option<&str>,
        source: &str,
        unit: Unit,
        reason: &str,
    ) {
        self.push(unavailable(metric, stage, source, unit, reason));
    }

    pub fn failure(&mut self) {
        self.failures += 1;
    }

    pub fn finish(mut self) -> Vec<Measurement> {
        for (metric, value) in [
            ("collector_dropped_events", self.dropped),
            ("collector_failures", self.failures),
        ] {
            self.events.push(measurement(
                metric,
                None,
                "resut_observability",
                Unit::Count,
                Observation::Measured {
                    value: FiniteNumber::new(value as f64).unwrap(),
                    method: MeasurementMethod::Instant { clock: Clock::None },
                },
            ));
        }
        self.events
    }
}

fn measurement(
    metric: &str,
    stage: Option<&str>,
    source: &str,
    unit: Unit,
    observation: Observation,
) -> Measurement {
    let id = |value: &str| Identifier::new(value.into()).unwrap();
    Measurement {
        metric: id(metric),
        stage: stage.map(id),
        source: id(source),
        unit,
        observation,
    }
}

fn duration(metric: &str, stage: &str, source: &str, elapsed: Duration) -> Measurement {
    measurement(
        metric,
        Some(stage),
        source,
        Unit::Nanoseconds,
        Observation::Measured {
            value: FiniteNumber::new(elapsed.as_nanos() as f64).unwrap(),
            method: MeasurementMethod::Duration {
                clock: DurationClock::HostMonotonic,
            },
        },
    )
}

fn instant(metric: &str, stage: Option<&str>, source: &str, unit: Unit, value: f64) -> Measurement {
    measurement(
        metric,
        stage,
        source,
        unit,
        Observation::Measured {
            value: FiniteNumber::new(value).unwrap(),
            method: MeasurementMethod::Instant { clock: Clock::None },
        },
    )
}

pub fn unavailable(
    metric: &str,
    stage: Option<&str>,
    source: &str,
    unit: Unit,
    reason: &str,
) -> Measurement {
    measurement(
        metric,
        stage,
        source,
        unit,
        Observation::Unavailable {
            value: (),
            reason: Message::new(reason.into()).unwrap(),
        },
    )
}

pub struct PipelineTrace<'a> {
    trace: Option<&'a mut Trace>,
    stage_start: Option<Instant>,
    #[cfg(feature = "profiling")]
    operation_start: Option<Instant>,
    #[cfg(feature = "diagnostics")]
    step_summaries: Vec<StepSummary>,
}

impl<'a> PipelineTrace<'a> {
    pub fn new(trace: Option<&'a mut Trace>) -> Self {
        Self {
            trace,
            stage_start: None,
            #[cfg(feature = "profiling")]
            operation_start: None,
            #[cfg(feature = "diagnostics")]
            step_summaries: Vec::new(),
        }
    }

    pub fn start(&mut self) {
        self.stage_start = self
            .trace
            .as_ref()
            .filter(|t| t.collectors.telemetry)
            .map(|_| Instant::now());
        #[cfg(feature = "profiling")]
        {
            self.operation_start = self
                .trace
                .as_ref()
                .filter(|t| t.collectors.profiling)
                .map(|_| Instant::now());
        }
    }

    pub fn boundary(
        &mut self,
        operation: &'static str,
        step: Option<usize>,
        completed_stage: bool,
        #[cfg(feature = "diagnostics")] value: &mlx_rs::Array,
    ) {
        let Some(trace) = self.trace.as_deref_mut() else {
            return;
        };
        #[cfg(not(feature = "profiling"))]
        if !completed_stage {
            return;
        }
        let stage;
        let stage = match step {
            Some(step) => {
                stage = format!("{operation}_step_{:02}", step + 1);
                &stage
            }
            None => operation,
        };
        if completed_stage && let Some(start) = self.stage_start {
            trace.timing(
                "stage_duration_ns",
                stage,
                "resut_pipeline",
                start.elapsed(),
            );
        }
        #[cfg(feature = "profiling")]
        let operation_elapsed = self.operation_start.map(|start| start.elapsed());
        #[cfg(feature = "diagnostics")]
        if trace.collectors.diagnostics {
            if let Some(step) = step {
                record_step(
                    trace,
                    &mut self.step_summaries,
                    operation,
                    step + 1,
                    operation_elapsed,
                    TensorObservation::read(value),
                );
                return;
            }
            // The first post-loop boundary closes the remaining step ranges.
            for summary in self.step_summaries.drain(..) {
                summary.record(trace);
            }
        }
        #[cfg(feature = "profiling")]
        if let Some(elapsed) = operation_elapsed {
            trace.timing("operation_elapsed_ns", stage, "mlx_host_eval", elapsed);
        }
        #[cfg(feature = "diagnostics")]
        if trace.collectors.diagnostics {
            TensorObservation::read(value).record(trace, stage);
        }
    }

    pub fn after_checkpoint(&mut self, completed_stage: bool) {
        if completed_stage && self.stage_start.is_some() {
            self.stage_start = Some(Instant::now());
        }
        #[cfg(feature = "profiling")]
        if self.operation_start.is_some() {
            self.operation_start = Some(Instant::now());
        }
    }

    pub fn png(&mut self) {
        if let (Some(trace), Some(start)) = (self.trace.as_deref_mut(), self.stage_start) {
            trace.timing(
                "stage_duration_ns",
                "png",
                "resut_pipeline",
                start.elapsed(),
            );
        }
    }
}

#[cfg(feature = "diagnostics")]
use diagnostics::{StepSummary, TensorObservation, record_step};

#[cfg(feature = "diagnostics")]
mod diagnostics;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trace_bounds_events_and_reports_drops_and_failures() {
        let mut trace = Trace::new(Collectors::default(), 2);
        for _ in 0..10_000 {
            trace.timing(
                "stage_duration_ns",
                "png",
                "resut_pipeline",
                Duration::from_nanos(10),
            );
        }
        trace.failure();
        assert_eq!(trace.events.len(), 2);
        let events = trace.finish();
        assert_eq!(events.len(), 4);
        for (event, metric, expected) in [
            (&events[2], "collector_dropped_events", 9_998.),
            (&events[3], "collector_failures", 1.),
        ] {
            assert_eq!(event.metric.as_str(), metric);
            assert!(
                matches!(event.observation, Observation::Measured { value, .. } if value.get() == expected)
            );
        }
    }
}
