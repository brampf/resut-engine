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
        if self.events.len() < self.capacity {
            self.events.push(event);
        } else {
            self.dropped += 1;
        }
    }

    pub fn timing(&mut self, metric: &str, stage: &str, source: &str, elapsed: Duration) {
        self.push(measurement(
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
        ));
    }

    pub fn instant(
        &mut self,
        metric: &str,
        stage: Option<&str>,
        source: &str,
        unit: Unit,
        value: f64,
    ) {
        self.push(measurement(
            metric,
            stage,
            source,
            unit,
            Observation::Measured {
                value: FiniteNumber::new(value).unwrap(),
                method: MeasurementMethod::Instant { clock: Clock::None },
            },
        ));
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
}

impl<'a> PipelineTrace<'a> {
    pub fn new(trace: Option<&'a mut Trace>) -> Self {
        Self {
            trace,
            stage_start: None,
            #[cfg(feature = "profiling")]
            operation_start: None,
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
        operation: &str,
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
        if let Some(start) = self.operation_start {
            trace.timing(
                "operation_elapsed_ns",
                stage,
                "mlx_host_eval",
                start.elapsed(),
            );
        }
        #[cfg(feature = "diagnostics")]
        if trace.collectors.diagnostics {
            diagnostics(trace, stage, value);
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
fn diagnostics(trace: &mut Trace, stage: &str, value: &mlx_rs::Array) {
    use mlx_rs::Dtype;
    const SOURCE: &str = "mlx_tensor_metadata";
    const SAMPLE: usize = 256;
    let dtype = match value.dtype() {
        Dtype::Bfloat16 => "tensor_dtype_bf16",
        Dtype::Float32 => "tensor_dtype_f32",
        _ => "tensor_dtype_other",
    };
    trace.instant(dtype, Some(stage), SOURCE, Unit::Count, 1.0);
    for (axis, &length) in value.shape().iter().enumerate() {
        trace.instant(
            &format!("tensor_dimension_{axis}"),
            Some(stage),
            SOURCE,
            Unit::Count,
            f64::from(length),
        );
    }

    // The checked API borrows existing evaluated storage. Sample at most
    // 256 elements, with no contiguous copy and no further MLX operations.
    let summary = match value.dtype() {
        Dtype::Float32 => value
            .try_as_slice::<f32>()
            .ok()
            .and_then(|values| summarize(values.iter().copied().take(SAMPLE))),
        Dtype::Bfloat16 => value
            .try_as_slice::<half::bf16>()
            .ok()
            .and_then(|values| summarize(values.iter().take(SAMPLE).map(|value| value.to_f32()))),
        _ => None,
    };
    match summary {
        Some((count, mean, min, max)) => {
            trace.instant(
                "tensor_summary_elements",
                Some(stage),
                SOURCE,
                Unit::Count,
                count as f64,
            );
            trace.instant("tensor_mean", Some(stage), SOURCE, Unit::Ratio, mean);
            trace.instant(
                "tensor_min",
                Some(stage),
                SOURCE,
                Unit::Ratio,
                f64::from(min),
            );
            trace.instant(
                "tensor_max",
                Some(stage),
                SOURCE,
                Unit::Ratio,
                f64::from(max),
            );
        }
        None => trace.unavailable(
            "tensor_mean",
            Some(stage),
            SOURCE,
            Unit::Ratio,
            "requires readable BF16 or FP32 storage with a finite sample",
        ),
    }
}

#[cfg(feature = "diagnostics")]
fn summarize(values: impl Iterator<Item = f32>) -> Option<(usize, f64, f32, f32)> {
    let mut count = 0;
    let mut sum = 0.0;
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    for value in values {
        if !value.is_finite() {
            return None;
        }
        count += 1;
        sum += f64::from(value);
        min = min.min(value);
        max = max.max(value);
    }
    (count != 0).then(|| (count, sum / count as f64, min, max))
}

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
