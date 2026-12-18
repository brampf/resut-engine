use mlx_rs::{Array, Dtype};

use super::*;

const SOURCE: &str = "mlx_tensor_metadata";
const UNAVAILABLE: &str = "requires readable BF16 or FP32 storage with a finite sample";
const SAMPLE: usize = 256;

pub(super) struct TensorObservation<'a> {
    dtype: Dtype,
    shape: &'a [i32],
    sample: Option<Sample>,
}

impl<'a> TensorObservation<'a> {
    pub(super) fn read(value: &'a Array) -> Self {
        // Borrow existing evaluated storage without a contiguous copy or additional MLX operations.
        let dtype = value.dtype();
        let sample = match dtype {
            Dtype::Float32 => value
                .try_as_slice::<f32>()
                .ok()
                .and_then(|values| Sample::read(values.iter().copied().take(SAMPLE))),
            Dtype::Bfloat16 => value.try_as_slice::<half::bf16>().ok().and_then(|values| {
                Sample::read(values.iter().take(SAMPLE).map(|value| value.to_f32()))
            }),
            _ => None,
        };
        Self {
            dtype,
            shape: value.shape(),
            sample,
        }
    }

    pub(super) fn record(self, trace: &mut Trace, stage: &str) {
        record_tensor(
            trace,
            stage,
            self.dtype,
            self.shape,
            self.sample.as_ref(),
            usize::from(self.sample.is_none()),
            1,
        );
    }
}

struct Sample {
    count: usize,
    sum: f64,
    min: f32,
    max: f32,
}

impl Sample {
    fn read(values: impl Iterator<Item = f32>) -> Option<Self> {
        let mut sample = Self {
            count: 0,
            sum: 0.0,
            min: f32::INFINITY,
            max: f32::NEG_INFINITY,
        };
        for value in values {
            if !value.is_finite() {
                return None;
            }
            sample.count += 1;
            sample.sum += f64::from(value);
            sample.min = sample.min.min(value);
            sample.max = sample.max.max(value);
        }
        (sample.count != 0).then_some(sample)
    }

    fn merge(&mut self, other: Self) {
        self.count += other.count;
        self.sum += other.sum;
        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);
    }
}

pub(super) struct StepSummary {
    operation: &'static str,
    first: usize,
    last: usize,
    dtype: Dtype,
    shape: Vec<i32>,
    elapsed: Option<Duration>,
    sample: Option<Sample>,
    unavailable: usize,
}

impl StepSummary {
    fn add(&mut self, number: usize, elapsed: Option<Duration>, sample: Option<Sample>) {
        self.last = number;
        if let Some(elapsed) = elapsed {
            *self.elapsed.get_or_insert(Duration::ZERO) += elapsed;
        }
        match sample {
            Some(sample) => match &mut self.sample {
                Some(combined) => combined.merge(sample),
                None => self.sample = Some(sample),
            },
            None => self.unavailable += 1,
        }
    }

    pub(super) fn record(self, trace: &mut Trace) {
        let stage = format!(
            "{}_steps_{:02}_to_{:02}",
            self.operation, self.first, self.last
        );
        let observations = self.last - self.first + 1;
        if let Some(elapsed) = self.elapsed {
            trace.push_covering(
                duration(
                    "operation_elapsed_total_ns",
                    &stage,
                    "mlx_host_eval",
                    elapsed,
                ),
                observations,
            );
        }
        record_tensor(
            trace,
            &stage,
            self.dtype,
            &self.shape,
            self.sample.as_ref(),
            self.unavailable,
            observations,
        );
    }
}

// One pending range per repeated operation. Changes in dtype or shape start
// a new range so metadata never claims to describe a different tensor.
pub(super) fn record_step(
    trace: &mut Trace,
    summaries: &mut Vec<StepSummary>,
    operation: &'static str,
    number: usize,
    elapsed: Option<Duration>,
    tensor: TensorObservation<'_>,
) {
    let index = summaries
        .iter()
        .position(|summary| summary.operation == operation);
    if let Some(index) = index {
        let current = &mut summaries[index];
        if current.last + 1 == number
            && current.dtype == tensor.dtype
            && current.shape == tensor.shape
        {
            current.add(number, elapsed, tensor.sample);
            return;
        }
    }

    let mut summary = StepSummary {
        operation,
        first: number,
        last: number,
        dtype: tensor.dtype,
        shape: tensor.shape.to_vec(),
        elapsed: None,
        sample: None,
        unavailable: 0,
    };
    summary.add(number, elapsed, tensor.sample);
    if let Some(index) = index {
        std::mem::replace(&mut summaries[index], summary).record(trace);
    } else {
        summaries.push(summary);
    }
}

fn record_tensor(
    trace: &mut Trace,
    stage: &str,
    dtype: Dtype,
    shape: &[i32],
    sample: Option<&Sample>,
    missing: usize,
    observations: usize,
) {
    let mut record = |metric: &str, unit, value, covered| {
        trace.push_covering(instant(metric, Some(stage), SOURCE, unit, value), covered);
    };
    let dtype = match dtype {
        Dtype::Bfloat16 => "tensor_dtype_bf16",
        Dtype::Float32 => "tensor_dtype_f32",
        _ => "tensor_dtype_other",
    };
    record(dtype, Unit::Count, 1.0, observations);
    for (axis, &length) in shape.iter().enumerate() {
        record(
            &format!("tensor_dimension_{axis}"),
            Unit::Count,
            f64::from(length),
            observations,
        );
    }
    if let Some(sample) = sample {
        let measured = observations - missing;
        for (metric, unit, value) in [
            ("tensor_summary_elements", Unit::Count, sample.count as f64),
            ("tensor_mean", Unit::Ratio, sample.sum / sample.count as f64),
            ("tensor_min", Unit::Ratio, f64::from(sample.min)),
            ("tensor_max", Unit::Ratio, f64::from(sample.max)),
        ] {
            record(metric, unit, value, measured);
        }
    }
    if missing == observations {
        trace.push_covering(
            unavailable("tensor_mean", Some(stage), SOURCE, Unit::Ratio, UNAVAILABLE),
            missing,
        );
    } else if missing > 0 {
        record(
            "tensor_summary_unavailable_steps",
            Unit::Count,
            missing as f64,
            missing,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn value(events: &[Measurement], metric: &str, stage: Option<&str>) -> f64 {
        let event = events
            .iter()
            .find(|event| {
                event.metric.as_str() == metric
                    && event.stage.as_ref().map(Identifier::as_str) == stage
            })
            .unwrap();
        match event.observation {
            Observation::Measured { value, .. } => value.get(),
            _ => panic!("expected measured {metric}"),
        }
    }

    fn observe_mixed_range(capacity: usize) -> Vec<Measurement> {
        let mut trace = Trace::new(Collectors::default(), capacity);
        let mut summaries = Vec::new();
        for (index, values) in [&[2.0_f32][..], &[4.0, 6.0], &[f32::NAN], &[8.0]]
            .into_iter()
            .enumerate()
        {
            record_step(
                &mut trace,
                &mut summaries,
                "denoiser",
                index + 1,
                Some(Duration::from_nanos(5)),
                TensorObservation {
                    dtype: if index < 3 {
                        Dtype::Float32
                    } else {
                        Dtype::Bfloat16
                    },
                    shape: &[1, if index < 3 { 2 } else { 1 }],
                    sample: Sample::read(values.iter().copied()),
                },
            );
        }
        summaries.pop().unwrap().record(&mut trace);
        trace.finish()
    }

    #[test]
    fn folds_weighted_samples_and_keeps_ranges_and_unavailable_counts() {
        let events = observe_mixed_range(128);
        let first = Some("denoiser_steps_01_to_03");
        for (metric, expected) in [
            ("operation_elapsed_total_ns", 15.0),
            ("tensor_dtype_f32", 1.0),
            ("tensor_dimension_1", 2.0),
            ("tensor_summary_elements", 3.0),
            ("tensor_mean", 4.0),
            ("tensor_min", 2.0),
            ("tensor_max", 6.0),
            ("tensor_summary_unavailable_steps", 1.0),
        ] {
            assert_eq!(value(&events, metric, first), expected);
        }
        let second = Some("denoiser_steps_04_to_04");
        assert_eq!(value(&events, "tensor_dtype_bf16", second), 1.0);
        assert_eq!(value(&events, "tensor_dimension_1", second), 1.0);
        assert_eq!(value(&events, "tensor_mean", second), 8.0);
        assert_eq!(value(&events, "collector_dropped_events", None), 0.0);
    }

    #[test]
    fn saturation_counts_only_observations_without_a_retained_summary() {
        let events = observe_mixed_range(1);
        assert_eq!(events.len(), 3);
        assert_eq!(events[0].metric.as_str(), "operation_elapsed_total_ns");
        // Four raw timings, twelve metadata entries, twelve measured sample
        // entries and one unavailable mean. The retained total covers three timings.
        assert_eq!(value(&events, "collector_dropped_events", None), 26.0);
        assert_eq!(value(&events, "collector_failures", None), 0.0);
    }

    #[test]
    fn trace_capacity_across_supported_step_ranges() {
        mlx_rs::with_device(mlx_rs::Device::cpu(), || {
            let array = |value, rank| Array::from_slice(&[value], &[1; 4][..rank]);
            let (finite, nonfinite) = (
                [array(1.0, 1), array(1.0, 2), array(1.0, 3), array(1.0, 4)],
                [
                    array(f32::NAN, 1),
                    array(f32::NAN, 2),
                    array(f32::NAN, 3),
                    array(f32::NAN, 4),
                ],
            );
            for (min, text_rank, operations) in [
                (1, 3, &[("denoiser", 3), ("denoising", 3)][..]),
                (
                    2,
                    2,
                    &[
                        ("denoiser_input", 4),
                        ("denoiser_time", 1),
                        ("denoiser", 4),
                        ("denoising", 4),
                    ][..],
                ),
            ] {
                for (profiling, diagnostics, daemon_events) in
                    [(false, false, 6), (true, false, 12), (true, true, 13)]
                {
                    for steps in min..=50 {
                        let mut trace = Trace::new(
                            Collectors {
                                telemetry: true,
                                profiling,
                                diagnostics,
                            },
                            128,
                        );
                        // Maximum daemon events outside the pipeline, including
                        // load and unload, dispatch decisions and run timing.
                        for _ in 0..daemon_events {
                            trace.timing(
                                "stage_duration_ns",
                                "model_load",
                                "resut_daemon",
                                Duration::from_nanos(1),
                            );
                        }
                        let mut pipeline = PipelineTrace::new(Some(&mut trace));
                        pipeline.start();
                        pipeline.boundary("text_encoder", None, true, &finite[text_rank - 1]);
                        pipeline.after_checkpoint(true);
                        for step in 0..steps {
                            for &(operation, rank) in operations {
                                let completed = operation == "denoising";
                                // Mixed availability takes one extra entry per summarized operation.
                                let tensors = if step == 0 && steps > 1 {
                                    &nonfinite
                                } else {
                                    &finite
                                };
                                pipeline.boundary(
                                    operation,
                                    Some(step),
                                    completed,
                                    &tensors[rank - 1],
                                );
                                pipeline.after_checkpoint(completed);
                            }
                        }
                        if min == 2 {
                            pipeline.boundary("vae_input", None, false, &finite[3]);
                            pipeline.after_checkpoint(false);
                        }
                        pipeline.boundary("vae", None, true, &finite[3]);
                        pipeline.after_checkpoint(true);
                        pipeline.boundary("pixels", None, true, &finite[3]);
                        pipeline.after_checkpoint(true);
                        pipeline.png();
                        let events = trace.finish();

                        let expected = match (profiling, diagnostics, min) {
                            (_, true, 1) if steps == 1 => 65,
                            (_, true, 1) => 66 + steps,
                            (_, true, _) => 96 + steps,
                            (true, false, 1) => 19 + 3 * steps,
                            (true, false, _) => 20 + 5 * steps,
                            _ => 10 + steps,
                        };
                        assert_eq!(events.len(), expected.min(128) + 2);
                        assert_eq!(
                            value(&events, "collector_dropped_events", None) == 0.0,
                            expected <= 128
                        );
                    }
                }
            }
        });
    }
}
