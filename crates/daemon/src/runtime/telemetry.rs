use std::{io, time::Instant};

use resut_contracts::*;
use resut_model_mlx::{
    service,
    telemetry::{Collectors, Trace, unavailable},
};

#[cfg(feature = "profiling")]
use super::admission::Residency;
use super::{admission::MemoryPlan, host, setting};

#[derive(Clone, Copy)]
pub(super) struct Config {
    collectors: Collectors,
    every: u64,
    capacity: usize,
}

impl Config {
    #[cfg(test)]
    pub(super) fn disable(&mut self) {
        self.collectors = Collectors::default();
    }

    pub fn from_env() -> io::Result<Self> {
        fn toggle(name: &str, default: bool) -> io::Result<bool> {
            match std::env::var(name).as_deref() {
                Err(std::env::VarError::NotPresent) => Ok(default),
                Ok("0") => Ok(false),
                Ok("1") => Ok(true),
                _ => Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("{name} must be 0 or 1"),
                )),
            }
        }

        Ok(Self {
            collectors: Collectors {
                telemetry: toggle("RESUT_TELEMETRY", true)?,
                #[cfg(feature = "profiling")]
                profiling: toggle("RESUT_PROFILING", true)?,
                #[cfg(feature = "diagnostics")]
                diagnostics: toggle("RESUT_DIAGNOSTICS", false)?,
            },
            every: setting("RESUT_TRACE_EVERY", 1, 1_000_000)?,
            // Keep the entire successful result inside the 64 KiB event frame.
            capacity: setting("RESUT_TRACE_CAPACITY", 128, 128)? as usize,
        })
    }

    pub fn sample(self, next: &mut u64) -> Option<Trace> {
        if !self.collectors.enabled() {
            return None;
        }
        let index = *next;
        *next = (index + 1) % self.every;
        (index == 0).then(|| Trace::new(self.collectors, self.capacity))
    }

    pub fn telemetry(self) -> bool {
        self.collectors.telemetry
    }

    #[cfg(feature = "profiling")]
    pub fn profiling(self) -> bool {
        self.collectors.profiling
    }
}

pub(super) fn describe(trace: &mut Trace, plan: MemoryPlan, cold: bool) {
    if trace.collectors.telemetry {
        trace.instant(
            "model_cache_hit",
            Some("model_load"),
            "resut_daemon",
            Unit::Count,
            f64::from(!cold),
        );
        trace.unavailable(
            "shader_compile_duration_ns",
            Some("model_load"),
            "mlx",
            Unit::Nanoseconds,
            "MLX shader compilation is not exposed separately from file load or evaluation",
        );
    }
    #[cfg(feature = "profiling")]
    if trace.collectors.profiling {
        let decision = match plan.residency {
            Residency::NoOtherModel => "residency_no_other_model",
            Residency::RetainOther => "residency_retain_other",
            Residency::UnloadOther => "residency_unload_other",
        };
        trace.instant(decision, None, "execution_plan", Unit::Count, 1.0);
        trace.instant(
            "allocator_cache_limit_bytes",
            None,
            "execution_plan",
            Unit::Bytes,
            service::CACHE_BYTES as f64,
        );
        trace.instant(
            "model_cache_hit",
            Some("model_load"),
            "execution_plan",
            Unit::Count,
            f64::from(!cold),
        );
        trace.unavailable(
            "kernel_device_duration_ns",
            None,
            "mlx",
            Unit::Nanoseconds,
            "the serving adapter exposes host completion boundaries, not Metal device timestamps",
        );
        trace.unavailable(
            "allocation_lifetime_ns",
            None,
            "mlx_allocator",
            Unit::Nanoseconds,
            "MLX allocator counters expose aggregate bytes, not individual allocation lifetimes",
        );
    }
    #[cfg(not(feature = "profiling"))]
    let _ = plan;

    #[cfg(feature = "diagnostics")]
    if trace.collectors.diagnostics {
        trace.unavailable("tensor_reference_delta", None, "mlx_tensor_metadata", Unit::Ratio,
            "the daemon has no comparison reference; frozen reference tensors are used by the opt-in model suites");
    }
}

#[derive(Default)]
pub(super) struct Allocator {
    starting_peak: Option<usize>,
    load_peak: Option<usize>,
    healthy: bool,
}

impl Allocator {
    pub fn start(&mut self, trace: &mut Trace) {
        self.starting_peak = self.read(trace, || {
            service::reset_peak()?;
            service::allocator_peak()
        });
        self.healthy = self.starting_peak.is_some();
    }

    pub fn before_load(&mut self, trace: &mut Trace) {
        let reset = self.read(trace, service::reset_peak);
        self.healthy &= reset.is_some();
    }

    pub fn after_load(&mut self, trace: &mut Trace) {
        self.load_peak = self.read(trace, service::allocator_peak);
        let reset = self.read(trace, service::reset_peak);
        self.healthy &= self.load_peak.is_some() && reset.is_some();
    }

    pub fn finish(self, trace: &mut Trace, plan: MemoryPlan, loads: u64) -> Vec<Measurement> {
        // The preexisting standard counters are a fixed-size group and remain
        // visible even when the new event buffer is full.
        let mut measurements = match self
            .healthy
            .then(|| service::allocator_measurements(self.starting_peak.unwrap(), self.load_peak))
        {
            Some(Ok(values)) => values,
            result => {
                if result.is_some() {
                    trace.failure();
                }
                ["mlx_active_bytes", "mlx_cache_bytes", "mlx_peak_bytes"]
                    .into_iter()
                    .map(|metric| {
                        unavailable(
                            metric,
                            None,
                            "mlx_allocator",
                            Unit::Bytes,
                            "allocator measurement failed",
                        )
                    })
                    .collect()
            }
        };
        measurements.extend(plan.measurements());
        match host::measurements() {
            Ok(values) => measurements.extend(values),
            Err(_) => {
                trace.failure();
                measurements.extend([
                    unavailable(
                        "os_memory_pressure_level",
                        None,
                        "macos_sysctl",
                        Unit::Count,
                        "sysctl failed",
                    ),
                    unavailable(
                        "os_swap_used_bytes",
                        None,
                        "macos_sysctl",
                        Unit::Bytes,
                        "sysctl failed",
                    ),
                ]);
            }
        }
        let process_peak = host::process_peak();
        let process_peak = match process_peak {
            Ok(bytes) => measured(
                "process_peak_rss_bytes",
                "macos_getrusage",
                Unit::Bytes,
                bytes,
                MeasurementMethod::HighWater {
                    clock: Clock::HostMonotonic,
                },
            ),
            Err(_) => {
                trace.failure();
                unavailable(
                    "process_peak_rss_bytes",
                    None,
                    "macos_getrusage",
                    Unit::Bytes,
                    "getrusage failed",
                )
            }
        };
        measurements.push(process_peak);
        measurements.push(measured(
            "model_loads",
            "daemon",
            Unit::Count,
            loads,
            MeasurementMethod::Instant {
                clock: Clock::HostMonotonic,
            },
        ));
        measurements
    }

    fn read<T>(
        &self,
        trace: &mut Trace,
        read: impl FnOnce() -> resut_model_mlx::Result<T>,
    ) -> Option<T> {
        match read() {
            Ok(value) => Some(value),
            Err(_) => {
                trace.failure();
                None
            }
        }
    }
}

fn measured(
    metric: &str,
    source: &str,
    unit: Unit,
    value: u64,
    method: MeasurementMethod,
) -> Measurement {
    Measurement {
        metric: crate::id(metric),
        source: crate::id(source),
        stage: None,
        unit,
        observation: Observation::Measured {
            value: FiniteNumber::new(value as f64).unwrap(),
            method,
        },
    }
}

pub(super) fn duration(trace: &mut Option<Trace>, stage: &str, start: Option<Instant>) {
    if let (Some(trace), Some(start)) = (trace, start) {
        trace.timing("stage_duration_ns", stage, "resut_daemon", start.elapsed());
    }
}

pub(super) fn start(trace: &Option<Trace>) -> Option<Instant> {
    trace
        .as_ref()
        .filter(|t| t.collectors.telemetry)
        .map(|_| Instant::now())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects_first_and_every_nth_dispatch_or_disables_all() {
        let mut config = Config {
            collectors: Collectors {
                telemetry: true,
                #[cfg(feature = "profiling")]
                profiling: false,
                #[cfg(feature = "diagnostics")]
                diagnostics: false,
            },
            every: 3,
            capacity: 2,
        };
        let mut next = 0;
        assert_eq!(
            std::array::from_fn::<_, 8, _>(|_| config.sample(&mut next).is_some()),
            [true, false, false, true, false, false, true, false],
        );
        config.collectors.telemetry = false;
        assert!(config.sample(&mut next).is_none());
    }
}

// Exercise the actual terminal IPC envelope with a full trace. A repeated
// long measurement bounds the ordinary emitted identifiers and reasons.
#[cfg(all(test, feature = "diagnostics"))]
#[test]
fn full_research_trace_fits_terminal_frame() {
    use resut_contracts::framing::{EVENT_BYTES, read_frame, write_frame};

    let fixtures: serde_json::Value =
        serde_json::from_str(include_str!("../../../../schemas/fixtures/job-event.json")).unwrap();
    let terminal = fixtures
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["label"] == "terminal-result")
        .unwrap();
    let mut event: JobEvent = serde_json::from_value(terminal["instance"].clone()).unwrap();
    let Event::Result { result } = &mut event.event else {
        panic!("terminal fixture")
    };
    result.engine = crate::build_identity().unwrap();
    let JobOutcome::Succeeded { measurements, .. } = &mut result.outcome else {
        panic!("success fixture")
    };

    let mut trace = Trace::new(Collectors::default(), 128);
    let long_event = unavailable(
        "tensor_summary_unavailable_steps",
        Some("denoiser_input_steps_01_to_50"),
        "mlx_tensor_metadata",
        Unit::Count,
        ".".repeat(128).as_str(),
    );
    for _ in 0..128 {
        trace.push(long_event.clone());
    }
    // A cold job has up to fourteen allocator, admission, host and process counters.
    measurements.extend(std::iter::repeat_n(long_event, 14));
    measurements.extend(trace.finish());

    let response = crate::response(Reply::Event {
        event: Box::new(event),
    });
    let payload = serde_json::to_vec(&response).unwrap();
    let mut frame = Vec::new();
    write_frame(&mut frame, &payload, EVENT_BYTES).unwrap();
    assert_eq!(
        read_frame(&mut frame.as_slice(), EVENT_BYTES)
            .unwrap()
            .unwrap(),
        payload
    );
    assert_eq!(
        serde_json::from_slice::<IpcResponse>(&payload).unwrap(),
        response
    );
}
