use std::{io, path::Path};

use crate::{Boundary, Geometry, Pipeline, Result};
use mlx_rs::{Device, Dtype, memory, random, with_device};
use resut_contracts::*;

use super::{
    MemoryPlan,
    admission::{self, number},
    count, id, message, png,
};

#[derive(Default)]
pub struct Inference {
    pipeline: Option<Pipeline>,
    loads: u64,
    model_load_peak: Option<usize>,
}

pub struct Image {
    pub png: Vec<u8>,
    pub measurements: Vec<Measurement>,
}

pub fn configure(budget: u64) -> Result<()> {
    // Limit live MLX allocation growth and its reuse cache within the process.
    // The admission estimate also accounts for staging and non-MLX allocations.
    memory::set_memory_limit(budget as usize)?;
    memory::set_cache_limit(admission::cache_bytes())?;
    Ok(())
}

pub fn clear_cache() -> Result<()> {
    memory::clear_cache()?;
    Ok(())
}

impl Inference {
    pub fn begin_job(&mut self) -> Result<()> {
        self.model_load_peak = None;
        memory::reset_peak_memory()?;
        Ok(())
    }

    pub fn resident(&self) -> bool {
        self.pipeline.is_some()
    }

    pub fn ensure_resident(
        &mut self,
        model_root: &Path,
        checkpoint: impl FnMut() -> Result<()>,
    ) -> Result<()> {
        if self.pipeline.is_none() {
            let pipeline = Pipeline::from_verified_store(model_root)?;
            pipeline.materialize_weights(checkpoint)?;
            let peak = allocator_peak()?;
            memory::reset_peak_memory()?;
            self.model_load_peak = Some(peak);
            self.pipeline = Some(pipeline);
            self.loads += 1;
        }
        Ok(())
    }

    pub fn run(
        &self,
        request: &GenerationRequest,
        settings: &EffectiveSettings,
        plan: MemoryPlan,
        mut checkpoint: impl FnMut(Option<(&str, Progress)>) -> Result<()>,
    ) -> Result<Image> {
        let geometry = Geometry::new(request.width.get() as i32, request.height.get() as i32)?;
        let seed = u64::from_str_radix(request.seed.as_str(), 16)?;
        let noise = with_device(Device::cpu(), || {
            let key = random::key(seed)?;
            let shape = [1, geometry.tokens(), 128];
            let noise = random::normal::<f32>(shape.as_slice(), None, None, &key)?
                .as_dtype(Dtype::Bfloat16)?;
            noise.eval()?;
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>(noise)
        })?;
        let pipeline = self
            .pipeline
            .as_ref()
            .ok_or_else(|| io::Error::other("FLUX is not resident"))?;
        let pixels = with_device(Device::gpu(), || {
            pipeline.run(
                request.prompt.as_str(),
                geometry,
                settings.steps.get() as u16,
                &noise,
                |boundary, value| {
                    value.eval()?;
                    let progress = match boundary {
                        Boundary::TextEncoder => Some((
                            "denoiser",
                            Progress::Steps {
                                completed: count(0),
                                total: settings.steps,
                            },
                        )),
                        Boundary::Scheduler(step) => Some((
                            "denoiser",
                            Progress::Steps {
                                completed: count(step as u64 + 1),
                                total: settings.steps,
                            },
                        )),
                        Boundary::VaeDecode => Some(("png", Progress::Indeterminate {})),
                        Boundary::Denoiser(_) => None,
                    };
                    checkpoint(progress)
                },
            )
        })?;
        pixels.eval()?;
        let png = png::encode(
            request.width.get() as u32,
            request.height.get() as u32,
            pixels.try_as_slice::<f32>()?,
        )?;
        // A cold job spans both counter windows. Keep the high-water mark
        // from loading even if inference itself uses less memory.
        let peak = allocator_peak()?.max(self.model_load_peak.unwrap_or_default());
        let mut measurements = vec![
            measured("model_loads", "daemon", Unit::Count, self.loads),
            measured(
                "mlx_active_bytes",
                "mlx_allocator",
                Unit::Bytes,
                memory::active_memory()? as u64,
            ),
            measured(
                "mlx_cache_bytes",
                "mlx_allocator",
                Unit::Bytes,
                memory::cache_memory()? as u64,
            ),
        ];
        measurements.push(peak_measurement("mlx_peak_bytes", peak, None));
        if let Some(load_peak) = self.model_load_peak {
            measurements.push(peak_measurement(
                "mlx_model_load_peak_bytes",
                load_peak,
                Some("model_load"),
            ));
        }
        for (metric, value) in [
            ("resident_weights_bytes", plan.resident_bytes),
            ("activation_allowance_bytes", plan.activation_bytes),
            ("estimated_peak_bytes", plan.peak_bytes),
            ("estimated_headroom_bytes", plan.headroom_bytes),
        ] {
            measurements.push(Measurement {
                metric: id(metric), source: id("flux_memory_plan"), unit: Unit::Bytes, stage: None,
                observation: Observation::Estimated {
                    value: number(value as f64), method: MeasurementMethod::HighWater { clock: Clock::None },
                    reason: message("full resident BF16 weights, shape-dependent workspace and bounded allocator cache"),
                },
            });
        }
        Ok(Image { png, measurements })
    }
}

fn allocator_peak() -> Result<usize> {
    // A reset may precede the next allocation. Capture live bytes as well
    // so the high-water mark still includes already resident allocations.
    Ok(memory::peak_memory()?.max(memory::active_memory()?))
}

fn peak_measurement(metric: &str, value: usize, stage: Option<&str>) -> Measurement {
    Measurement {
        metric: id(metric),
        source: id("mlx_allocator"),
        unit: Unit::Bytes,
        stage: stage.map(id),
        observation: Observation::Measured {
            value: number(value as f64),
            method: MeasurementMethod::HighWater {
                clock: Clock::HostMonotonic,
            },
        },
    }
}

fn measured(metric: &str, source: &str, unit: Unit, value: u64) -> Measurement {
    Measurement {
        metric: id(metric),
        source: id(source),
        unit,
        stage: None,
        observation: Observation::Measured {
            value: number(value as f64),
            method: MeasurementMethod::Instant {
                clock: Clock::HostMonotonic,
            },
        },
    }
}
