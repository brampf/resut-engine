//! Single-step Turbo denoiser checks on captured BF16 inputs.
use super::{Array, ConditioningInput, Dtype, Geometry, METRICS, Pipeline, Result, TURBO_STEPS};
use super::{
    Schedule, Tensors, Value, bf16, distances, fs, json, perturb, repo, step_fp32, values,
};
use std::io::{BufWriter, Write};

pub(super) fn index(value: &str) -> Result<usize> {
    let i = value.parse::<usize>()?;
    if i >= TURBO_STEPS {
        return Err("RESUT_T2_STEP must be a zero-based index from 0 to 7".into());
    }
    Ok(i)
}

#[derive(Debug, PartialEq)]
struct TokenError {
    row: usize,
    column: usize,
    squared_error: f64,
}

fn rank_errors(
    observed: &[f32],
    expected: &[f32],
    columns: usize,
    channels: usize,
) -> Vec<TokenError> {
    assert_eq!(observed.len(), expected.len());
    assert_eq!(observed.len() % (columns * channels), 0);
    let mut ranked: Vec<_> = observed
        .chunks_exact(channels)
        .zip(expected.chunks_exact(channels))
        .enumerate()
        .map(|(i, (x, y))| TokenError {
            row: i / columns,
            column: i % columns,
            squared_error: x
                .iter()
                .zip(y)
                .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
                .sum(),
        })
        .collect();
    // A stable sort preserves row-major order for ties.
    ranked.sort_by(|a, b| b.squared_error.total_cmp(&a.squared_error));
    ranked
}

fn error_share(ranked: &[TokenError], top: usize, total: f64) -> f64 {
    if total == 0. {
        return 0.;
    }
    ranked
        .iter()
        .take(top)
        .map(|token| token.squared_error)
        .sum::<f64>()
        / total
}

fn velocity_safetensors(prediction: &Array) -> Vec<u8> {
    let (dtype, samples): (_, Vec<u8>) = match prediction.dtype() {
        Dtype::Bfloat16 => (
            "BF16",
            prediction
                .as_slice::<bf16>()
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect(),
        ),
        Dtype::Float32 => (
            "F32",
            prediction
                .as_slice::<f32>()
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect(),
        ),
        dtype => panic!("unexpected velocity dtype {dtype:?}"),
    };
    let mut header = serde_json::to_vec(&json!({
        "velocity": {
            "dtype": dtype,
            "shape": prediction.shape(),
            "data_offsets": [0, samples.len()],
        }
    }))
    .unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(samples);
    bytes
}

pub(super) struct RecordedStep<'a> {
    pub(super) caption: &'a Array,
    sample: &'a Array,
    expected: &'a Array,
    time: bf16,
}

impl<'a> RecordedStep<'a> {
    pub(super) fn open(
        primary: &'a Tensors,
        entry: &Value,
        input: &ConditioningInput,
        geometry: Geometry,
        i: usize,
    ) -> Self {
        let keys = &entry["inputs"];
        let recorded = |name| &primary[keys[name].as_str().unwrap()];
        assert_eq!(entry["expected"], format!("denoiser_{i:02}"));
        let expected = &primary[entry["expected"].as_str().unwrap()];
        let sample = recorded("hidden_states");
        let caption = recorded("encoder_hidden_states");
        let time = recorded("model_time");
        assert_eq!(time.dtype(), Dtype::Bfloat16);
        assert_eq!(time.shape(), &[1]);
        let time = time.as_slice::<bf16>()[0];
        assert_eq!(time, Schedule::turbo().model_times[i]);
        assert_eq!(
            recorded("positions").as_slice::<i64>(),
            input.joint_positions(geometry).as_flattened()
        );
        assert_eq!(
            recorded("img_mask").as_slice::<bool>(),
            input.slot_mask(geometry)
        );
        assert_eq!(
            recorded("img_shapes").as_slice::<i64>(),
            [1, geometry.rows() as i64, geometry.columns() as i64]
        );
        assert_eq!(expected.dtype(), Dtype::Bfloat16);
        assert_eq!(expected.shape(), &[1, geometry.tokens() as i32, 64]);

        assert_eq!(sample.dtype(), Dtype::Bfloat16);
        assert_eq!(sample.shape(), expected.shape());
        assert_eq!(caption.dtype(), Dtype::Bfloat16);
        Self {
            caption,
            sample,
            expected,
            time,
        }
    }

    pub(super) fn run(
        &self,
        pipeline: &Pipeline,
        input: &ConditioningInput,
        geometry: Geometry,
        case: &str,
        i: usize,
    ) -> Result<()> {
        let Self {
            caption,
            sample,
            expected,
            time,
        } = *self;
        let denoiser = pipeline.denoiser(caption, input, geometry, || Ok(()))?;
        let out = repo().join("build/t2/step");
        fs::create_dir_all(&out)?;
        let stem = format!("{case}-step-{i:02}");
        let mut predictions: Vec<(&str, Array)> = Vec::new();
        for (name, seed) in [
            ("served", None),
            ("noise1", Some(1)),
            ("noise2", Some(2)),
            ("noise3", Some(3)),
            ("chunk128", None),
        ] {
            println!("step {case} {i:02} evaluating={name}");
            let prediction = if name == "chunk128" {
                denoiser.predict_chunked(sample, time.to_f32(), 128, || Ok(()))?
            } else if let Some(seed) = seed {
                let noise = perturb(sample.as_slice::<bf16>(), seed);
                denoiser.predict(&Array::from_slice(&noise, sample.shape()), time, || Ok(()))?
            } else {
                denoiser.predict(sample, time, || Ok(()))?
            };
            assert_eq!(prediction.dtype(), Dtype::Bfloat16);
            let report = Report {
                case,
                index: i,
                variant: name,
            };
            report.compare(&prediction, expected, "primary");
            for (target, y) in &predictions {
                report.compare(&prediction, y, target);
            }
            let ranked = report.locations(&prediction, expected, "primary", geometry);
            if name == "served" {
                fs::write(
                    out.join(format!("{stem}.safetensors")),
                    velocity_safetensors(&prediction.contiguous()?),
                )?;
                write_locations(&out.join(format!("{stem}-errors.tsv")), &ranked)?;
            }
            predictions.push((name, prediction));
        }
        Ok(())
    }

    pub(super) fn run_fp32(
        &self,
        pipeline: &Pipeline,
        input: &ConditioningInput,
        geometry: Geometry,
        prefill: &Array,
        case: &str,
        i: usize,
    ) -> Result<()> {
        assert_eq!(self.caption.shape(), prefill.shape());
        assert!(
            self.caption
                .as_slice::<bf16>()
                .iter()
                .map(|x| x.to_bits())
                .eq(prefill.as_slice::<bf16>().iter().map(|x| x.to_bits()))
        );
        let original = std::env::var_os("RESUT_T2_ORIGINAL_FP32_VELOCITY")
            .map(|path| {
                mlx_rs::with_device(mlx_rs::Device::cpu(), || Array::load_safetensors(path))
            })
            .transpose()?;
        let original = original.as_ref().map(|tensors| {
            assert_eq!(tensors.len(), 1);
            let velocity = &tensors["velocity"];
            assert_eq!(velocity.dtype(), Dtype::Float32);
            assert_eq!(velocity.shape(), self.expected.shape());
            velocity
        });
        let prediction = {
            let weights =
                pipeline.component(resut_contracts::ComponentRole::Transformer, || Ok(()))?;
            step_fp32::predict(
                &weights,
                &prefill.as_dtype(Dtype::Float32)?,
                &input.joint_positions(geometry),
                &self.sample.as_dtype(Dtype::Float32)?,
                self.time.to_f32(),
                32,
            )?
        };
        let report = Report {
            case,
            index: i,
            variant: "step-fp32",
        };
        let out = repo().join("build/t2/step");
        fs::create_dir_all(&out)?;
        let stem = format!("{case}-step-{i:02}-fp32");
        fs::write(
            out.join(format!("{stem}.safetensors")),
            velocity_safetensors(&prediction.contiguous()?),
        )?;
        report.compare(&prediction, self.expected, "primary");
        let ranked = report.locations(&prediction, self.expected, "primary", geometry);
        write_locations(&out.join(format!("{stem}-errors.tsv")), &ranked)?;
        if let Some(original) = original {
            report.compare(&prediction, original, "original-fp32");
            let ranked = report.locations(&prediction, original, "original-fp32", geometry);
            write_locations(&out.join(format!("{stem}-original-errors.tsv")), &ranked)?;
        }
        Ok(())
    }
}

struct Report<'a> {
    case: &'a str,
    index: usize,
    variant: &'a str,
}

impl Report<'_> {
    fn compare(&self, x: &Array, y: &Array, target: &str) {
        let Self {
            case,
            index,
            variant,
        } = self;
        for (metric, value) in METRICS
            .into_iter()
            .zip(distances(x, y, 2, 1e-12, Some(1e-12)))
        {
            assert!(value.is_finite());
            println!("step {case} {index:02} variant={variant} target={target} {metric}={value:e}");
        }
    }

    fn locations(&self, x: &Array, y: &Array, target: &str, geometry: Geometry) -> Vec<TokenError> {
        let Self {
            case,
            index,
            variant,
        } = self;
        let ranked = rank_errors(&values(x), &values(y), geometry.columns(), 64);
        let total: f64 = ranked.iter().map(|token| token.squared_error).sum();
        for top in [1, 10, 100, 1000] {
            let count = top.min(ranked.len());
            let cutoff = &ranked[count - 1];
            let share = error_share(&ranked, count, total);
            println!(
                "step {case} {index:02} variant={variant} target={target} top={top} tokens={count} squared_error={total:e} share={share:e} cutoff_row={} cutoff_column={}",
                cutoff.row, cutoff.column
            );
        }
        ranked
    }
}

fn write_locations(path: &std::path::Path, ranked: &[TokenError]) -> Result<()> {
    let mut locations = BufWriter::new(fs::File::create(path)?);
    writeln!(locations, "rank\trow\tcolumn\tsquared_error")?;
    for (rank, token) in ranked.iter().take(1000).enumerate() {
        writeln!(
            locations,
            "{}\t{}\t{}\t{:e}",
            rank + 1,
            token.row,
            token.column,
            token.squared_error
        )?;
    }
    locations.flush()?;
    Ok(())
}

#[test]
fn ranks_squared_error_by_packed_token() {
    // 2 × 3 row-major tokens, with two channels each.
    let observed = [1., 0., 0., 0., -1., 0., 0., 0., 0., 0., 3., -4.];
    let expected = [0.; 12];
    let ranked = rank_errors(&observed, &expected, 3, 2);
    let entries: Vec<_> = ranked
        .iter()
        .map(|t| (t.row, t.column, t.squared_error))
        .collect();
    assert_eq!(
        entries,
        [
            (1, 2, 25.),
            (0, 0, 1.),
            (0, 2, 1.),
            (0, 1, 0.),
            (1, 0, 0.),
            (1, 1, 0.)
        ]
    );
    let total = ranked.iter().map(|token| token.squared_error).sum();
    assert_eq!(error_share(&ranked, 1, total), 25. / 27.);
    assert_eq!(error_share(&ranked, 2, total), 26. / 27.);
    assert_eq!(error_share(&ranked, 1000, total), 1.);
    let zero = rank_errors(&expected, &expected, 3, 2);
    assert_eq!(error_share(&zero, 1, 0.), 0.);
}

#[test]
fn accepts_only_a_valid_step_index() {
    for i in 0..TURBO_STEPS {
        assert_eq!(index(&i.to_string()).unwrap(), i);
    }
    for invalid in ["", "8", "-1", "all", "1,2"] {
        assert!(index(invalid).is_err());
    }
}

#[test]
fn writes_one_bf16_velocity_tensor() {
    let prediction = Array::from_slice(&[bf16::ONE, bf16::from_bits(0x8000)], &[1, 1, 2]);
    let bytes = velocity_safetensors(&prediction);
    let size = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&bytes[8..8 + size]).unwrap();
    assert_eq!(
        header,
        json!({"velocity": {"dtype":"BF16", "shape":[1,1,2], "data_offsets":[0,4]}})
    );
    assert_eq!(size % 8, 0);
    assert_eq!(&bytes[8 + size..], &[0x80, 0x3f, 0, 0x80]);
}

#[test]
fn writes_one_fp32_velocity_tensor() {
    let prediction = Array::from_slice(&[1.25f32, -0.0], &[1, 1, 2]);
    let bytes = velocity_safetensors(&prediction);
    let size = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&bytes[8..8 + size]).unwrap();
    assert_eq!(
        header,
        json!({"velocity": {"dtype":"F32", "shape":[1,1,2], "data_offsets":[0,8]}})
    );
    assert_eq!(size % 8, 0);
    assert_eq!(&bytes[8 + size..], &[0, 0, 0xa0, 0x3f, 0, 0, 0, 0x80]);
}
