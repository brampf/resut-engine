//! Single-step Turbo denoiser checks on captured BF16 inputs.
use super::{Array, ConditioningInput, Dtype, Geometry, METRICS, Pipeline, Result, TURBO_STEPS};
use super::{Schedule, Tensors, Value, bf16, distances, fs, json, perturb, repo, values};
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
    assert_eq!(prediction.dtype(), Dtype::Bfloat16);
    let samples = prediction.as_slice::<bf16>();
    let mut header = serde_json::to_vec(&json!({
        "velocity": {
            "dtype": "BF16",
            "shape": prediction.shape(),
            "data_offsets": [0, samples.len() * 2],
        }
    }))
    .unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(samples.iter().flat_map(|x| x.to_le_bytes()));
    bytes
}

pub(super) fn run(
    pipeline: &Pipeline,
    input: &ConditioningInput,
    geometry: Geometry,
    primary: &Tensors,
    entry: &Value,
    case: &str,
    i: usize,
) -> Result<()> {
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

    let denoiser = pipeline.denoiser(caption, input, geometry, || Ok(()))?;
    let out = repo().join("build/t2/step");
    fs::create_dir_all(&out)?;
    let stem = format!("{case}-step-{i:02}");
    let target_values = values(expected);
    let mut predictions = Vec::new();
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
        let compare = |target, y: &Array| {
            for (metric, value) in
                METRICS
                    .into_iter()
                    .zip(distances(&prediction, y, 2, 1e-12, Some(1e-12)))
            {
                assert!(value.is_finite());
                println!("step {case} {i:02} variant={name} target={target} {metric}={value:e}");
            }
        };
        compare("primary", expected);
        for (target, y) in &predictions {
            compare(*target, y);
        }
        let ranked = rank_errors(&values(&prediction), &target_values, geometry.columns(), 64);
        let total: f64 = ranked.iter().map(|token| token.squared_error).sum();
        for top in [1, 10, 100, 1000] {
            let count = top.min(ranked.len());
            let cutoff = &ranked[count - 1];
            let share = error_share(&ranked, count, total);
            println!(
                "step {case} {i:02} variant={name} target=primary top={top} tokens={count} squared_error={total:e} share={share:e} cutoff_row={} cutoff_column={}",
                cutoff.row, cutoff.column
            );
        }
        if name == "served" {
            fs::write(
                out.join(format!("{stem}.safetensors")),
                velocity_safetensors(&prediction.contiguous()?),
            )?;
            let mut locations =
                BufWriter::new(fs::File::create(out.join(format!("{stem}-errors.tsv")))?);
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
        }
        predictions.push((name, prediction));
    }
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
