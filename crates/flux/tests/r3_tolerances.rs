use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

const R3: &str = include_str!("../../../docs/validation/R3-quantization-bars.md");
const TOLERANCES: &str = include_str!("../../../docs/validation/tolerances.toml");

fn r3_ceilings(bits: u8) -> BTreeMap<String, String> {
    let mut expected = BTreeMap::new();
    for model in ["flux2-klein-4b", "z-image-turbo"] {
        let section = R3
            .split_once(&format!("### {model}, {bits}-bit\n"))
            .unwrap()
            .1;
        let section = section.split("\n### ").next().unwrap();
        for line in section.lines().filter(|line| line.starts_with("| ")) {
            let cells: Vec<_> = line.trim_matches('|').split('|').map(str::trim).collect();
            let (scope, stage, ceiling) = match cells.as_slice() {
                [fixture @ ("pear" | "boat" | "pitcher"), stage, _, ceiling] => {
                    (format!("free_running.{fixture}"), stage, ceiling)
                }
                [stage, _, ceiling] if !matches!(*stage, "Stage" | "---") => {
                    ("fixed_inputs".to_owned(), stage, ceiling)
                }
                _ => continue,
            };
            let ceiling = if *ceiling == "Diagnostic" {
                "\"diagnostic\"".to_owned()
            } else {
                let metrics: Vec<_> = ceiling.split(" / ").collect();
                assert_eq!(metrics.len(), 5);
                format!("[{}]", metrics.join(", "))
            };
            assert!(
                expected
                    .insert(
                        format!("quantized.q{bits}.{model}.{scope}.{stage}"),
                        ceiling
                    )
                    .is_none()
            );
        }
    }

    expected
}

fn transcribed_ceilings(bits: u8) -> BTreeMap<String, &'static str> {
    let mut actual = BTreeMap::new();
    let prefix = format!("quantized.q{bits}.");
    let mut table = "";
    for line in TOLERANCES.lines() {
        if let Some(header) = line
            .strip_prefix('[')
            .and_then(|line| line.strip_suffix(']'))
        {
            table = header;
        } else if table.starts_with(&prefix)
            && let Some((stage, ceiling)) = line.split_once(" = ")
        {
            assert!(actual.insert(format!("{table}.{stage}"), ceiling).is_none());
        }
    }
    actual
}

#[test]
fn schema_eight_preserves_schema_seven_and_transcribes_all_q4_ceilings() {
    let frozen: toml::Value = toml::from_str(TOLERANCES).unwrap();
    assert_eq!(frozen["schema_version"].as_integer(), Some(8));

    // The complete schema 7 file, including comments and decimal spellings.
    let previous = TOLERANCES
        .split_once("\n# R3 decision, 2026-12-14, decision owner: the user. \"Gate on fixed inputs and images\".")
        .unwrap()
        .0
        .replace("schema_version = 8", "schema_version = 7");
    assert_eq!(
        Sha256::digest(previous.as_bytes())
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>(),
        "af155ce73a5287c9f23fbc28635f08f4f8d076da1aa35d5d5c24b401b292e03a"
    );

    let expected = r3_ceilings(4);
    let actual = transcribed_ceilings(4);
    assert_eq!(expected.len(), 78);
    assert_eq!(actual.len(), expected.len());
    for (key, ceiling) in expected {
        assert_eq!(actual[&key], ceiling, "{key}");
    }
}

#[test]
fn schema_seven_transcribes_r3_and_amends_only_the_recorded_exceedances() {
    let expected = r3_ceilings(8);
    assert_eq!(expected.len(), 78);
    let results = include_str!("../../../docs/validation/RESULTS.md");
    let failures = results
        .split_once("### Complete exceedances and measurements\n")
        .unwrap()
        .1;
    let failures = failures.split_once("<details>").unwrap().0;
    let mut amendments = BTreeMap::new();
    for line in failures
        .lines()
        .filter(|line| line.starts_with("| Klein |") || line.starts_with("| Z-Image |"))
    {
        let cells: Vec<_> = line.trim_matches('|').split('|').map(str::trim).collect();
        let [
            model,
            fixture,
            comparison,
            stage,
            metric,
            measured,
            ceiling,
            _ratio,
        ] = cells.as_slice()
        else {
            panic!("invalid results row");
        };
        let model = match *model {
            "Klein" => "flux2-klein-4b",
            "Z-Image" => "z-image-turbo",
            _ => panic!("unknown R3 model"),
        };
        let scope = match *comparison {
            "Free" => format!("free_running.{fixture}"),
            "Fixed" => "fixed_inputs".to_owned(),
            _ => panic!("invalid comparison"),
        };
        let index = [
            "max_absolute",
            "rmse",
            "cosine_distance",
            "max_channel_relative_l2",
            "p99_channel_relative_l2",
        ]
        .iter()
        .position(|name| name == metric)
        .unwrap();
        let key = format!("quantized.q8.{model}.{scope}.{stage}");
        let measured = measured.parse::<f64>().unwrap();
        let ceiling = ceiling.parse::<f64>().unwrap();
        assert!(measured > ceiling);
        assert!(
            amendments
                .insert((key, index), (measured, ceiling))
                .is_none()
        );
    }
    assert_eq!(amendments.len(), 57);

    let actual = transcribed_ceilings(8);
    assert_eq!(actual.len(), expected.len());
    for (key, original) in expected {
        let updated = actual[&key];
        if original == "\"diagnostic\"" {
            assert_eq!(updated, original, "{key}");
            continue;
        }
        let parse = |tuple: &str| {
            tuple
                .trim_matches(['[', ']'])
                .split(", ")
                .map(str::to_owned)
                .collect::<Vec<_>>()
        };
        let original = parse(&original);
        let updated = parse(updated);
        assert_eq!(updated.len(), 5);
        for (index, (original, updated)) in original.iter().zip(&updated).enumerate() {
            if let Some((measured, ceiling)) = amendments.remove(&(key.clone(), index)) {
                assert_eq!(original.parse::<f64>().unwrap(), ceiling, "{key}");
                let scaled = measured * 1.25;
                let unit = 10_f64.powf(scaled.log10().floor() - 3.0);
                let rounded = (scaled / unit).ceil() * unit;
                let updated = updated.parse::<f64>().unwrap();
                assert!(
                    (updated - rounded).abs() < unit / 1000.0,
                    "{key}: {updated} != {rounded}"
                );
            } else {
                assert_eq!(updated, original, "{key}, metric {index}");
            }
        }
    }
    assert!(amendments.is_empty());
}
