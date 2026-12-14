use std::collections::BTreeMap;

const R3: &str = include_str!("../../../docs/validation/R3-quantization-bars.md");
const TOLERANCES: &str = include_str!("../../../docs/validation/tolerances.toml");

#[test]
fn schema_seven_transcribes_r3_and_amends_only_the_recorded_exceedances() {
    let frozen: toml::Value = toml::from_str(TOLERANCES).unwrap();
    assert_eq!(frozen["schema_version"].as_integer(), Some(7));
    let mut expected = BTreeMap::new();
    for model in ["flux2-klein-4b", "z-image-turbo"] {
        let section = R3.split_once(&format!("### {model}, 8-bit\n")).unwrap().1;
        let section = section.split_once("\n### ").unwrap().0;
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
                    .insert(format!("quantized.q8.{model}.{scope}.{stage}"), ceiling)
                    .is_none()
            );
        }
    }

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
        let model = if *model == "Klein" {
            "flux2-klein-4b"
        } else {
            "z-image-turbo"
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

    let mut actual = BTreeMap::new();
    let mut table = "";
    for line in TOLERANCES.lines() {
        if let Some(header) = line
            .strip_prefix('[')
            .and_then(|line| line.strip_suffix(']'))
        {
            table = header;
        } else if table.starts_with("quantized.")
            && let Some((stage, ceiling)) = line.split_once(" = ")
        {
            assert!(actual.insert(format!("{table}.{stage}"), ceiling).is_none());
        }
    }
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
