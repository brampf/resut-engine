use std::collections::BTreeMap;

const R3: &str = include_str!("../../../docs/validation/R3-quantization-bars.md");
const TOLERANCES: &str = include_str!("../../../docs/validation/tolerances.toml");

#[test]
fn schema_six_transcribes_the_frozen_r3_tables() {
    let frozen: toml::Value = toml::from_str(TOLERANCES).unwrap();
    assert_eq!(frozen["schema_version"].as_integer(), Some(6));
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
    assert_eq!(
        actual,
        expected
            .iter()
            .map(|(key, value)| (key.clone(), value.as_str()))
            .collect()
    );
}
