use resut_contracts::Identifier;
use serde_json::{Map, Value, json};

use crate::{
    catalog::{Fault, MAX_DATA_BYTES, MAX_PAGE, Outputs, Roots, Run},
    files,
};

const TOOLS: [(&str, &str, &[&str]); 5] = [
    (
        "list_runs",
        "List configured evidence entries. Filter by root alias or recorded run ID. Continue with next_cursor even if a filtered page is empty.",
        &["root", "run_id", "limit", "cursor"],
    ),
    (
        "inspect_run",
        "Read run and trial provenance, build, recorded inputs and availability. Use the root and entry returned by list_runs.",
        &["root", "entry"],
    ),
    (
        "list_stages",
        "List recorded stage names. A stage is present only if a measurement names it.",
        &["root", "entry", "stage", "metric", "limit", "cursor"],
    ),
    (
        "list_metrics",
        "Read observations, units, source, aggregation and availability. Filter by exact stage or metric name. Missing matches carry an unavailable observation with null value.",
        &["root", "entry", "stage", "metric", "limit", "cursor"],
    ),
    (
        "list_artifacts",
        "Read output IDs, media types, sizes, digests and image dimensions. Bundle outputs are verified before metadata is returned. Only committed metadata is available for Engine snapshots.",
        &["root", "entry", "limit", "cursor"],
    ),
];

pub fn known(name: &str) -> bool {
    TOOLS.iter().any(|(tool, _, _)| *tool == name)
}

pub fn list() -> Value {
    let tools: Vec<_> = TOOLS
        .iter()
        .map(|(name, description, fields)| {
            let properties: Map<_, _> = fields
                .iter()
                .map(|field| {
                    let schema = match *field {
                        "limit" => json!({"type": "integer", "minimum": 1, "maximum": MAX_PAGE, "default": 20}),
                        "cursor" => json!({"type": "string", "maxLength": 257}),
                        _ => json!({
                            "type": "string", "minLength": 1, "maxLength": 128,
                            "pattern": "^[A-Za-z0-9][A-Za-z0-9_.-]*$"
                        }),
                    };
                    (field.to_string(), schema)
                })
                .collect();
            let required = if fields.contains(&"entry") {
                vec!["root", "entry"]
            } else {
                vec![]
            };
            json!({
                "name": name, "description": description,
                "annotations": {"readOnlyHint": true, "destructiveHint": false, "openWorldHint": false},
                "inputSchema": {
                    "type": "object", "properties": properties, "required": required,
                    "additionalProperties": false
                }
            })
        })
        .collect();
    json!({"tools": tools})
}

#[derive(Default)]
struct Args<'a> {
    root: Option<&'a str>,
    entry: Option<&'a str>,
    run_id: Option<&'a str>,
    stage: Option<&'a str>,
    metric: Option<&'a str>,
    cursor: Option<&'a str>,
    limit: usize,
}

fn invalid() -> Fault {
    Fault::new("invalid_arguments")
}

fn is_id(value: &str) -> bool {
    Identifier::new(value.into()).is_ok()
}

impl<'a> Args<'a> {
    fn parse(name: &str, args: Option<&'a Value>) -> Result<Self, Fault> {
        let (_, _, fields) = TOOLS
            .iter()
            .find(|(tool, _, _)| *tool == name)
            .ok_or_else(invalid)?;
        let mut parsed = Self {
            limit: 20,
            ..Self::default()
        };
        if let Some(args) = args {
            for (key, value) in args.as_object().ok_or_else(invalid)? {
                if !fields.contains(&key.as_str()) {
                    return Err(invalid());
                }
                if key == "limit" {
                    parsed.limit = value
                        .as_u64()
                        .filter(|limit| (1..=MAX_PAGE as u64).contains(limit))
                        .ok_or_else(invalid)? as usize;
                    continue;
                }
                let value = value.as_str().ok_or_else(invalid)?;
                if key == "cursor" {
                    if value.len() > 257 {
                        return Err(invalid());
                    }
                    parsed.cursor = Some(value);
                    continue;
                }
                if !is_id(value) {
                    return Err(invalid());
                }
                match key.as_str() {
                    "root" => parsed.root = Some(value),
                    "entry" => parsed.entry = Some(value),
                    "run_id" => parsed.run_id = Some(value),
                    "stage" => parsed.stage = Some(value),
                    "metric" => parsed.metric = Some(value),
                    _ => return Err(invalid()),
                }
            }
        }
        Ok(parsed)
    }

    fn offset(&self) -> Result<usize, Fault> {
        match self.cursor {
            None => Ok(0),
            Some(value) => {
                let offset = value.parse::<usize>().map_err(|_| invalid())?;
                if offset.to_string() != value || offset == 0 {
                    return Err(invalid());
                }
                Ok(offset)
            }
        }
    }
}

fn runs(roots: &Roots, args: Args<'_>) -> Result<Value, Fault> {
    // Limit manifest decodes even if a run filter matches nothing. The
    // continuation always identifies the last scanned root and entry.
    const SCAN: usize = 200;
    if args.root.is_some_and(|root| !roots.contains_key(root)) {
        return Err(Fault::new("not_found"));
    }
    let (after_root, after_entry) = match args.cursor {
        None => ("", ""),
        Some(cursor) => {
            let (root, entry) = cursor.split_once('/').ok_or_else(invalid)?;
            if !roots.contains_key(root)
                || args.root.is_some_and(|filter| filter != root)
                || !is_id(entry)
            {
                return Err(invalid());
            }
            (root, entry)
        }
    };
    let mut items = Vec::new();
    let mut last = None;
    let mut scanned = 0;
    let mut bytes = 0;
    for (alias, root) in roots {
        if alias.as_str() < after_root || args.root.is_some_and(|filter| alias != filter) {
            continue;
        }
        let after = if alias == after_root { after_entry } else { "" };
        for entry in root.entries(after, SCAN + 1)? {
            if items.len() == args.limit || scanned == SCAN {
                return Ok(json!({"runs": items, "next_cursor": last}));
            }
            scanned += 1;
            let run = root.open(&entry).and_then(|dir| root.load(&entry, &dir));
            let item = match run {
                Ok(run) => {
                    let run_id = &run.context["run_id"];
                    if args.run_id.is_none_or(|filter| run_id == filter) {
                        Some(json!({
                            "root": alias, "entry": entry, "run_id": run_id,
                            "trial_id": run.context["trial_id"], "job_id": run.context["job_id"],
                            "model": run.context["model"], "state": run.context["state"],
                            "source": run.context["source"],
                        }))
                    } else {
                        None
                    }
                }
                Err(fault) if args.run_id.is_none() => {
                    Some(json!({"root": alias, "entry": entry, "error": fault.value()}))
                }
                Err(_) => None,
            };
            if let Some(item) = item {
                bytes += item.to_string().len() + 1;
                if bytes > MAX_DATA_BYTES - 1024 {
                    return Ok(json!({"runs": items, "next_cursor": last}));
                }
                items.push(item);
            }
            last = Some(format!("{alias}/{entry}"));
        }
    }
    Ok(json!({"runs": items, "next_cursor": null}))
}

fn page(
    rows: impl IntoIterator<Item = Result<Value, Fault>>,
    offset: usize,
    limit: usize,
    field: &str,
) -> Result<Value, Fault> {
    let mut data = Vec::new();
    let mut bytes = 0;
    for row in rows.into_iter().skip(offset) {
        if data.len() == limit {
            return Ok(json!({(field): data, "next_cursor": (offset + data.len()).to_string()}));
        }
        let row = row?;
        bytes += row.to_string().len() + 1;
        if bytes > MAX_DATA_BYTES - 1024 {
            if data.is_empty() {
                return Err(Fault::new("limit_exceeded"));
            }
            return Ok(json!({(field): data, "next_cursor": (offset + data.len()).to_string()}));
        }
        data.push(row);
    }
    Ok(json!({(field): data, "next_cursor": null}))
}

fn measurements(name: &str, run: &Run, args: &Args<'_>) -> Result<Value, Fault> {
    let matches = run.measurements.iter().filter(|row| {
        args.metric
            .is_none_or(|metric| metric == row.metric.as_str())
            && args.stage.is_none_or(|stage| {
                row.stage
                    .as_ref()
                    .is_some_and(|value| stage == value.as_str())
            })
    });
    let offset = args.offset()?;
    let (mut value, empty) = if name == "list_stages" {
        let stages: std::collections::BTreeSet<_> = matches
            .filter_map(|row| row.stage.as_ref().map(Identifier::as_str))
            .collect();
        let empty = stages.is_empty();
        (
            page(
                stages.into_iter().map(|stage| Ok(json!(stage))),
                offset,
                args.limit,
                "stages",
            )?,
            empty,
        )
    } else {
        let empty = matches.clone().next().is_none();
        (
            page(
                matches.map(|row| Ok(json!(row))),
                offset,
                args.limit,
                "measurements",
            )?,
            empty,
        )
    };
    if empty {
        value["availability"] = json!("unavailable");
        value["observation"] = json!({
            "availability": "unavailable", "value": null, "reason": "No matching records."
        });
    } else {
        value["availability"] = json!("recorded");
    }
    Ok(value)
}

pub fn call(roots: &Roots, name: &str, arguments: Option<&Value>) -> Result<Value, Fault> {
    let args = Args::parse(name, arguments)?;
    if name == "list_runs" {
        return runs(roots, args);
    }
    let root_id = args.root.ok_or_else(invalid)?;
    let entry = args.entry.ok_or_else(invalid)?;
    let root = roots.get(root_id).ok_or_else(|| Fault::new("not_found"))?;
    let directory = root.open(entry)?;
    let run = root.load(entry, &directory)?;
    let mut result = match name {
        "inspect_run" => {
            let mut context = run.context;
            context["measurement_count"] = json!(run.measurements.len());
            context["artifact_count"] = json!(match run.outputs {
                Outputs::Bundle(outputs) => outputs.len(),
                Outputs::Engine(outputs) => outputs.len(),
            });
            context
        }
        "list_artifacts" => {
            let offset = args.offset()?;
            match run.outputs {
                Outputs::Bundle(outputs) => page(
                    outputs.iter().map(|output| {
                        files::verify(&directory, output.path.as_str(), &output.artifact)
                            .map_err(|_| Fault::new("integrity_failed"))?;
                        Ok(json!({"artifact": output.artifact, "integrity": "verified"}))
                    }),
                    offset,
                    args.limit,
                    "artifacts",
                )?,
                Outputs::Engine(outputs) => page(
                    outputs.iter().map(|artifact| {
                        Ok(json!({"artifact": artifact, "integrity": "recorded_by_engine"}))
                    }),
                    offset,
                    args.limit,
                    "artifacts",
                )?,
            }
        }
        _ => measurements(name, &run, &args)?,
    };
    result["root"] = json!(root_id);
    result["entry"] = json!(entry);
    Ok(result)
}
