#!/bin/sh
# Print a candidate for owner review. Never write the fixture from a test run.
# sh swift/Tests/accuracy-baseline.sh build/accuracy-new 0.7.2 "Apple M5 Pro" 27.3 >build/baseline.json
# --missed MODEL-CASE records a known miss of the 16-bit rule, so that later changes show. It stays a FAIL.
set -eu
missed=
if [ "${1-}" = --missed ]; then missed=${2-}; shift 2; fi
[ "$#" -eq 4 ] || { echo "usage: $0 [--missed MODEL-CASE] OUTPUT ENGINE CHIP MACOS" >&2; exit 2; }
cases=$(sh "$(dirname "$0")/accuracy-cases.sh")
for file in "$1"/*.jsonl; do
  case "$file" in
    *-night.jsonl|*-market.jsonl|*-night.stages.jsonl|*-market.stages.jsonl)
      echo "Reserved case in baseline input: $file" >&2; exit 1 ;;
  esac
done
jq -neS --arg missed "$missed" --arg engine "$2" --arg chip "$3" --arg macos "$4" --argjson cases "$cases" '
  ($cases | map(select(.reserved | not))) as $open |
  (INDEX($open[] | select(.stages != null); .model)) as $models |
  [inputs | . + {file: (input_filename | split("/") | last)}] | group_by(.file) |
  INDEX(.[]; .[0].file) as $files |
  if ($files | keys) != ([$open[] | .model + "-" + .name + (".jsonl", ".stages.jsonl")] | sort)
  then error("Missing or unexpected cases in baseline input") else . end |
  def distances($file; $name; $kind):
    ($files[$file] // []) as $rows |
    $rows[-1] as $last |
    ($rows | map(select(.mode == $kind))) as $stages |
    ($kind == "reference" and $missed != "" and $file == $missed + ".jsonl") as $known |
    ($stages | map(select(.pass != true) | .stage)) as $over |
    if $last.failed != $over or ($over != []) != $known or $stages == [] or
       (if $kind == "reference" then $last.mode != "accuracy"
        else $last.mode != "stages_summary" or $last.count != ($stages | length) end) or
       any($rows[]; .case != $name or
         (.pass != true and ($known and (.mode == $kind or .mode == "accuracy") | not))) or
       ($stages | length != (map(.stage) | unique | length)) or
       any($stages[]; (.stage | type != "string" or length == 0) or
         (.distance_to_fp32.rmse | type != "number" or . < 0 or (isfinite | not)))
    then error("Incomplete or failed case: " + $file)
    else $stages | map({key: .stage, value: .distance_to_fp32.rmse}) | from_entries end;
  reduce $open[] as $c ({$engine, $chip, $macos};
    ($c.model + "-" + $c.name) as $prefix |
    distances($prefix + ".jsonl"; $c.name; "reference") as $full |
    distances($prefix + ".stages.jsonl"; $c.name; "stages") as $single |
    if ($full | keys) != ($models[$c.model].stages | sort) or
       ($full | has("final_image") | not) or ($single | keys) != ($full | del(.final_image) | keys)
    then error("Stage coverage mismatch: " + $prefix) else . end |
    .rmse[$c.model][$c.name] = $full | .stages[$c.model][$c.name] = $single
  )
' "$1"/*.jsonl
