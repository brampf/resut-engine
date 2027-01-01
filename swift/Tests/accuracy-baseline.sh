#!/bin/sh
# Print a candidate for owner review. Never write the fixture from a test run.
# sh swift/Tests/accuracy-baseline.sh build/accuracy-new 0.7.1 "Apple M5 Pro" 27.3 >build/baseline.json
set -eu
[ "$#" -eq 4 ] || { echo "usage: $0 OUTPUT ENGINE CHIP MACOS" >&2; exit 2; }
jq -neS --arg engine "$2" --arg chip "$3" --arg macos "$4" '
  [inputs | . + {file: input_filename}] | group_by(.file) |
  reduce .[] as $rows ({};
    $rows[-1] as $last |
    if $last.mode != "accuracy" or $last.failed != [] or
       any($rows[]; .pass != true or .case != $last.case)
    then error("Incomplete or failed case: " + $last.file) else . end |
    ($last.file | split("/") | last | rtrimstr("-" + $last.case + ".jsonl")) as $model |
    .[$model][$last.case] = ($rows | map(select(.mode == "reference") |
      {key: .stage, value: .distance_to_fp32.rmse}) | from_entries)
  ) |
  if ([.[][]] | length != 20) or ([.[][][]] | length != 269 or
      any(type != "number" or . < 0 or (isfinite | not)))
  then error("Expected 20 cases and 269 distances") else { $engine, $chip, $macos, rmse: . } end
' "$1"/*.jsonl
