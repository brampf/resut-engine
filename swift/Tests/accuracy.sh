#!/bin/sh
set -eu
usage() { echo "usage: $0 [--reserved] [--stage reference|stages] REFERENCES OUTPUT [MODEL...]" >&2; exit 2; }
kinds="reference stages"
reserved=false
while [ "$#" -gt 0 ]; do
  case "$1" in
    --reserved) reserved=true; shift ;;
    --stage)
      case "${2-}" in reference|stages) kinds=$2 ;; *) usage ;; esac
      shift 2 ;;
    -*) usage ;;
    *) break ;;
  esac
done
# Only a full replay can decide the release check against BF16.
if [ "$reserved" = true ] && [ "$kinds" = stages ]; then usage; fi
[ "$#" -ge 2 ] || usage
: "${RESUT_GPU_LOCK:?set RESUT_GPU_LOCK to the shared lock file}"
references=$1
output=$2
shift 2
cases=$(sh "$(dirname "$0")/accuracy-cases.sh" "$@")
if [ "$reserved" = false ]; then echo "Reserved cases night and market omitted (use --reserved for release)." >&2; fi
hub=${HF_HUB_CACHE:-${HF_HOME:-"$HOME/.cache/huggingface"}/hub}
dev=build/swift/product/release/resut-dev
baseline=$(jq -ce 'objects' tests/fixtures/reference/accuracy-baseline.json) || baseline='{}'
mkdir -p "$output"
tmp=$(mktemp -d "$output/.accuracy.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
printf '%s\n' "$cases" | jq -er --argjson release "$reserved" '
  .[] | select($release or (.reserved | not)) | [.model, .name, .file, .reserved, (.stages | @json)] | @tsv' >"$tmp/cases"
printf 'Model\tCase\tRun\tImage (bits)\tWeakest stage\t(bits)\tChanged stage\tChange (bits)\tResult\n' >"$tmp/table"

run_case() {
  path=$(jq -er '
    (.environment // .) | (.model_id // .model) as $repo |
    select(.revision | test("^[0-9a-f]{40}$")) |
    "models--" + ($repo | gsub("/"; "--")) + "/snapshots/" + .revision
  ' "$fixture") || return 1
  [ -d "$hub/$path" ] || { echo "Missing snapshot for $model" >&2; return 1; }
  case "$fixture" in
    */variety/*) folder=$references/variety ;;
    *) folder=$references/$model ;;
  esac
  ref=$(realpath "$folder") && [ -d "$ref" ] || return 1
  # Hold one lock for the case. A failed replay must not stop the other measurement.
  set --
  if [ "$hold" = true ]; then set -- --reserved; fi
  lockf -k "$RESUT_GPU_LOCK" sh -c '
    kinds=$1 prefix=$2
    shift 2
    for kind in $kinds; do
      suffix=
      if [ "$kind" = stages ]; then suffix=.stages; fi
      "$@" --stage "$kind" >"$prefix$suffix.jsonl"
      echo "$kind $?"
    done
  ' sh "$runs" "$prefix" "$dev" verify --model "$model" --snapshot "$hub/$path" \
    --reference "$ref" --case "$name" "$@"
}

failed=0
while read -r model name fixture hold expected; do
  runs=$kinds
  if [ "$hold" = true ]; then runs=reference; fi
  prefix="$output/$model-$name"
  echo "$model $name" >&2
  # Discard stale data for the requested runs even when preflight fails.
  for kind in $runs; do
    case "$kind" in reference) >"$prefix.jsonl" ;; stages) >"$prefix.stages.jsonl" ;; esac
  done
  run_case </dev/null >"$tmp/status" || failed=1
  for kind in $runs; do
    case "$kind" in reference) file=$prefix.jsonl ;; stages) file=$prefix.stages.jsonl ;; esac
    status=$(awk -v kind="$kind" '$1 == kind {print $2}' "$tmp/status")
    row=$(jq -ers --arg case "$name" --argjson status "${status:-1}" --arg kind "$kind" \
      --arg model "$model" --argjson reserved "$hold" --argjson expected "$expected" --argjson baseline "$baseline" '
      ($kind == "stages") as $single |
      (if $reserved then {} else $baseline[if $single then "stages" else "rmse" end][$model][$case] // {} end) as $base |
      map(select(.mode == $kind)) as $stages |
      ($stages | map({stage, old: $base[.stage], new: .distance_to_fp32.rmse})) as $pairs |
      .[-1] | select(.case == $case and (.pass | type == "boolean") and
        (.failed | type == "array") and
        (if $single then .mode == "stages_summary"
         else .mode == "accuracy" and (.weakest_stage | strings | length > 0) end)) |
      def bits: if . == null then "-" else (. * 100 | round / 100) end;
      def valid: type == "number" and isfinite and . >= 0;
      ($stages | map(.stage) | sort) as $keys |
      ($keys == [] or ($keys | unique) != $keys or ($single and .count != ($keys | length)) or
       ($reserved and $keys != ($expected | sort)) or
       any($stages[]; .case != $case or (.distance_to_fp32.rmse | valid | not))) as $invalid |
      # Rank zero crossings separately, since they have no finite change in bits.
      (if $reserved or $invalid or $keys != ($base | keys) or any($pairs[]; .old | valid | not)
       then {stage: "-", change: "-"}
       else $pairs | map(. + (
         if .old == .new then {rank: 1, change: 0}
         elif .old == 0 then {rank: 0, change: "from zero"}
         elif .new == 0 then {rank: 2, change: "to zero"}
         else {rank: 1, change: ((.old | log2) - (.new | log2))} end
       )) | min_by(.rank, .change) end) as $worst |
      $worst.change as $change |
      [(.accuracy_bits | bits), (.weakest_stage // "-"), (.weakest_bits | bits),
       (if $change == 0 then "-" else $worst.stage end),
       ($change | if . == 0 then "same" elif type == "number" then bits else . end),
       (if (.pass | not) or .failed != [] or $status != 0 or $invalid or any($stages[]; .pass != true) then "FAIL"
        elif $reserved then "pass"
        elif $change == "-" then "NOT RUN"
        # Compare before rounding. Even log2(1 / sqrt(2)) can be just below -0.5.
        elif any($pairs[]; ($single == false or .new > 1e-6) and .new > .old * (2 | sqrt)) then "WORSE"
        else "pass" end)] | @tsv
    ' "$file") || row=$(printf '%s\t%s\t%s\t%s\t%s\t%s' - - - - - 'NOT RUN')
    printf '%s\t%s\t%s\t%s\n' "$model" "$name" "$kind" "$row" >>"$tmp/table"
    case "$row" in *pass) ;; *) failed=1 ;; esac
  done
done <"$tmp/cases"
column -t -s "$(printf '\t')" "$tmp/table"
exit "$failed"
