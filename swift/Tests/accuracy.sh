#!/bin/sh
set -eu
[ "$#" -ge 2 ] || { echo "usage: $0 REFERENCES OUTPUT [MODEL...]" >&2; exit 2; }
: "${RESUT_GPU_LOCK:?set RESUT_GPU_LOCK to the shared lock file}"
references=$1
output=$2
shift 2
if [ "$#" -eq 0 ]; then
  set -- flux2-klein-4b z-image-turbo flux3-image-klein qwen-image-2.1-turbo qwen-image-2.1
fi
for model do
  case "$model" in
    flux2-klein-4b|z-image-turbo|flux3-image-klein|qwen-image-2.1-turbo|qwen-image-2.1) ;;
    *) echo "Unknown model: $model" >&2; exit 2 ;;
  esac
done
hub=${HF_HUB_CACHE:-${HF_HOME:-"$HOME/.cache/huggingface"}/hub}
dev=build/swift/product/release/resut-dev
baseline=$(jq -ce '.rmse | objects' tests/fixtures/reference/accuracy-baseline.json) || baseline='{}'
mkdir -p "$output"
table=$(mktemp "$output/.table.XXXXXXXX")
trap 'rm -f "$table"' EXIT
printf 'Model\tCase\tImage (bits)\tWeakest stage\t(bits)\tChange (bits)\tResult\n' >"$table"

run_case() {
  case "$model" in
    flux2-klein-4b|z-image-turbo) fixture=$model.json ;;
    *) fixture=$model-inputs.json ;;
  esac
  path=$(jq -er '
    (.environment // .) | (.model_id // .model) as $repo |
    select(.revision | test("^[0-9a-f]{40}$")) |
    "models--" + ($repo | gsub("/"; "--")) + "/snapshots/" + .revision
  ' "tests/fixtures/reference/$fixture") || return 1
  [ -d "$hub/$path" ] || { echo "Missing snapshot for $model" >&2; return 1; }
  ref=$(realpath "$references/$model") && [ -d "$ref" ] || return 1
  lockf -k "$RESUT_GPU_LOCK" "$dev" verify --model "$model" --snapshot "$hub/$path" \
    --reference "$ref" --case "$name" --stage reference
}

failed=0
for name in pear boat pitcher repairs native; do
  for model do
    case "$name/$model" in
      repairs/flux2-*|repairs/z-*|native/flux*|native/z-*) continue ;;
    esac
    file="$output/$model-$name.jsonl"
    echo "$model $name" >&2
    status=0
    run_case >"$file" || status=$?
    row=$(jq -ers --arg case "$name" --argjson status "$status" \
      --arg model "$model" --argjson baseline "$baseline" '
      ($baseline[$model][$case] // {}) as $base |
      map(select(.mode == "reference")) as $stages |
      ($stages | map({old: $base[.stage], new: .distance_to_fp32.rmse})) as $pairs |
      .[-1] | select(.mode == "accuracy" and .case == $case and
        (.pass | type == "boolean") and (.weakest_stage | strings | length > 0) and
        (.failed | type == "array")) |
      def bits: if . == null then "-" else (. * 100 | round / 100) end;
      def valid: type == "number" and isfinite and . >= 0;
      (if $stages == [] or ($stages | map(.stage) | sort) != ($base | keys) or
          any($stages[]; .case != $case) or any($pairs[][]; valid | not) then "-"
       elif any($pairs[]; .old == 0 and .new > 0) then "from zero"
       else [$pairs[] | if .old == .new then 0
                        elif .new > 0 then (.old | log2) - (.new | log2) else empty end]
            | min // "to zero" end) as $change |
      [(.accuracy_bits | bits), .weakest_stage, (.weakest_bits | bits),
       ($change | if . == 0 then "same" elif type == "number" then bits else . end),
       (if (.pass | not) or .failed != [] or $status != 0 or any($stages[]; .pass == false) then "FAIL"
        elif $change == "-" then "NOT RUN"
        # Compare before rounding. Even log2(1 / sqrt(2)) can be just below -0.5.
        elif any($pairs[]; .new > .old * (2 | sqrt)) then "WORSE"
        else "pass" end)] | @tsv
    ' "$file") || row=$(printf '%s\t%s\t%s\t%s\t%s' - - - - 'NOT RUN')
    printf '%s\t%s\t%s\n' "$model" "$name" "$row" >>"$table"
    case "$row" in *pass) ;; *) failed=1 ;; esac
  done
done
column -t -s "$(printf '\t')" "$table"
exit "$failed"
