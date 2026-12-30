#!/bin/sh
set -eu
. drafts/swift/teacher/model.sh
nice build/swift/product/release/resut-dev teacher-check "$@"
if [ "$#" -eq 2 ]; then
  set -- "$root/$1/$2/metrics.json"
  count=1
else
  set -- $stages
  count=$((3 * $#))
  set -- "$root"/*/*/metrics.json
fi
# Keep the witnesses separate. A disagreement over rank is evidence too.
jq -sr --arg stages "$stages" --argjson count "$count" '
  def closest($m):
    to_entries | sort_by(.value[$m]) | .[0].value[$m] as $min |
    map(select(.value[$m] == $min).key) | join("=");
  def valid:
    keys == ["cosine_distance","max_absolute","max_channel_relative_l2","mean_absolute","p99_channel_relative_l2","rmse"]
    and all(.[]; type == "number" and isfinite and . >= 0);
  def passes:
    (.swift | valid) and (.rust | valid) and (.reference | valid)
    and .swift.mean_absolute <= .rust.mean_absolute
    and .swift.rmse <= .rust.rmse and .swift.cosine_distance <= .rust.cosine_distance;
  . as $rows | [("pear","boat","pitcher") as $c |
    ($stages|split(" ")[]) |
    [$c,.]] | sort as $expected | $rows |
  if length != $count or ($count > 1 and (map([.case,.stage]) | sort) != $expected) then error("need all teacher pairs") else . end |
  if all(.[]; .pass == true and (.swift32 | passes) and (.mlx32 | passes)
    and (.swift32_vs_mlx32 | valid)) then . else error("invalid or failing teacher evidence") end |

  "| Case | Stage | FP32 witness | Max abs | Mean abs | RMSE | Cosine | Max channel | P99 channel |",
  "|---|---|---|---|---|---|---|---|---|",
  (.[] as $r | ("swift32","mlx32") as $w |
   [$r.case,$r.stage,$w, ($r[$w] | closest("max_absolute"), closest("mean_absolute"), closest("rmse"), closest("cosine_distance"), closest("max_channel_relative_l2"), closest("p99_channel_relative_l2"))] |
   "| " + join(" | ") + " |"),
  "",
  "| Case | Stage | Swift32 vs MLX32 max abs | Mean abs | RMSE | Cosine | Max channel | P99 channel |",
  "|---|---|---|---|---|---|---|---|",
  (.[] | [.case,.stage,(.swift32_vs_mlx32 | .max_absolute,.mean_absolute,.rmse,.cosine_distance,.max_channel_relative_l2,.p99_channel_relative_l2)] |
   "| " + join(" | ") + " |")
' "$@"
