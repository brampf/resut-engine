#!/bin/sh
set -eu
# Keep the witnesses separate. A disagreement over rank is evidence too.
jq -sr '
  def closest($m):
    to_entries | sort_by(.value[$m]) | .[0].value[$m] as $min |
    map(select(.value[$m] == $min).key) | join("=");
  if length != 15 or (unique_by([.case,.stage])|length) != 15 then error("need 15 completed measurements") else . end |
  "| Case | Stage | FP32 witness | Max abs | RMSE | Cosine | Max channel | P99 channel |",
  "|---|---|---|---|---|---|---|---|",
  (.[] as $r | ("swift32","mlx32") as $w |
   [$r.case,$r.stage,$w, ($r[$w] | closest("max_absolute"), closest("rmse"), closest("cosine_distance"), closest("max_channel_relative_l2"), closest("p99_channel_relative_l2"))] |
   "| " + join(" | ") + " |"),
  "",
  "| Case | Stage | Swift32 vs MLX32 max abs | RMSE | Cosine | Max channel | P99 channel |",
  "|---|---|---|---|---|---|---|",
  (.[] | [.case,.stage,(.swift32_vs_mlx32 | .max_absolute,.rmse,.cosine_distance,.max_channel_relative_l2,.p99_channel_relative_l2)] |
   "| " + join(" | ") + " |")
' build/teacher/*/*/metrics.json
