#!/bin/sh
# Shared by the batch runner and the baseline generator. Small pictures first.
set -eu
models="flux2-klein-4b z-image-turbo flux3-image-klein qwen-image-2.1-turbo qwen-image-2.1"
if [ "$#" -eq 0 ]; then set -- $models; fi
dir=tests/fixtures/reference
files=
for model do
  case " $models " in
    *" $model "*) ;;
    *) echo "Unknown model: $model" >&2; exit 2 ;;
  esac
  case "$model" in
    flux2-klein-4b|z-image-turbo) fixture=$model.json ;;
    *) fixture=$model-inputs.json ;;
  esac
  for file in "$dir/$fixture" "$dir/variety/$model.json"; do
    [ -s "$file" ] || { echo "Missing fixture: $file" >&2; exit 1; }
    files="$files $file"
  done
done
jq -ne '
  ["night","market"] as $reserved |
  ($reserved + ["sign","portrait","panorama","long"] | sort) as $names |
  [inputs | input_filename as $file |
    ($file | split("/") | last | sub("(-inputs)?\\.json$"; "")) as $model |
    ($file | contains("/variety/")) as $new |
    if (.cases | type != "object" or length == 0) or
       ($new and (.model != $model or (.cases | keys) != $names))
    then error("Invalid cases in " + $file) else . end |
    # Z-Image records the unused prediction at the final zero-length update.
    (if $new then .distance_stages - (if $model == "z-image-turbo" then ["denoiser_08"] else [] end)
     else null end) as $stages |
    .cases | to_entries[] | .key as $name |
    ($reserved | index($name) != null) as $hold |
    if ($name | test("^[A-Za-z0-9_-]+$") | not) or
       ($new != ($names | index($name) != null)) or ($new and .value.reserved != $hold)
    then error("Invalid case in " + $file) else . end |
    {model: $model, name: $name, file: $file, reserved: $hold, stages: $stages,
     pixels: (.value.inputs | .width * .height)}
  ] | sort_by(.pixels, .name)
' $files
