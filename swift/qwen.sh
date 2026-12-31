#!/bin/sh
# From the repository root. Set RESUT_REFERENCE to the parent of the model's capture directory.
set -eu
umask 077
case "${1-}" in
  turbo) model=qwen-image-2.1-turbo; id=Qwen/Qwen-Image-2.1-Turbo; pin=fc13ba1986fcb905854dc8de2f52eee395f49b5b ;;
  base) model=qwen-image-2.1; id=Qwen/Qwen-Image-2.1; pin=d26bb61231c349cf6b7896fa83353113880e1ba3 ;;
  *) echo 'expected turbo or base' >&2; exit 2 ;;
esac
out=build/sw5/$model
mkdir -p "$out"
hub=${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}
snapshot=$hub/models--Qwen--${id#Qwen/}/snapshots/$pin
bin=build/swift/product/release/resut-dev
rust=build/target/release/sw1-teacher
run() { lockf -k "${RESUT_GPU_LOCK:?}" nice "$@"; }
generate() {
  jq --arg id "$id" --arg pin "$pin" --argjson w "$1" --argjson h "$2" '
    .model=$id | .revision=$pin | .parameters={precision:"bf16"} |
    .width=$w | .height=$h' tests/fixtures/g5c/pear.json >"$out/$3.json"
  run "$bin" generate --snapshot "$snapshot" --request "$out/$3.json" --out "$out/$3.png" --jobs "${4:-1}"
}
case "${2-}" in
  smoke) generate 256 256 smoke >"$out/smoke.jsonl"; cat "$out/smoke.jsonl"; exit ;;
  512|1024) generate "$2" "$2" "$2" "${3:-1}" >"$out/$2.jsonl"; cat "$out/$2.jsonl"; exit ;;
  2560) generate 2560 1440 qhd "${3:-1}" >"$out/qhd.jsonl"; cat "$out/qhd.jsonl"; exit ;;
  stages) parts='text denoiser decoder' ;;
  C) parts=trajectory ;;
  exact|text|decoder|denoiser|A|B|trajectory) parts=$2 ;;
  *) echo 'expected smoke, exact, stages, text, denoiser, decoder, A, B, C, trajectory, 512, 1024 or 2560' >&2; exit 2 ;;
esac
# Optional fourth argument splits long parts across separate lock acquisitions.
only=${4:-all}
case "$only:$parts" in
  all:*|swift:*|rust:text|rust:denoiser|rust:decoder|rust:trajectory|mlx32:text|mlx32:denoiser) ;;
  *) echo 'invalid part or control' >&2; exit 2 ;;
esac
# Keep failures from the file hasher visible even under POSIX sh.
digest() {
  hashes=$(shasum -a 256 "$@") || return 1
  printf '%s\n' "$hashes" | shasum -a 256
}
publish() {
  printf '%s\n' "$2" >"$1.tmp.$$"
  mv "$1.tmp.$$" "$1"
}
complete() {
  jq -es --arg name "$name" --arg part "$part" --arg model "$model" '
    (if $model=="qwen-image-2.1-turbo" then [range(8)] else [0,10,20,30,39] end
     | [ .[] | ("0"+tostring)[-2:] | ("denoiser_"+.),("scheduler_"+.) ]) as $steps |
    (if $part=="exact" then ["fp32_model_times"]
     elif $part=="decoder" then ["vae_decode"]
     elif $part=="text" then ["text_encoder"]
     elif $part=="denoiser" then $steps
     elif $part=="B" then $steps+["text_encoder","vae_decode"]
     else $steps+["text_encoder","vae_decode","final_image"] end) as $expected |
    all(.[]; .case==$name and .error==null and
      (if .stage==null then .timings!=null
       elif .stage=="exact" or .stage=="fp32_model_times" then .pass==true
       elif $part=="trajectory" then .within_rust==true
       elif $part=="A" or $part=="B" then .gate==$part
       else .teacher_pass==true end)) and
    ([.[] | .stage // empty] | sort) == ($expected+["exact"] | sort)
  ' "$report" >/dev/null
}
: "${RESUT_REFERENCE:?}"
ref=$RESUT_REFERENCE/$model
for name in ${3:-pear boat pitcher repairs native}; do
  case "$name" in pear|boat|pitcher|repairs|native) ;; *) exit 2 ;; esac
  for part in $parts; do
    report=$out/$name-$part.jsonl
    resources=${bin%/*}/Resut_ResutEngine.bundle
    set -- "$0" "$bin" "${bin%/*}/Resut_ResutMetal.bundle/Ops.metal" \
      "$resources/$model-tensor-roles.tsv" "$resources/qwen-image-assets.json" "$resources/qwen-image-turbo-assets.json" \
      "$ref/manifest.json" "$ref/fixtures.json" \
      "tests/fixtures/reference/$model-inputs.json" docs/validation/tolerances-qwen*.toml \
      "$ref/bf16/$name/tensors.safetensors" "$ref/fp32/$name/tensors.safetensors"
    if [ "$model" = qwen-image-2.1-turbo ]; then set -- "$@" "$ref/measurements.json"; fi
    case "$part" in text|denoiser|decoder|trajectory)
      "$bin" teacher-manifest | cmp - build/teacher/manifest.json
      set -- "$@" "$rust" build/teacher/manifest.json;;
    esac
    stamp=$(digest "$@")
    case "$part" in
      text|denoiser|decoder|trajectory)
        controls=
        for mode in rust mlx32; do
          if [ "$mode" = mlx32 ] && { [ "$part" = decoder ] || [ "$part" = trajectory ]; }; then continue; fi
          case "$only" in all|swift|"$mode") ;; *) continue ;; esac
          marker=$out/$name-$part-$mode.ok
          evidence() {
            digest "$out/$name/$part".*."$mode".bin "$out/$name/$part".*."$mode".json
          }
          if ! evidence_hash=$(evidence 2>/dev/null) || [ "$(cat "$marker" 2>/dev/null || :)" != "$stamp $evidence_hash" ]; then
            if [ "$only" = swift ]; then echo "run $name $part $mode first" >&2; exit 1; fi
            rm -f "$marker" "$report.ok"
            run "$rust" control "$model" "$name" "$part" "$mode"
            evidence_hash=$(evidence)
            publish "$marker" "$stamp $evidence_hash"
          fi
          if [ "$only" = all ] || [ "$only" = swift ]; then
            controls="$controls $evidence_hash"
          fi
        done
        case "$only" in rust|mlx32) continue ;; esac
        stamp="$stamp$controls" ;;
    esac
    outputs() {
      case "$part" in
        trajectory) digest "$report" "$out/$name/product.png" ;;
        A) digest "$report" "$out/$name/fp32.png" ;;
        *) digest "$report" ;;
      esac
    }
    if [ -s "$report" ] && [ -f "$report.ok" ] && report_hash=$(outputs) &&
      [ "$(cat "$report.ok")" = "$stamp $report_hash" ] && complete; then
      echo "already checked $name $part"
      continue
    fi
    rm -f "$report.ok"
    result=0
    run "$bin" verify --snapshot "$snapshot" --reference "$RESUT_REFERENCE" --case "$name" --stage "$part" >"$report.tmp.$$" || result=$?
    mv "$report.tmp.$$" "$report"
    cat "$report"
    if [ "$result" = 0 ] && complete; then
      report_hash=$(outputs)
      publish "$report.ok" "$stamp $report_hash"
    else
      status=1
    fi
  done
done
exit "${status:-0}"
