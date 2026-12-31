#!/bin/sh
# Run from the checkout. Resume completed parts only with matching evidence.
set -eu
umask 077
model=flux3-image-klein
id=black-forest-labs/flux-3-image-klein
pin=3b767ff9b5261d71645e2ec49d87d298d955238d
hub=${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}
snapshot=$hub/models--black-forest-labs--flux-3-image-klein/snapshots/$pin
bin=build/swift/product/release/resut-dev
rust=build/target/release/sw1-teacher
out=build/sw6/$model
mkdir -p "$out"
run() { lockf -k "${RESUT_GPU_LOCK:?}" nice "$@"; }
digest() {
  hashes=$(shasum -a 256 "$@") || return 1
  printf '%s\n' "$hashes" | shasum -a 256
}
publish() {
  printf '%s\n' "$2" >"$1.tmp.$$"
  mv "$1.tmp.$$" "$1"
}
part=${1-}
choice=${RESUT_FLUX_PRODUCTS-}
case "$choice" in
  "") suffix= ;;
  strict|split) suffix=-$choice ;;
  *) echo 'expected RESUT_FLUX_PRODUCTS=strict or split' >&2; exit 2 ;;
esac
case "$part" in
  tune)
    group=${2-}
    case "$group" in bias|large) ;; *) exit 2;; esac
    RESUT_TUNE_FILE=$(mktemp "$PWD/$out/rows.XXXXXX")
    export RESUT_TUNE_FILE
    result=0
    sh drafts/swift/flux3/run.sh "$group" >"$out/$group.log" 2>&1 || result=$?
    mv "$RESUT_TUNE_FILE" "$out/$group.jsonl"
    cat "$out/$group.jsonl"
    if [ "$result" != 0 ]; then tail -12 "$out/$group.log" >&2; exit "$result"; fi
    if [ "$group" = large ]; then
      jq -es 'map(.variant)==["strict+graph","strict+fused","split+fused"] and
        all(.[]; .error==null and .total_ms>0 and .linear_ms>0 and .sdpa_ms>0)' "$out/$group.jsonl" >/dev/null
      exit
    fi
    jq -es '[.[]|select(.parts)|[.block,.variant]]|sort ==
      [[0,"corrected"],[0,"raw"],[27,"corrected"],[27,"raw"]]' "$out/$group.jsonl" >/dev/null
    exit ;;
  smoke|512|1024|2560)
    case "$part" in smoke) w=256; h=256;; 2560) w=2560; h=1440;; *) w=$part; h=$w;; esac
    jobs=${2:-1}
    case "$jobs" in *[!0-9]*|0*) exit 2;; esac
    if [ "$part" = 2560 ] && [ -z "$choice" ]; then choice=split; suffix=-auto; fi
    file=$out/$part-$jobs$suffix
    jq --arg id "$id" --arg pin "$pin" --argjson w "$w" --argjson h "$h" '
      .model=$id | .revision=$pin | .parameters={precision:"bf16"} |
      .width=$w | .height=$h' tests/fixtures/g5c/pear.json >"$file.json"
    stamp=$(digest "$0" swift/evidence.jq "$file.json" "$bin" "${bin%/*}"/Resut_ResutMetal.bundle/*.metal)
    valid_jobs() {
      jq -L swift -es --arg choice "${choice:-corrected}" --argjson n "$jobs" \
        --arg sha "$(shasum -a 256 "$file.png" | cut -d" " -f1)" '
        include "evidence";
        jobs($n;$sha) and (map(.flux_operand_gain)|unique|length)==1 and
        all(.[]; .products==$choice and calibrated($choice))' "$file.jsonl" >/dev/null
    }
    if [ -f "$file.ok" ] && hashes=$(digest "$file.jsonl" "$file.png") &&
      [ "$(cat "$file.ok")" = "$stamp $hashes" ] && valid_jobs; then
      cat "$file.jsonl"; exit
    fi
    rm -f "$file.ok"
    run "$bin" generate --snapshot "$snapshot" --request "$file.json" --out "$file.png" --jobs "$jobs" >"$file.jsonl"
    valid_jobs
    hashes=$(digest "$file.jsonl" "$file.png")
    publish "$file.ok" "$stamp $hashes"
    cat "$file.jsonl"; exit ;;
  exact|text|decoder|denoiser|trajectory) ;;
  *) echo 'expected tune, smoke, exact, text, decoder, denoiser, trajectory, 512, 1024 or 2560' >&2; exit 2;;
esac
case "$part" in denoiser|trajectory) ;; *) [ -z "$choice" ] || exit 2;; esac
only=${3:-all}
case "$only" in all|rust|mlx32|swift) ;; *) exit 2;; esac
complete() {
  jq -L swift -es --arg choice "${choice:-corrected}" --arg name "$name" --arg part "$part" '
    include "evidence";
    ($part=="text" or $part=="denoiser") as $teacher |
    ($part=="denoiser" or $part=="trajectory") as $products |
    (if $products then $choice else "fp32" end) as $path |
    (if $part=="exact" then [] elif $teacher then [$path,(if $products then "reference" else "fp32" end)]
     else [$path] end) as $runs |
    [4,8,12,15] as $rest |
    [([0]+$rest)[] | ("0"+tostring)[-2:] | ("denoiser_"+.),("scheduler_"+.)] as $pairs |
    (if $part=="exact" then [] elif $part=="text" then ["text_encoder"]
     elif $part=="decoder" then ["vae_decode"] elif $part=="denoiser" then $pairs
     else $pairs+["text_encoder","vae_decode","final_image"] end) as $expected |
    all(.[]; .case==$name and .error==null and
      (if .stage=="exact" then .pass==true and .checks==68
       elif .stage==null then .part==$part and (.timings|type=="object") and
         (.variant as $v | ($products|not) or (.timings|calibrated($v)))
       else .pass==true and .part==$part and .variant==$path and (.mlx32_vs_capture|distances) and
         (if $teacher then .capture.binding==false and (.capture.swift|distances) and
            (.capture.rust|distances) and (.capture.pass|type=="boolean") and
            all(.swift32,.mlx32; .binding==true and comparison(false))
          else .capture.binding==true and (.capture|comparison(false)) end) end)) and
    ([.[] | select(.stage==null) | .variant] | sort)==($runs|sort) and
    ([.[] | .stage // empty] | sort) == ($expected+["exact"] | sort)' "$report" >/dev/null
}
ref=${RESUT_REFERENCE:?}/$model
res=${bin%/*}
for name in ${2:-pear boat pitcher repairs}; do
  case "$name" in pear|boat|pitcher|repairs) ;; *) exit 2;; esac
  report=$out/$name-$part$suffix.jsonl
  stamp=$(digest "$0" swift/evidence.jq "$bin" "$res"/Resut_ResutMetal.bundle/*.metal \
    "$res/Resut_ResutEngine.bundle/$model-tensor-roles.tsv" "$res/Resut_ResutEngine.bundle/flux3-assets.json" \
    "$ref/manifest.json" "$ref/fixtures.json" tests/fixtures/reference/$model-inputs.json \
    docs/validation/tolerances-flux3.toml "$ref/bf16/$name/tensors.safetensors" "$ref/fp32/$name/tensors.safetensors")
  if [ "$part" != exact ]; then
    "$bin" teacher-manifest >"$report.build.$$"
    cmp "$report.build.$$" build/teacher/manifest.json
    rm "$report.build.$$"
    stamp="$stamp $(digest "$rust" build/teacher/manifest.json)"
    controls=
    for mode in rust mlx32; do
      case "$only" in all|swift|"$mode") ;; *) continue;; esac
      marker=$out/$name-$part-$mode.ok
      evidence() { digest "$out/$name/$part".*."$mode".bin "$out/$name/$part".*."$mode".json; }
      if ! hashes=$(evidence 2>/dev/null) || [ "$(cat "$marker" 2>/dev/null || :)" != "$stamp $hashes" ]; then
        if [ "$only" = swift ]; then echo "run $name $part $mode first" >&2; exit 1; fi
        rm -f "$marker" "$report.ok"
        run "$rust" control "$model" "$name" "$part" "$mode"
        hashes=$(evidence)
        publish "$marker" "$stamp $hashes"
      fi
      controls="$controls $hashes"
    done
    case "$only" in rust|mlx32) continue;; esac
    stamp="$stamp $controls"
  fi
  stamp="$stamp $choice"
  outputs() {
    if [ "$part" = trajectory ]; then digest "$report" "$out/$name/product$suffix.png"; else digest "$report"; fi
  }
  if [ -s "$report" ] && [ -f "$report.ok" ] && hashes=$(outputs) &&
    [ "$(cat "$report.ok")" = "$stamp $hashes" ] && complete; then
    echo "already checked $name $part$suffix"; continue
  fi
  rm -f "$report.ok"
  result=0
  run "$bin" verify --snapshot "$snapshot" --reference "$RESUT_REFERENCE" --case "$name" --stage "$part" >"$report.tmp.$$" || result=$?
  mv "$report.tmp.$$" "$report"
  cat "$report"
  if [ "$result" = 0 ] && complete; then
    hashes=$(outputs)
    publish "$report.ok" "$stamp $hashes"
  else status=1; fi
done
exit "${status:-0}"
