#!/bin/sh
# Run from the checkout. Controls are shared across product choices.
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
export RESUT_FLUX_PRODUCTS=${RESUT_FLUX_PRODUCTS:-relaxed}
choice=$RESUT_FLUX_PRODUCTS
case "$choice" in *[!a-z0-9+]*) exit 2;; esac
part=${1-}
case "$part" in
  smoke|512|1024|2560)
    case "$part" in smoke) w=256; h=256;; 2560) w=2560; h=1440;; *) w=$part; h=$w;; esac
    file=$out/$part-$choice
    jq --arg id "$id" --arg pin "$pin" --argjson w "$w" --argjson h "$h" '
      .model=$id | .revision=$pin | .parameters={precision:"bf16"} |
      .width=$w | .height=$h' tests/fixtures/g5c/pear.json >"$file.json"
    run "$bin" generate --snapshot "$snapshot" --request "$file.json" --out "$file.png" --jobs "${2:-1}" >"$file.jsonl"
    cat "$file.jsonl"; exit ;;
  sweep)
    for variant in ${3:-w wideout split relaxed wideout+mpp+wideout split+mpp+wideout fp32}; do
      RESUT_FLUX_PRODUCTS=$variant sh "$0" denoiser "${2:-pear}" || status=1
    done
    exit "${status:-0}" ;;
  exact|text|decoder|denoiser|trajectory) ;;
  *) echo 'expected smoke, exact, text, decoder, denoiser, trajectory, sweep, 512, 1024 or 2560' >&2; exit 2;;
esac
only=${3:-all}
case "$only" in all|rust|mlx32|swift) ;; *) exit 2;; esac
digest() {
  hashes=$(shasum -a 256 "$@") || return 1
  printf '%s\n' "$hashes" | shasum -a 256
}
publish() {
  printf '%s\n' "$2" >"$1.tmp.$$"
  mv "$1.tmp.$$" "$1"
}
complete() {
  jq -es --arg name "$name" --arg part "$part" '
    [4,8,12,15] as $rest |
    [([0]+$rest)[] | ("0"+tostring)[-2:] | ("denoiser_"+.),("scheduler_"+.)] as $pairs |
    (if $part=="exact" then [] elif $part=="text" then ["text_encoder"]
     elif $part=="decoder" then ["vae_decode"] elif $part=="denoiser" then $pairs
     else $pairs+["text_encoder","vae_decode","final_image"] end) as $expected |
    all(.[]; .case==$name and .error==null and
      (if .stage=="exact" then .pass==true and .checks==68
       elif .stage==null then .timings!=null and .part==$part
       else .pass==true and .part==$part end)) and
    ([.[] | .stage // empty] | sort) == ($expected+["exact"] | sort)' "$report" >/dev/null
}
ref=${RESUT_REFERENCE:?}/$model
res=${bin%/*}
for name in ${2:-pear boat pitcher repairs}; do
  case "$name" in pear|boat|pitcher|repairs) ;; *) exit 2;; esac
  report=$out/$name-$part-$choice.jsonl
  stamp=$(digest "$0" "$bin" "$res"/Resut_ResutMetal.bundle/*.metal \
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
    if [ "$part" = trajectory ]; then digest "$report" "$out/$name/product.png"; else digest "$report"; fi
  }
  if [ -s "$report" ] && [ -f "$report.ok" ] && hashes=$(outputs) &&
    [ "$(cat "$report.ok")" = "$stamp $hashes" ] && complete; then
    echo "already checked $name $part $choice"; continue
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
