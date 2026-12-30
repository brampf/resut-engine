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
  exact|text|decoder|denoiser|A|B|trajectory|sweep|rounded|attention32) parts=$2 ;;
  *) echo 'expected smoke, exact, stages, text, denoiser, decoder, A, B, C, trajectory, sweep, rounded, attention32, 512, 1024 or 2560' >&2; exit 2 ;;
esac
: "${RESUT_REFERENCE:?}"
for name in ${3:-pear boat pitcher repairs native}; do
  case "$name" in pear|boat|pitcher|repairs|native) ;; *) exit 2 ;; esac
  for part in $parts; do
    report=$out/$name-$part.jsonl
    set -- "$bin" "$RESUT_REFERENCE/$model/manifest.json" docs/validation/tolerances-qwen*.toml
    case "$part" in text|denoiser|decoder|trajectory)
      "$bin" teacher-manifest | cmp - build/teacher/manifest.json
      set -- "$@" "$rust" build/teacher/manifest.json "$RESUT_REFERENCE/$model/fixtures.json";;
    esac
    stamp=$(shasum -a 256 "$@" | shasum -a 256)
    case "$part" in
      text|denoiser|decoder|trajectory)
        for mode in rust mlx32; do
          if [ "$mode" = mlx32 ] && { [ "$part" = decoder ] || [ "$part" = trajectory ]; }; then continue; fi
          marker=$out/$name-$part-$mode.ok
          evidence() {
            shasum -a 256 "$out/$name/$part".*."$mode".bin "$out/$name/$part".*."$mode".json 2>/dev/null | shasum -a 256
          }
          if [ "$(cat "$marker" 2>/dev/null || :)" != "$stamp $(evidence)" ]; then
            run "$rust" control "$model" "$name" "$part" "$mode"
            echo "$stamp $(evidence)" >"$marker"
          fi
          stamp="$stamp $(evidence)"
        done ;;
    esac
    if [ -s "$report" ] && [ "$(cat "$report.ok" 2>/dev/null || :)" = "$stamp" ]; then
      echo "already checked $name $part"
      continue
    fi
    result=0
    run "$bin" verify --snapshot "$snapshot" --reference "$RESUT_REFERENCE" --case "$name" --stage "$part" >"$report.tmp" || result=$?
    mv "$report.tmp" "$report"
    cat "$report"
    if [ "$result" = 0 ]; then echo "$stamp" >"$report.ok"; else status=$result; fi
  done
done
exit "${status:-0}"
