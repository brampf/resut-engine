#!/bin/sh
# Run from the checkout root. The input snapshot and G3a are read-only.
set -eu
umask 077
: "${RESUT_GPU_LOCK:?}"
bin=build/swift/product/release/resut-dev
pin=f332072aa78be7aecdf3ee76d5c247082da564a6
z="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}/models--Tongyi-MAI--Z-Image-Turbo/snapshots/$pin"
out=build/sw4
mkdir -p "$out"
run() { lockf -k "$RESUT_GPU_LOCK" nice "$bin" "$@"; }
validate() {
  jq -L swift -es --argjson n "$2" --arg sha "$(shasum -a 256 "$out/$1.png" | cut -d" " -f1)" \
    'include "evidence"; jobs($n;$sha)' "$out/$1.jsonl" >/dev/null
}
generate() {
  jq --arg pin "$pin" --argjson w "$1" --argjson h "$2" '
    .model="Tongyi-MAI/Z-Image-Turbo" | .revision=$pin | .parameters={precision:"bf16"} |
    .width=$w | .height=$h' tests/fixtures/g5c/pear.json >"$out/$4.json"
  run generate --request "$out/$4.json" --snapshot "$z" --out "$out/$4.png" --jobs "$3" >"$out/$4.jsonl"
  validate "$4" "$3"
  cat "$out/$4.jsonl"
}
case "$1" in
  smoke) generate 256 256 1 smoke ;;
  stages)
    : "${RESUT_REFERENCE:?set the G3a artifact root}"
    export RESUT_TEACHER_MODEL=z-image-turbo RESUT_SNAPSHOT="$z"
    sh drafts/swift/teacher/all.sh ;;
  noise)
    lockf -k "$RESUT_GPU_LOCK" nice build/target/release/sw1-teacher noise
    run noise-check build/z-noise.bin ;;
  exact|trajectory)
    status=0
    for name in pear boat pitcher; do
      if [ "$1" = trajectory ]; then
        lockf -k "$RESUT_GPU_LOCK" nice build/target/release/sw1-teacher control \
          z-image-turbo "$name" trajectory rust || status=$?
      fi
      run verify --snapshot "$z" --reference "${RESUT_REFERENCE:?}" --case "$name" --stage "$1" >"$out/$name-$1.jsonl" || status=$?
      cat "$out/$name-$1.jsonl"
    done
    exit "$status" ;;
  512|1024) generate "$1" "$1" 3 "$1" ;;
  2560) generate 2560 1440 2 qhd ;;
  *) echo 'expected smoke, noise, exact, stages, trajectory, 512, 1024 or 2560' >&2; exit 2 ;;
esac
