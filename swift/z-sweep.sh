#!/bin/sh
# One GPU lock per invocation. Resume only completed outputs from these binaries.
set -eu
umask 077
: "${RESUT_GPU_LOCK:?}"
if [ "$1" = build ]; then exec sh drafts/swift/teacher/build.sh; fi
if [ "$1" != --locked ]; then exec lockf -k "$RESUT_GPU_LOCK" sh "$0" --locked "$@"; fi
shift
: "${RESUT_REFERENCE:?set the G3a root}"
export RESUT_TEACHER_MODEL=z-image-turbo RESUT_TEACHER_CASE="$2" RESUT_TEACHER_STAGE="$1"
export RESUT_SNAPSHOT="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}/models--Tongyi-MAI--Z-Image-Turbo/snapshots/f332072aa78be7aecdf3ee76d5c247082da564a6"
case "$2" in pear|boat|pitcher) ;; *) exit 2;; esac
base=build/sw4/control
dir=$base/$2
tool=build/target/release/sw1-teacher
id=$(shasum -a 256 "$tool" build/swift/product/release/*.xctest/Contents/MacOS/*)
if [ -d "$base" ] && [ "$(cat "$base/id")" != "$id" ]; then mv "$base" "$base-$(uuidgen)"; fi
mkdir -p "$dir"
echo "$id" >"$base/id"
case "$1" in
 rust|original|rounded)
  if [ ! -f "$dir/$1/done" ]; then
    unset MLX_ENABLE_TF32
    if [ "$1" != rust ]; then export MLX_ENABLE_TF32=0; fi
    nice "$tool" "$2" trajectory "$1"
    touch "$dir/$1/done"
  fi
  exit ;;
 step) variants="core qk attention solver text16 time16 caption16 final textQK textQK+qk+solver+final qkProduct textProduct textAttention solver+final qk+attention qk+solver+final" ;;
 full)
  for m in rust original rounded; do test -f "$dir/$m/done" || { echo "run $m $2 first" >&2; exit 1; }; done
  best=$(jq -sr 'group_by(.variant) | map(select(length==2 and .[0].variant!="core") |
    {v:.[0].variant,d:(map(.stages.denoiser_00.swift.cosine_distance)|.[0]*.[1])}) |
    sort_by(.d) | if length<2 then error("run step pear and step boat") else .[:2][].v end' \
    "$base"/pear/step/*.json "$base"/boat/step/*.json)
  variants="core $best" ;;
 *) exit 2 ;;
esac
out=$dir/$1
mkdir -p "$out"
todo=
for v in $variants; do
  if [ ! -s "$out/$v.json" ]; then todo="${todo:+$todo,}$v"; fi
done
if [ -n "$todo" ]; then
  RESUT_GPU_TESTS=1 RESUT_SWEEP="$todo" sh swift/build.sh --locked test --skip-build --filter zSweep >&2
fi
for v in $variants; do
  jq -c '{case,variant,worst_ratio,fp32_cosine_geomean,first:.stages.denoiser_00.swift.cosine_distance,gpu_ms,max_sampled_metal_bytes}' "$out/$v.json"
done
