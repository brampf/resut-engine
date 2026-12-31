#!/bin/sh
set -eu
case ${1-} in wideout|split|*+*+*|w|fp32|attention32|ff32|strict|relaxed) ;; *) echo "usage: $0 wideout|split|*+*+*|w|fp32|attention32|ff32|strict|relaxed [pitcher|repairs]" >&2; exit 2;; esac
export RESUT_SNAPSHOT="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}/models--black-forest-labs--flux-3-image-klein/snapshots/3b767ff9b5261d71645e2ec49d87d298d955238d"
export RESUT_TEACHER_MODEL=flux3-image-klein RESUT_GPU_TESTS=1 RESUT_SWEEP="$1" RESUT_TEACHER_CASE="${2-pitcher}"
: "${RESUT_REFERENCE:?set to N1 root}" "${RESUT_GPU_LOCK:?}"
mkdir -p build/swift
nice tools/metal/xcrun -sdk macosx metal -std=metal4.0 -mmacosx-version-min=26.0 swift/Sources/ResutMetal/Flux.metal -o build/swift/flux3.metallib
sh swift/build.sh test --filter fluxBlock
