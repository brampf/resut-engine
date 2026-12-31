#!/bin/sh
set -eu
export RESUT_SNAPSHOT="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}/models--black-forest-labs--flux-3-image-klein/snapshots/3b767ff9b5261d71645e2ec49d87d298d955238d"
export RESUT_TEACHER_MODEL=flux3-image-klein RESUT_GPU_TESTS=1 RESUT_TEACHER_CASE=pitcher
: "${RESUT_REFERENCE:?set to N1 root}" "${RESUT_GPU_LOCK:?}"
export RESUT_SWEEP=${1:-bias}
root="$PWD/build/codex/flux3"
mkdir -p "$root"
export CLANG_MODULE_CACHE_PATH="$root/modules" SWIFTPM_MODULECACHE_OVERRIDE="$root/modules"
nice tools/metal/xcrun -sdk macosx metal -std=metal4.0 -mmacosx-version-min=26.0 swift/Sources/ResutMetal/Flux.metal -o "$root/flux3.metallib"
lockf -k "$RESUT_GPU_LOCK" nice swift test -c release --build-system native -j 4 --disable-sandbox \
  --scratch-path "$root/product" --cache-path "$root/cache" --config-path "$root/config" \
  --security-path "$root/security" --filter fluxBlock
