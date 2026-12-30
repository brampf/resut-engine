#!/bin/sh
set -eu
root="$PWD/build/swift"
mkdir -p "$root"
export CLANG_MODULE_CACHE_PATH="$root/modules" SWIFTPM_MODULECACHE_OVERRIDE="$root/modules"
exec lockf -k "$RESUT_GPU_LOCK" nice swift "${1:-build}" -c release --build-system native -debug-info-format none -j 4 --disable-sandbox \
  --package-path drafts/swift --scratch-path "$root" --cache-path "$root/cache" \
  --config-path "$root/config" --security-path "$root/security"
