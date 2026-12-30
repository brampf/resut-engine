#!/bin/sh
set -eu
# Teacher tools hold the same lock across the entire build or evidence pair.
if [ "${1-}" != --locked ]; then
  exec lockf -k "$RESUT_GPU_LOCK" sh "$0" --locked "$@"
fi
shift
root="$PWD/build/swift/product"
mkdir -p "$root"
export CLANG_MODULE_CACHE_PATH="$root/modules" SWIFTPM_MODULECACHE_OVERRIDE="$root/modules"
command=${1:-build}
if [ "$#" -gt 0 ]; then shift; fi
exec nice swift "$command" -c release --build-system native -debug-info-format none -j 4 --disable-sandbox \
  --scratch-path "$root" --cache-path "$root/cache" \
  --config-path "$root/config" --security-path "$root/security" "$@"
