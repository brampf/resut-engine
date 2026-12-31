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
if [ "$command" = test ]; then
  for key in $(env | sed -nE 's/^((RESUT|HF)_[a-zA-Z0-9_]+)=.*/\1/p'); do
    case "$key" in RESUT_LOOPBACK_TESTS|RESUT_GPU_TESTS|RESUT_SNAPSHOT|RESUT_CAST_TEST|RESUT_SWEEP|RESUT_TEACHER_MODEL|RESUT_TEACHER_STAGE|RESUT_TEACHER_CASE|RESUT_REFERENCE|RESUT_TEACHER_RUN|RESUT_TUNE_FILE) continue;; esac
    unset "$key"
  done
fi
nice swift "$command" -c release --build-system native -debug-info-format none -j 4 --disable-sandbox \
  --scratch-path "$root" --cache-path "$root/cache" \
  --config-path "$root/config" --security-path "$root/security" "$@"

# Preserve the build's identity when the CLI runs outside the checkout.
if [ -x "$root/release/resut" ] && [ "$command" != clean ]; then
  {
    git rev-parse HEAD
    if [ -n "$(git status --porcelain)" ]; then echo dirty; else echo clean; fi
    xcrun swift --version 2>/dev/null | head -1
    shasum -a 256 Package.swift | cut -d" " -f1
  } >"$root/release/resut.build-info.tmp"
  mv "$root/release/resut.build-info.tmp" "$root/release/resut.build-info"
fi
