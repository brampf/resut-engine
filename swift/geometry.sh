#!/bin/sh
# One short generation per lock. Optional argument selects a single geometry.
set -eu
: "${RESUT_SNAPSHOT:?}" "${RESUT_GPU_LOCK:?}"
case "${1-}" in ""|304x432|256x2560|2560x256) ;; *) echo "unknown geometry" >&2; exit 2;; esac
dev=build/swift/product/release/resut-dev
mkdir -p build/swift/geometry
for size in 304x432 256x2560 2560x256; do
  if [ "$#" -gt 0 ] && [ "$1" != "$size" ]; then continue; fi
  path=build/swift/geometry/$size
  jq --argjson w "${size%x*}" --argjson h "${size#*x}" \
    '.width=$w | .height=$h | .parameters.steps=2' tests/fixtures/g5c/pear.json >"$path.json"
  lockf -k "$RESUT_GPU_LOCK" nice "$dev" generate --request "$path.json" \
    --snapshot "$RESUT_SNAPSHOT" --receipts "${RESUT_RECEIPTS:-build/swift-receipts}" \
    --out "$path.png" --jobs 1
done
