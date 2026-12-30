#!/bin/sh
# Use the Engine's SDK-qualified launcher and repository-local module cache.
set -eu
mkdir -p build/swift
exec lockf -k "$RESUT_GPU_LOCK" nice ./tools/metal/xcrun -sdk macosx metal \
    -std=metal4.0 -mmacosx-version-min=26.0 \
    drafts/swift/Sources/spike/Kernels.metal -o build/swift/spike.metallib
