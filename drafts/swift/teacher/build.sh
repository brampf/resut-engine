#!/bin/sh
set -eu
if [ "${1-}" != --locked ]; then
  exec lockf -k "$RESUT_GPU_LOCK" sh "$0" --locked
fi
sh swift/build.sh --locked test --filter teacherGraphTypes
. ./tools/native/env.sh
# Preserve the workspace's pinned (including yanked) offline resolution.
cp Cargo.lock drafts/swift/teacher/Cargo.lock
nice cargo build --offline --release -j 4 \
  --manifest-path drafts/swift/teacher/Cargo.toml --target-dir build/target
cp "$MLX_RS_METAL_PATH/mlx.metallib" build/target/release/
nice build/target/release/sw1-teacher lease-check

mkdir -p build/teacher
nice build/swift/product/release/resut-dev teacher-manifest >build/teacher/manifest.tmp
mv build/teacher/manifest.tmp build/teacher/manifest.json
