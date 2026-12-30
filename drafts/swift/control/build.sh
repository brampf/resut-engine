#!/bin/sh
set -eu
. ./tools/native/env.sh
# Preserve the workspace's pinned (including yanked) offline resolution.
cp Cargo.lock drafts/swift/control/Cargo.lock
lockf -k "$RESUT_GPU_LOCK" nice cargo build --offline --release -j 4 \
  --manifest-path drafts/swift/control/Cargo.toml --target-dir build/target
cp "$MLX_RS_METAL_PATH/mlx.metallib" build/target/release/
