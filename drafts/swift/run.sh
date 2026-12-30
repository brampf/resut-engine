#!/bin/sh
# Run from the repository root. Stop at the first incorrect or failed case.
set -eu
: "${RESUT_GPU_LOCK:?set the shared lock path}"
spike=build/swift/release/spike
control=build/target/release/sw0-control
archive=build/swift/pipelines.bin
run() { lockf -k "$RESUT_GPU_LOCK" "$@"; }
pair() {
    run "$spike" "$@" --library=build/swift/spike.metallib
    if [ "${SWIFT_ONLY:-0}" != 1 ]; then run "$control" "$@"; fi
}
run "$spike" selftest --library=build/swift/spike.metallib
run "$spike" selftest --archive="$archive"
run "$spike" selftest --archive="$archive"
pair text 512
pair attention 1536
pair conv 128
pair down 1536
pair up 1536
pair attention 4608
pair down 4608
pair conv 1024
pair up 4608
pair down 14912
pair up 14912
pair attention 14912
snapshot=e7b7dc27f91deacad38e78976d1f2b499d76a294
hub=${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}
file="$hub/models--black-forest-labs--FLUX.2-klein-4B/snapshots/$snapshot/transformer/diffusion_pytorch_model.safetensors"
for route in mmap pread; do
    run "$spike" load "$route" "${1:-$file}" --library=build/swift/spike.metallib
done
