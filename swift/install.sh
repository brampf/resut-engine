#!/bin/sh
# Publish a complete release into a new directory on the destination volume.
set -eu
[ "$#" = 1 ] && [ -n "$1" ] || { echo "usage: sh swift/install.sh DIR" >&2; exit 2; }
# Serialize with swift/build.sh when using the documented build environment.
if [ -n "${RESUT_GPU_LOCK:-}" ]; then
  exec lockf -k "$RESUT_GPU_LOCK" env -u RESUT_GPU_LOCK sh "$0" "$@"
fi
unset CDPATH
case "$1" in /*) dest=$1;; *) dest=$PWD/$1;; esac
[ ! -e "$dest" ] && [ ! -L "$dest" ] || { echo "destination exists" >&2; exit 1; }
src="$PWD/build/swift/product/release"
stage=$(mktemp -d "$(dirname "$dest")/.resut.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
trap 'exit 1' HUP INT TERM
for bin in resut resutd; do
  test -x "$src/$bin"
  cp -p "$src/$bin" "$stage/"
done
cp "$src/resut.build-info" "$stage/"
for target in Contracts Engine Metal Models; do
  bundle="Resut_Resut$target.bundle"
  test -d "$src/$bundle"
  cp -R "$src/$bundle" "$stage/"
done
"$stage/resut" --version >/dev/null
# An ordinary mv could nest the release inside a concurrently created directory.
CLANG_MODULE_CACHE_PATH="$PWD/build/swift/product/modules" xcrun swift - "$stage" "$dest" <<'SWIFT'
import Darwin
if renamex_np(CommandLine.arguments[1], CommandLine.arguments[2], UInt32(RENAME_EXCL)) != 0 {
  perror("install")
  exit(1)
}
SWIFT
