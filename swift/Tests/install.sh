#!/bin/sh
set -eu
unset CDPATH
sh swift/Tests/build-identity.sh
for key in $(env | sed -nE 's/^((RESUT|HF)_[a-zA-Z0-9_]+)=.*/\1/p'); do unset "$key"; done
installer="$PWD/swift/install.sh"
root=$PWD
tmp=$(mktemp -d "$root/build/install.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
dest="$tmp/Engine release"
sh "$installer" "$dest"
test -x "$dest/resutd"
test "$(ls -A "$dest" | wc -l)" -eq 7
for item in resut resutd resut.build-info Resut_ResutContracts.bundle Resut_ResutEngine.bundle Resut_ResutMetal.bundle Resut_ResutModels.bundle; do
  diff -r "build/swift/product/release/$item" "$dest/$item"
done
(cd "$tmp" && "$dest/resut" --version | grep -q '"engine_version"')
expected=$(shasum -a 256 Package.swift | cut -d' ' -f1)
actual=$(cd "$tmp" && "$dest/resut" --version --json | plutil -extract cargo_lock_sha256 raw -)
test "$actual" = "$expected"
# Exercise resource loading outside the checkout with an empty private store.
mkdir "$tmp/data" "$tmp/hub" "$tmp/r"
(cd "$tmp" && env -i HOME="$tmp" TMPDIR="$tmp" PATH="$PATH" RESUT_DATA_ROOT="$tmp/data" \
  RESUT_RUNTIME_ROOT="$tmp/r" HF_HUB_CACHE="$tmp/hub" "$dest/resut" model list \
  --store-root "$tmp/store" --json >list.json)
grep -q 'FLUX.2-klein-4B' "$tmp/list.json"
# Prompt counting is local, with a bounded UTF-8 input stream and no prompt argument.
(
  cd "$tmp"
  export RESUT_DATA_ROOT="$tmp/data" RESUT_RUNTIME_ROOT="$tmp/r" HF_HUB_CACHE="$tmp/hub"
  "$dest/resut" --help | grep -q 'resut prompt count --model MODEL --revision SHA'
  check_error() {
    expected=$1
    code=$2
    shift 2
    status=0
    "$dest/resut" prompt count "$@" >error.json 2>diagnostic || status=$?
    test "$status" = "$expected"
    test "$(plutil -extract code raw error.json)" = "$code"
    if grep -q private-description error.json diagnostic; then exit 1; fi
  }
  set -- --revision e7b7dc27f91deacad38e78976d1f2b499d76a294 --store-root "$tmp/store" --json
  check_error 3 unsupported_capability --model example/unknown "$@" </dev/null
  set -- --model black-forest-labs/FLUX.2-klein-4B "$@"
  check_error 2 invalid_input "$@" private-description </dev/null
  check_error 2 invalid_input "$@" --model example/duplicate </dev/null
  printf 'private-description\377' | check_error 2 invalid_input "$@"
  head -c 65537 /dev/zero | check_error 7 size_limit_exceeded "$@"
  head -c 65536 /dev/zero | check_error 4 unavailable "$@"
)
if sh "$installer" "$dest" 2>/dev/null; then exit 1; fi
ln -s "$tmp/absent" "$tmp/link"
if sh "$installer" "$tmp/link" 2>/dev/null; then exit 1; fi
# A missing bundle must leave no partially installed directory.
mkdir -p "$tmp/build/swift/product/release"
for item in "$dest"/*; do
  case "$item" in *Models.bundle) continue;; esac
  cp -R "$item" "$tmp/build/swift/product/release/"
done
if (cd "$tmp" && sh "$installer" "$tmp/incomplete"); then exit 1; fi
test ! -e "$tmp/incomplete"
