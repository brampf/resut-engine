#!/bin/sh
set -eu
unset CDPATH
identity="$PWD/swift/build-identity.sh"
tmp=$(mktemp -d "$PWD/build/identity.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT

check() {
  sh "$identity" >"$tmp/actual" 2>"$tmp/error"
  printf '%s\n' "$1" "$2" | diff - "$tmp/actual"
  if [ "$#" = 3 ]; then
    printf '%s\n' "$3" | diff - "$tmp/error"
  else
    test ! -s "$tmp/error"
  fi
}

# Exercise the real checkout, including linked worktrees, when available.
if [ -e .git ] && head=$(git rev-parse --verify HEAD 2>/dev/null); then
  if [ -n "$(git status --porcelain)" ]; then state=dirty; else state=clean; fi
  check "$head" "$state"
  grep -Fxq '$Format:%H$' swift/commit.txt
  git check-attr export-subst -- swift/commit.txt | grep -q 'export-subst: set$'
fi

# An unpacked archive must ignore the repository enclosing this directory.
cd "$tmp"
mkdir swift
hash=0123456789abcdef0123456789abcdef01234567
echo "$hash" >swift/commit.txt
check "$hash" clean
unknown=0000000000000000000000000000000000000000
warning='Warning: the build commit is unknown.'
for invalid in '$Format:%H$' "${hash%?}" "${hash}a" "A${hash#?}"; do
  echo "$invalid" >swift/commit.txt
  check "$unknown" dirty "$warning"
done
printf '%s\n' "$hash" extra >swift/commit.txt
check "$unknown" dirty "$warning"
rm swift/commit.txt
# Also exercise the original failure with no discoverable repository.
GIT_CEILING_DIRECTORIES="${tmp%/*}" check "$unknown" dirty "$warning"
