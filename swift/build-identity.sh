#!/bin/sh
set -eu

# Only use Git at this checkout's root. A linked worktree has a .git file.
if [ -e .git ] && [ "$(git rev-parse --show-toplevel 2>/dev/null)" = "$(pwd -P)" ] &&
   commit=$(git rev-parse --verify HEAD 2>/dev/null); then
  echo "$commit"
  if status=$(git status --porcelain) && [ -z "$status" ]; then echo clean; else echo dirty; fi
elif commit=$(LC_ALL=C awk '
  END {
    if (NR != 1 || length($0) != 40 || /[^0-9a-f]/) exit 1
    print
  }
' swift/commit.txt 2>/dev/null); then
  echo "$commit"
  echo clean
else
  echo 'Warning: the build commit is unknown.' >&2
  echo 0000000000000000000000000000000000000000
  echo dirty
fi
