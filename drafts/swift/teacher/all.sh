#!/bin/sh
# Run from the checkout root. Each pair and each full verification owns one lock.
set -eu
: "${RESUT_SNAPSHOT:?}" "${RESUT_REFERENCE:?}" "${RESUT_GPU_LOCK:?}"
tools=drafts/swift/teacher
. "$tools/model.sh"
mkdir -p "$root"
sh "$tools/build.sh" >&2
failed=0
for stage in $stages; do
  for name in pear boat pitcher; do
    dir="$root/$name/$stage"
    mkdir -p "$dir"
    if sh "$tools/table.sh" "$name" "$stage" >/dev/null 2>&1; then
      status=cached
    elif sh "$tools/run.sh" "$name" "$stage" > /dev/null 2>"$dir/run.log"; then
      status=passed
    else
      status="FAILED ($dir/run.log)"
      failed=1
    fi
    echo "$name $stage $status"
  done
done
if sh "$tools/table.sh" >"$root/closest.md"; then
  cat "$root/closest.md"
else
  failed=1
fi
for name in pear boat pitcher; do
  out="$root/verify-$name.jsonl"
  lockf -k "$RESUT_GPU_LOCK" nice build/target/release/sw1-teacher control \
    "${RESUT_TEACHER_MODEL:-flux2-klein-4b}" "$name" trajectory rust || failed=1
  if lockf -k "$RESUT_GPU_LOCK" nice build/swift/product/release/resut-dev verify \
    --snapshot "$RESUT_SNAPSHOT" --reference "$RESUT_REFERENCE" --case "$name" >"$out"; then
    echo "verify $name passed ($out)"
  else
    echo "verify $name FAILED ($out)"
    failed=1
  fi
done
exit "$failed"
