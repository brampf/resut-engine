#!/bin/sh
# One private endpoint and database. Never discover a daemon outside this root.
set -eu
umask 077
gpu=${RESUT_GPU_TESTS:-0}
if [ "$gpu" = 1 ] && [ "${1-}" != --locked ]; then
  exec lockf -k "$RESUT_GPU_LOCK" nice sh "$0" --locked
fi
s=build/swift/product/release/resut
r=build/baseline/resut
dev=build/swift/product/release/resut-dev
. swift/test-roots.sh
d=$dir
run() (
  if [ "$1" = "$r" ]; then name=rs; else name=sw; fi
  roots data "store-$name" "hub-$name"
  "$@"
)
cleanup() {
  if [ -e "$d/r/s" ]; then run "$s" stop --json >/dev/null || return; fi
  rm -rf "$d"
}
trap cleanup EXIT
pin=e7b7dc27f91deacad38e78976d1f2b499d76a294
if [ "$gpu" = 1 ]; then
  suffix=/models--black-forest-labs--FLUX.2-klein-4B/snapshots/$pin
  case "${snapshot:?set the pinned Hub snapshot path}" in
    /*"$suffix") readonly_hub="${snapshot%"$suffix"}";;
    *) echo 'expected an absolute pinned Hub snapshot path' >&2; exit 1;;
  esac
  test -d "$snapshot"
fi
jq '.width=512 | .height=512' tests/fixtures/g5c/pear.json >"$d/request"
start() {
  run "$1" start --json >"$d/status"
  jq -e '.state=="ready"' "$d/status" >/dev/null
  # The other CLI must observe the live daemon's exclusive endpoint lock.
  code=0
  readonly_hub= run "$2" model remove black-forest-labs/FLUX.2-klein-4B --revision "$pin" --partial --json >"$d/locked" || code=$?
  test "$code" = 4
  jq -e '.context.resource=="daemon_running"' "$d/locked" >/dev/null
  run "$2" status --json >"$d/peer"
  cmp "$d/status" "$d/peer"
  run "$2" capabilities --json >"$d/caps"
  run "$2" hardware --json >"$d/hardware"
  run "$2" job list --json >"$d/list"
  jq -e '.interfaces.ipc==[1] and any(.models[]; .model=="black-forest-labs/FLUX.2-klein-4B")' "$d/caps" >/dev/null
  jq -e '.reply.environment | .memory_bytes>0 and (.hardware|length)>0' "$d/hardware" >/dev/null
}
start "$s" "$r"
run "$s" model list --json >"$d/swift"
run "$r" model list --json >"$d/rust"
cmp "$d/swift" "$d/rust"
if [ "$gpu" != 1 ]; then
  code=0
  run "$r" generate --request "$d/request" >"$d/error" || code=$?
  test "$code" = 4
  jq -e '.code=="unavailable"' "$d/error" >/dev/null
  run "$r" stop --json
  exit
fi
run "$s" generate --request "$d/request" >"$d/result"
first=$(jq -er '.job_id' "$d/result")
id=$(jq -er '.outcome.outputs[0].id' "$d/result")
run "$r" generate --request "$d/request" --events jsonl >"$d/events"
jq -es --arg id "$id" '.[0].event.type=="queued" and map(.sequence)==[range(length)] and
  .[-1].event.result.outcome.outputs[0].id==$id' "$d/events" >/dev/null
run "$r" artifact inspect "$id" --json >"$d/artifact"
run "$s" artifact export "$id" --directory "$d" >"$d/export"
test "$(shasum -a 256 "$d/$id.png" | cut -d" " -f1)" = "$id"
jq '.parameters.steps=50' "$d/request" >"$d/long"
run "$r" generate --request "$d/long" --detach >"$d/submission"
job=$(jq -er '.job_id' "$d/submission")
run "$s" job cancel "$job" >"$d/cancel"
code=0
run "$r" job wait "$job" --events jsonl >"$d/wait" || code=$?
test "$code" = 6
jq -es '.[-1].event.result.outcome.state=="cancelled"' "$d/wait" >/dev/null
run "$r" stop --json
run "$dev" generate --snapshot "$snapshot" --receipts "$d/data" --request "$d/request" --out "$d/dev.png" --jobs 1
run "$dev" compare "$d/dev.png" "$d/$id.png" >"$d/diff"
jq -e '.max_absolute==0' "$d/diff"
start "$r" "$s"
run "$s" job wait "$first" >"$d/again"
cmp "$d/result" "$d/again"
run "$s" artifact inspect "$id" >"$d/again"
cmp "$d/artifact" "$d/again"
run "$s" generate --request "$d/request" >"$d/result"
last=$(jq -er '.job_id' "$d/result")
run "$s" stop --json
start "$s" "$r"
run "$r" job wait "$last" >"$d/again"
cmp "$d/result" "$d/again"
run "$s" artifact inspect "$(jq -er '.outcome.outputs[0].id' "$d/result")" >/dev/null
run "$s" stop --json
