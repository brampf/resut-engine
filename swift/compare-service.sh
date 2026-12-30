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
d=$(mktemp -d "$PWD/build/service.XXXXXX")
export RESUT_DATA_ROOT="$d/data" RESUT_MODEL_STORE_ROOT="$d/data" RESUT_RUNTIME_ROOT="$d/r" HF_HUB_CACHE="$d/hub"
unset RESUT_CONNECTIONS RESUT_WAITING_JOBS RESUT_MEMORY_BUDGET_BYTES
cleanup() {
  if [ -e "$d/r/s" ]; then "$s" stop --json >/dev/null || return; fi
  rm -rf "$d"
}
trap cleanup EXIT
pin=e7b7dc27f91deacad38e78976d1f2b499d76a294
if [ "$gpu" = 1 ]; then
  suffix=/models--black-forest-labs--FLUX.2-klein-4B/snapshots/$pin
  case "${RESUT_SNAPSHOT:?set the pinned Hub snapshot path}" in
    /*"$suffix") export HF_HUB_CACHE="${RESUT_SNAPSHOT%"$suffix"}";;
    *) echo 'expected an absolute pinned Hub snapshot path' >&2; exit 1;;
  esac
  test -d "$RESUT_SNAPSHOT"
fi
jq '.width=512 | .height=512' tests/fixtures/g5c/pear.json >"$d/request"
start() {
  "$1" start --json >"$d/status"
  jq -e '.state=="ready"' "$d/status" >/dev/null
  "$2" status --json >"$d/peer"
  cmp "$d/status" "$d/peer"
  "$2" capabilities --json >"$d/caps"
  "$2" hardware --json >"$d/hardware"
  "$2" job list --json >"$d/list"
  jq -e '.interfaces.ipc==[1] and any(.models[]; .model=="black-forest-labs/FLUX.2-klein-4B")' "$d/caps" >/dev/null
  jq -e '.reply.environment | .memory_bytes>0 and (.hardware|length)>0' "$d/hardware" >/dev/null
}
start "$s" "$r"
"$s" model list --json >"$d/swift"
"$r" model list --json >"$d/rust"
cmp "$d/swift" "$d/rust"
if [ "$gpu" != 1 ]; then
  code=0
  "$r" generate --request "$d/request" >"$d/error" || code=$?
  test "$code" = 4
  jq -e '.code=="unavailable"' "$d/error" >/dev/null
  "$r" stop --json
  exit
fi
"$s" generate --request "$d/request" >"$d/result"
first=$(jq -er '.job_id' "$d/result")
id=$(jq -er '.outcome.outputs[0].id' "$d/result")
"$r" generate --request "$d/request" --events jsonl >"$d/events"
jq -es --arg id "$id" '.[0].event.type=="queued" and map(.sequence)==[range(length)] and
  .[-1].event.result.outcome.outputs[0].id==$id' "$d/events" >/dev/null
"$r" artifact inspect "$id" --json >"$d/artifact"
"$s" artifact export "$id" --directory "$d" >"$d/export"
test "$(shasum -a 256 "$d/$id.png" | cut -d" " -f1)" = "$id"
jq '.parameters.steps=50' "$d/request" >"$d/long"
"$r" generate --request "$d/long" --detach >"$d/submission"
job=$(jq -er '.job_id' "$d/submission")
"$s" job cancel "$job" >"$d/cancel"
code=0
"$r" job wait "$job" --events jsonl >"$d/wait" || code=$?
test "$code" = 6
jq -es '.[-1].event.result.outcome.state=="cancelled"' "$d/wait" >/dev/null
"$r" stop --json
"$dev" generate --snapshot "$RESUT_SNAPSHOT" --receipts "$d/data" --request "$d/request" --out "$d/dev.png" --jobs 1
"$dev" compare "$d/dev.png" "$d/$id.png" >"$d/diff"
jq -e '.max_absolute==0' "$d/diff"
start "$r" "$s"
"$s" job wait "$first" >"$d/again"
cmp "$d/result" "$d/again"
"$s" artifact inspect "$id" >"$d/again"
cmp "$d/artifact" "$d/again"
"$s" generate --request "$d/request" >"$d/result"
last=$(jq -er '.job_id' "$d/result")
"$s" stop --json
start "$s" "$r"
"$r" job wait "$last" >"$d/again"
cmp "$d/result" "$d/again"
"$s" artifact inspect "$(jq -er '.outcome.outputs[0].id' "$d/result")" >/dev/null
"$s" stop --json
