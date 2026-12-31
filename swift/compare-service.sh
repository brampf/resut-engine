#!/bin/sh
# One private endpoint and database. Never discover a daemon outside this root.
set -eu
umask 077
gpu=${RESUT_GPU_TESTS:-0}
if [ "$gpu" = 1 ] && [ "${1-}" != --locked ]; then
  exec lockf -k "$RESUT_GPU_LOCK" nice sh "$0" --locked
fi
s=build/swift/product/release/resut
r=${RUST_RESUT:-build/baseline/resut}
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
lifecycle() {
  run "$1" maintenance drain --json >"$d/draining"
  jq -e '.state=="draining"' "$d/draining" >/dev/null
  run "$2" maintenance health --json >"$d/peer"
  cmp "$d/draining" "$d/peer"
  run "$2" maintenance resume --json >"$d/ready"
  run "$1" maintenance status --json >"$d/peer"
  cmp "$d/ready" "$d/peer"
  jq -e '.state=="ready"' "$d/ready" >/dev/null
  # The peer CLI owns the lease. Its lifetime is bounded even on test failure.
  : >"$d/grant"
  run "$2" measurement lock check --ttl-seconds 3 --json >"$d/grant" &
  owner=$!
  for tick in $(jot 100); do
    if [ -s "$d/grant" ]; then break; fi
    sleep .02
  done
  run "$1" status --json >"$d/peer"
  cmp "$d/grant" "$d/peer"
  jq -e '.measurement_lease.holder=="check"' "$d/peer" >/dev/null
  code=0
  run "$1" measurement lock conflict --ttl-seconds 1 --json >"$d/conflict" || code=$?
  test "$code" = 4
  jq -e '.code=="unavailable" and .retryable' "$d/conflict" >/dev/null
  wait "$owner"
  run "$2" status --json >"$d/peer"
  cmp "$d/ready" "$d/peer"
}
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
  lifecycle "$1" "$2"
  run "$2" capabilities --json >"$d/caps"
  if [ "$gpu" != 1 ]; then
    # Compare every shared model field on empty stores, including optional values.
    jq -S 'del(.engine) | .models |= map(select(.model=="black-forest-labs/FLUX.2-klein-4B"
      or .model=="Tongyi-MAI/Z-Image-Turbo" or (.model|startswith("Qwen/"))))' "$d/caps" >"$d/current"
    if [ "$1" = "$s" ]; then cp "$d/current" "$d/expected"; else diff -u "$d/expected" "$d/current"; fi
  fi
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
  start "$r" "$s"
  run "$s" stop --json
  exit
fi
# Sample this daemon only. The endpoint and history lock are unique to this run.
pid=$(lsof -t "$d/data/jobs.lock")
case "$pid" in ''|*[!0-9]*) exit 1;; esac
xcrun clang -fmodules-cache-path="$d/modules" -x c -o "$d/usage" - <<'C'
#include <libproc.h>
#include <stdio.h>
#include <stdlib.h>
int main(int argc, char **argv) {
  struct rusage_info_v4 usage;
  if (argc != 3 || proc_pid_rusage(atoi(argv[1]), RUSAGE_INFO_V4, (rusage_info_t *)&usage)) return 1;
  printf("{\"geometry\":\"%s\",\"phys_footprint_bytes\":%llu,\"peak_footprint_bytes\":%llu}\n",
         argv[2], (unsigned long long)usage.ri_phys_footprint,
         (unsigned long long)usage.ri_lifetime_max_phys_footprint);
}
C
# Fresh data root, after model list and before loading. Verification alone
# must fit the 512² workspace allowance, without the resident weight charge.
limit=$((2 * 1024 * 1024 * 1024 + 3072 * 512 * 512))
"$d/usage" "$pid" first_verification >"$d/verification"
cat "$d/verification"
jq -e --argjson limit "$limit" '.peak_footprint_bytes < $limit' "$d/verification" >/dev/null
cancel_at() {
  run "$s" generate --request "$1" --events jsonl >"$d/progress" &
  client=$!
  for tick in $(jot 1200); do
    if jq -er "select($2) | .job_id" "$d/progress" >"$d/seen" 2>/dev/null; then break; fi
    kill -0 "$client" 2>/dev/null || break
    sleep 0.02
  done
  test -s "$d/seen"
  run "$s" job cancel "$(head -1 "$d/seen")" >"$d/cancel"
  jq -e '.reply.job.state=="cancelling"' "$d/cancel" >/dev/null
  code=0
  wait "$client" || code=$?
  test "$code" = 6
  jq -es "map(select(.event.type==\"progress\")) | last | $2" "$d/progress" >/dev/null
  jq -es '.[-1].event.result.outcome.state=="cancelled"' "$d/progress" >/dev/null
}
cancel_at "$d/request" '.event.stage=="model_load"'
run "$s" generate --request "$d/request" >"$d/result"
"$d/usage" "$pid" 512x512
jq -e '.outcome.measurements | any(.metric=="stage_duration_ns" and .stage=="denoising_step_01") and any(.metric=="metal_allocated_bytes")' "$d/result" >/dev/null
jq '.width=768' "$d/request" >"$d/wide"
run "$s" generate --request "$d/wide" >"$d/wideresult"
"$d/usage" "$pid" 768x512
run "$s" generate --request "$d/request" >"$d/before-switch"
"$d/usage" "$pid" klein-before-switch
jq '.model="Tongyi-MAI/Z-Image-Turbo" | .revision="f332072aa78be7aecdf3ee76d5c247082da564a6" | .parameters={precision:"bf16"}' "$d/request" >"$d/z"
run "$s" generate --request "$d/z" --events jsonl >"$d/z-events"
jq -es '.[-1].event.result.outcome.state=="succeeded"' "$d/z-events" >/dev/null
"$d/usage" "$pid" z-image
first=$(jq -er '.job_id' "$d/result")
id=$(jq -er '.outcome.outputs[0].id' "$d/result")
run "$r" generate --request "$d/request" --events jsonl >"$d/events"
jq -es --arg id "$id" '.[0].event.type=="queued" and map(.sequence)==[range(length)] and
  .[-1].event.result.outcome.outputs[0].id==$id' "$d/events" >/dev/null
"$d/usage" "$pid" klein-after-switch
# Force publication to fail without modifying any weights. Restore the object
# before checking that the next request loads a fresh adapter.
inside "$d/data/objects"
mv "$d/data/objects/$id.png" "$d/saved"
: >"$d/data/objects/$id.png"
code=0
run "$s" generate --request "$d/request" >"$d/failed" || code=$?
mv "$d/saved" "$d/data/objects/$id.png"
test "$code" = 7
jq -e '.outcome.error.code=="resource_refused"' "$d/failed" >/dev/null
run "$s" generate --request "$d/request" --events jsonl >"$d/reload"
jq -es --arg id "$id" 'any(.event.stage=="model_load") and .[-1].event.result.outcome.outputs[0].id==$id' "$d/reload" >/dev/null
# The final denoiser progress event immediately precedes VAE decoding.
jq '.width=1536 | .height=1024 | .parameters.steps=1' "$d/request" >"$d/decode"
cancel_at "$d/decode" '.event.stage=="denoiser" and .event.progress.completed==1'
jq -es 'all(.event.stage!="png")' "$d/progress" >/dev/null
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
