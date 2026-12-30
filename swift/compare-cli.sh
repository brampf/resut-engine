#!/bin/sh
# CPU only. Give Rust an absent private endpoint, never the active service.
set -eu
rust=build/baseline/resut
swift=${SWIFT_RESUT:-build/swift/product/release/resut}
dir=$(mktemp -d "$PWD/build/cli.XXXXXX")
export RESUT_RUNTIME_ROOT="$dir/r"
count=0
compare() {
  r=0; s=0
  "$rust" "$@" >"$dir/rust" 2>"$dir/rust.err" || r=$?
  "$swift" "$@" >"$dir/swift" 2>"$dir/swift.err" || s=$?
  if [ "$r" != "$s" ] || ! cmp -s "$dir/rust" "$dir/swift" || ! cmp -s "$dir/rust.err" "$dir/swift.err"; then
    echo "mismatch $* (Rust $r, Swift $s)" >&2
    diff -u "$dir/rust" "$dir/swift" || true
    exit 1
  fi
  count=$((count+1))
}
compare --help
compare model --help
compare
compare --json --json --version
compare job list --cursor abc --limit 3
compare job list --limit 101
compare job list --cursor
compare job wait 123 --events jsonl
compare job cancel ../unsafe
compare job status abc
compare artifact inspect abc
compare artifact export abc --directory relative
compare maintenance drain
compare measurement lock abc --ttl-seconds 3601
compare measurement lock abc --ttl-seconds 10
compare generate
compare generate --request relative
compare generate --request "$dir/absent"
compare generate --events text
compare generate --detach --events jsonl
for option in --detach --json; do
  compare generate --request "$PWD/tests/fixtures/g5c/pear.json" "$option"
done
compare generate --events jsonl --request "$PWD/tests/fixtures/g5c/pear.json"
jq -c '.[].instance' schemas/fixtures/generation-request.json >"$dir/cases"
while IFS= read -r line; do
  printf '%s' "$line" >"$dir/request"
  compare generate --request "$dir/request" --json
done <"$dir/cases"
printf '{"parameters":{"steps":1,"steps":2}}' >"$dir/request"
compare generate --request "$dir/request"
printf '%65537s' '' >"$dir/request"
compare generate --request "$dir/request"
for cmd in --version status stop; do
  for engine in "$rust" "$swift"; do
    "$engine" "$cmd" --json >"$dir/identity"
    jq -e --arg sha "$(shasum -a 256 "$engine" | cut -d' ' -f1)"       '(.engine // .).binary_sha256 == $sha' "$dir/identity" >/dev/null
    jq -c 'def stable: del(.engine_version,.git_commit,.dirty,.toolchain,.variant,.features,.binary_sha256);
      if .engine then .engine |= stable else stable end' "$dir/identity" >"$dir/$(basename "$(dirname "$engine")")"
  done
  cmp "$dir/baseline" "$dir/release"
done
# These two Rust operations require a daemon. Check Swift independently.
"$swift" hardware --json >"$dir/host"
jq -e --arg os "$(sw_vers -productVersion)" \
  '.reply.kind == "hardware" and (.reply.environment | .os_version == $os and .memory_bytes > 0 and (.hardware|length) > 0)' "$dir/host" >/dev/null
"$swift" capabilities --json >"$dir/caps"
jq -e --slurpfile request tests/fixtures/g5c/pear.json   '.interfaces.ipc == [1] and .models[0].model == $request[0].model and .models[0].revision == $request[0].revision and .limits.request_bytes == 65536' "$dir/caps" >/dev/null
echo "$count byte comparisons, version and status projections, hardware and capabilities passed"
