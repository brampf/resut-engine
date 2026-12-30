#!/bin/sh
# CPU only. Give Rust an absent private endpoint, never the active service.
set -eu
rust=build/baseline/resut
swift=${SWIFT_RESUT:-build/swift/product/release/resut}
dir=$(mktemp -d "$PWD/build/cli.XXXXXX")
trap 'rm -rf "$dir"' EXIT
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

# No model operation below can contact the network. All managed state,
# including the runtime guard and verification receipts, lives under dir.
umask 077
export RESUT_DATA_ROOT="$dir/data" HF_HUB_CACHE="$dir/hub"
model=black-forest-labs/FLUX.2-klein-4B
pin=e7b7dc27f91deacad38e78976d1f2b499d76a294
inspect() { compare model inspect "$model" --revision "$pin" "$@"; }
compare model
compare model list --cursor invalid --json
compare model list --limit 0 --json
compare model list --limit 101 --json
compare model list --events jsonl --json
compare model list --store-root relative --json
compare model inspect invalid --json
compare model import "$model" --revision "$pin" --directory "$dir" --json
compare model convert "$model" --revision "$pin" --json
compare model convert "$model" --revision "$pin" --precision u8 --json
compare model download "$model" --offline --events jsonl
compare model download "$model" --precision u4 --plan --json
compare model download bad --plan --json
compare model download "$model" --plan --offline --json
inspect --json
inspect --events jsonl
inspect --rehash --store-root "$dir/other"
for precision in bf16 u8 q4 8-bit; do
  compare model remove "$model" --revision "$pin" --precision "$precision" --events jsonl
done
# Rust has four additional pipelines. Compare only the Klein page's payload.
list() {
  "$rust" model list --limit 1 --json | jq -ce '.reply.models' >"$dir/rust"
  "$swift" model list --json | jq -ce '.reply.models' >"$dir/swift"
  cmp "$dir/rust" "$dir/swift"
}
plan() {
  for engine in "$rust" "$swift"; do
    "$engine" model download "$@" >"$dir/result"
    jq -ce 'walk(if type=="object" then del(.free_bytes) else . end)' "$dir/result" >"$dir/$(basename "$(dirname "$engine")")"
  done
  cmp "$dir/baseline" "$dir/release"
}
list
plan "$model" --plan --json
mkdir -p "$RESUT_DATA_ROOT/downloads/flux2-klein-4b/files"
printf partial >"$RESUT_DATA_ROOT/downloads/flux2-klein-4b/files/0"
plan "https://huggingface.co/$model/tree/$pin" --plan --events jsonl
inspect --json
compare model remove "$model" --revision "$pin" --partial --json
mkdir -p "$HF_HUB_CACHE/models--black-forest-labs--FLUX.2-klein-4B/snapshots/$pin"
printf wrong >"$HF_HUB_CACHE/models--black-forest-labs--FLUX.2-klein-4B/snapshots/$pin/model_index.json"
inspect --json
list
echo "$count cumulative byte comparisons plus Klein list and plan projections passed"

if [ -n "${RESUT_SNAPSHOT:-}" ]; then
  case "$RESUT_SNAPSHOT" in
    */models--black-forest-labs--FLUX.2-klein-4B/snapshots/"$pin") ;;
    *) echo "expected the pinned Klein Hub snapshot" >&2; exit 1;;
  esac
  HF_HUB_CACHE=$(dirname "$(dirname "$(dirname "$RESUT_SNAPSHOT")")")
  # Read-only Hub. The second reader must accept the first one's receipt
  # without progress events indicating an unexpected full rehash.
  receipts() {
    export RESUT_DATA_ROOT="$dir/$1"
    "$2" model inspect "$model" --revision "$pin" --json >"$dir/first"
    jq -e '.reply.model.cache_bytes == 15980131745' "$dir/first" >/dev/null
    "$3" model inspect "$model" --revision "$pin" --events jsonl >"$dir/second"
    jq -es 'length==1 and .[0].event.type=="result"' "$dir/second" >/dev/null
    jq -c '.event.result.output' "$dir/second" >"$dir/again"
    cmp "$dir/first" "$dir/again"
  }
  receipts rust-first "$rust" "$swift"
  receipts swift-first "$swift" "$rust"
  list
  inspect --json
  plan "$model" --plan --json
  echo "Read-only Hub and bidirectional receipt checks passed"
fi

# Optional, bounded full-size interop exercise. APFS clones give the test its
# own writable snapshot. Only the small first asset needs staged download data.
if [ "${RESUT_STORE_INTEROP:-0}" = 1 ]; then
  : "${RESUT_SNAPSHOT:?set the pinned snapshot for store interoperability}"
  export HF_HUB_CACHE="$dir/synthetic"
  copy="$HF_HUB_CACHE/models--black-forest-labs--FLUX.2-klein-4B/snapshots/$pin"
  jq -r '.assets[].path' crates/model-store/src/flux-assets.json >"$dir/assets"
  while IFS= read -r file; do
    [ "$file" != model_index.json ] || continue
    mkdir -p "$copy/$(dirname "$file")"
    cp -cL "$RESUT_SNAPSHOT/$file" "$copy/$file"
  done <"$dir/assets"
  for store in a b; do
    stage="$dir/$store/downloads/flux2-klein-4b/files"
    mkdir -p "$stage"
    cat "$RESUT_SNAPSHOT/model_index.json" >"$stage/0"
  done
  RESUT_DATA_ROOT="$dir/a" "$swift" model download "$model" --offline --json >"$dir/a.json" &
  first=$!
  RESUT_DATA_ROOT="$dir/b" "$rust" model download "$model" --offline --json >"$dir/b.json" &
  second=$!
  wait "$first"
  wait "$second"
  for store in a b; do
    jq -e '.response.reply.model.cache_bytes==15980131745' "$dir/$store.json" >/dev/null
  done
  test -L "$copy/model_index.json"
  export RESUT_DATA_ROOT="$dir/a"
  plan "$model" --offline --json
  export HF_HUB_CACHE="$dir/empty"
  private_store() {
    export RESUT_DATA_ROOT="$dir/$1"
    "$2" model import "$model" --revision "$pin" --directory "$copy" --json >"$dir/import"
    "$3" model inspect "$model" --revision "$pin" --rehash --json >"$dir/read"
    cmp "$dir/import" "$dir/read"
    "$2" model convert "$model" --revision "$pin" --json >"$dir/$1.convert"
    "$3" model inspect "$model" --revision "$pin" --rehash --json >"$dir/read"
    cmp "$dir/$1.convert" "$dir/read"
    "$3" model remove "$model" --revision "$pin" --originals --json >"$dir/retained"
    "$2" model inspect "$model" --revision "$pin" --json >"$dir/read"
    cmp "$dir/retained" "$dir/read"
    "$2" model remove "$model" --revision "$pin" --json >/dev/null
  }
  private_store swift-write "$swift" "$rust"
  private_store rust-write "$rust" "$swift"
  cmp "$dir/swift-write.convert" "$dir/rust-write.convert"
  echo "Concurrent offline publication, private imports and conversions passed"
fi
