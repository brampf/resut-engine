#!/bin/sh
# CPU only. Give Rust an absent private endpoint, never the active service.
set -eu
rust=${RUST_RESUT:-build/baseline/resut}
swift=${SWIFT_RESUT:-build/swift/product/release/resut}
. swift/test-roots.sh
trap 'rm -rf "$dir"' EXIT
run() (
  if [ "$1" = "$rust" ]; then name=rs; else name=sw; fi
  root=${shared:-$name}
  roots "$root" "$root" "${hub:-hub-$name}"
  "$@"
)
count=0
compare() {
  r=0; s=0
  run "$rust" "$@" >"$dir/rust" 2>"$dir/rust.err" || r=$?
  run "$swift" "$@" >"$dir/swift" 2>"$dir/swift.err" || s=$?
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
for action in status drain resume lock health; do compare maintenance "$action" --json; done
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
    if [ "$engine" = "$rust" ]; then result=baseline; else result=release; fi
    run "$engine" "$cmd" --json >"$dir/identity"
    jq -e --arg sha "$(shasum -a 256 "$engine" | cut -d' ' -f1)"       '(.engine // .).binary_sha256 == $sha' "$dir/identity" >/dev/null
    jq -c 'def stable: del(.engine_version,.git_commit,.dirty,.toolchain,.variant,.features,.binary_sha256);
      if .engine then .engine |= stable else stable end' "$dir/identity" >"$dir/$result"
  done
  cmp "$dir/baseline" "$dir/release"
done
compare hardware --json
compare capabilities --json
echo "$count byte comparisons, version and status projections passed"

# No model operation below can contact the network. All managed state,
# including the runtime guard and verification receipts, lives under dir.
umask 077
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
inspect --rehash
for precision in bf16 u8 q4 8-bit; do
  compare model remove "$model" --revision "$pin" --precision "$precision" --events jsonl
done
# Compare the shared pipelines.
list() {
  # Swift reports installed FLUX 3 bytes but withholds availability until SW6 qualification.
  run "$rust" model list --json | jq -ce '.reply.models | map(if .model=="black-forest-labs/flux-3-image-klein" and .state=="available"
    then .state="absent" | .installed_precisions=[] else . end)' >"$dir/rust"
  run "$swift" model list --json | jq -ce '.reply.models' >"$dir/swift"
  cmp "$dir/rust" "$dir/swift"
}
plan() {
  for engine in "$rust" "$swift"; do
    if [ "$engine" = "$rust" ]; then result=baseline; else result=release; fi
    run "$engine" model download "$@" >"$dir/result"
    jq -ce 'walk(if type=="object" then del(.free_bytes) else . end)' "$dir/result" >"$dir/$result"
  done
  cmp "$dir/baseline" "$dir/release"
}
list
compare model inspect Tongyi-MAI/Z-Image-Turbo --revision f332072aa78be7aecdf3ee76d5c247082da564a6 --json
plan Tongyi-MAI/Z-Image-Turbo --plan --json
for q in black-forest-labs/flux-3-image-klein Qwen/Qwen-Image-2.1-Turbo Qwen/Qwen-Image-2.1; do
  plan "$q" --plan --json
  compare model download "$q" --offline --json
done
plan "$model" --plan --json
for name in rs sw; do
  roots "$name" "$name" "hub-$name"
  mkdir -p "$RESUT_DATA_ROOT/downloads/flux2-klein-4b/files"
  printf partial >"$RESUT_DATA_ROOT/downloads/flux2-klein-4b/files/0"
done
plan "https://huggingface.co/$model/tree/$pin" --plan --events jsonl
inspect --json
compare model remove "$model" --revision "$pin" --partial --json
for name in rs sw; do
  roots "$name" "$name" "hub-$name"
  mkdir -p "$HF_HUB_CACHE/models--black-forest-labs--FLUX.2-klein-4B/snapshots/$pin"
done
inspect --json
list
for name in rs sw; do
  roots "$name" "$name" "hub-$name"
  printf wrong >"$HF_HUB_CACHE/models--black-forest-labs--FLUX.2-klein-4B/snapshots/$pin/model_index.json"
done
inspect --json
list
echo "$count cumulative byte comparisons plus Klein, Z-Image, FLUX 3 and Qwen list and plan projections passed"

f3=black-forest-labs/flux-3-image-klein
fpin=3b767ff9b5261d71645e2ec49d87d298d955238d
case "$snapshot" in
  */models--black-forest-labs--flux-3-image-klein/snapshots/"$fpin")
    readonly_hub=$(dirname "$(dirname "$(dirname "$snapshot")")")
    run "$rust" model inspect "$f3" --revision "$fpin" --rehash --json >"$dir/rs.json"
    run "$swift" model inspect "$f3" --revision "$fpin" --rehash --json >"$dir/sw.json"
    jq -e '.reply.model | .state=="available" and .cache_bytes==20321000992' "$dir/rs.json" >/dev/null
    jq -S '.reply.model |= (.state="absent" | .installed_precisions=[])' "$dir/rs.json" >"$dir/expected"
    jq -S . "$dir/sw.json" >"$dir/actual"
    diff -u "$dir/expected" "$dir/actual"
    echo "FLUX 3 pinned manifest and gated availability passed"
    exit ;;
esac
if [ -n "${snapshot:-}" ]; then
  case "$snapshot" in
    */models--black-forest-labs--FLUX.2-klein-4B/snapshots/"$pin") ;;
    *) echo "expected the pinned Klein Hub snapshot" >&2; exit 1;;
  esac
  readonly_hub=$(dirname "$(dirname "$(dirname "$snapshot")")")
  # Read-only Hub. The second reader must accept the first one's receipt
  # without progress events indicating an unexpected full rehash.
  receipts() {
    shared=$1
    run "$2" model inspect "$model" --revision "$pin" --json >"$dir/first"
    jq -e '.reply.model.cache_bytes == 15980131745' "$dir/first" >/dev/null
    run "$3" model inspect "$model" --revision "$pin" --events jsonl >"$dir/second"
    jq -es 'length==1 and .[0].event.type=="result"' "$dir/second" >/dev/null
    jq -c '.event.result.output' "$dir/second" >"$dir/again"
    cmp "$dir/first" "$dir/again"
  }
  receipts rust-first "$rust" "$swift"
  receipts swift-first "$swift" "$rust"
  z=Tongyi-MAI/Z-Image-Turbo
  zpin=f332072aa78be7aecdf3ee76d5c247082da564a6
  if [ -d "$readonly_hub/models--Tongyi-MAI--Z-Image-Turbo/snapshots/$zpin" ]; then
    for first in "$swift" "$rust"; do
      if [ "$first" = "$swift" ]; then shared=z-sw; second=$rust; else shared=z-rs; second=$swift; fi
      run "$first" model inspect "$z" --revision "$zpin" --json >"$dir/first"
      run "$second" model inspect "$z" --revision "$zpin" --events jsonl >"$dir/second"
      jq -es 'length==1 and .[0].event.type=="result"' "$dir/second" >/dev/null
      jq -c '.event.result.output' "$dir/second" >"$dir/again"
      cmp "$dir/first" "$dir/again"
    done
  fi
  shared=
  list
  inspect --json
  plan "$model" --plan --json
  echo "Read-only Hub and bidirectional receipt checks passed"
fi

# Optional, bounded full-size interop exercise. APFS clones give the test its
# own writable snapshot. Only the small first asset needs staged download data.
if [ "${interop:-0}" = 1 ]; then
  : "${snapshot:?set the pinned snapshot for store interoperability}"
  readonly_hub=
  hub=synthetic
  roots a a synthetic
  copy="$HF_HUB_CACHE/models--black-forest-labs--FLUX.2-klein-4B/snapshots/$pin"
  jq -r '.assets[].path' crates/model-store/src/flux-assets.json >"$dir/assets"
  while IFS= read -r file; do
    [ "$file" != model_index.json ] || continue
    mkdir -p "$copy/$(dirname "$file")"
    cp -cL "$snapshot/$file" "$copy/$file"
  done <"$dir/assets"
  for store in a b; do
    stage="$dir/$store/downloads/flux2-klein-4b/files"
    mkdir -p "$stage"
    cat "$snapshot/model_index.json" >"$stage/0"
  done
  shared=a run "$swift" model download "$model" --offline --json >"$dir/a.json" &
  first=$!
  shared=b run "$rust" model download "$model" --offline --json >"$dir/b.json" &
  second=$!
  wait "$first"
  wait "$second"
  for store in a b; do
    jq -e '.response.reply.model.cache_bytes==15980131745' "$dir/$store.json" >/dev/null
  done
  test -L "$copy/model_index.json"
  shared=
  plan "$model" --offline --json
  hub=empty
  # A progress frame proves inspection has taken its shared store lock.
  # The competing writer must refuse without deleting the staged sentinel.
  locked_rehash() {
    stage="$dir/$shared/downloads/flux2-klein-4b/files"
    mkdir -p "$stage"
    printf x >"$stage/0"
    : >"$dir/progress"
    run "$1" model inspect "$model" --revision "$pin" --rehash --events jsonl >"$dir/progress" &
    reader=$!
    while ! grep -q '"progress"' "$dir/progress"; do
      kill -0 "$reader" || { wait "$reader"; exit 1; }
      sleep 0.05
    done
    code=0
    run "$2" model remove "$model" --revision "$pin" --partial --json >"$dir/refusal" || code=$?
    wait "$reader"
    test "$code" = 4
    jq -e '.context.resource=="store_in_use"' "$dir/refusal" >/dev/null
    test -s "$stage/0"
    jq -ec 'select(.event.type=="result") | .event.result.output' "$dir/progress" >"$dir/read"
    # The extra byte was intentionally present during inspection.
    jq -c '.reply.model.partial_bytes=0' "$dir/read" >"$dir/normalized"
    cmp "$dir/import" "$dir/normalized"
    run "$2" model remove "$model" --revision "$pin" --partial --json >/dev/null
  }
  private_store() {
    shared=$1
    run "$2" model import "$model" --revision "$pin" --directory "$copy" --json >"$dir/import"
    locked_rehash "$3" "$2"
    run "$2" model convert "$model" --revision "$pin" --json >"$dir/$1.convert"
    run "$3" model inspect "$model" --revision "$pin" --rehash --json >"$dir/read"
    cmp "$dir/$1.convert" "$dir/read"
    run "$3" model remove "$model" --revision "$pin" --originals --json >"$dir/retained"
    run "$2" model inspect "$model" --revision "$pin" --json >"$dir/read"
    cmp "$dir/retained" "$dir/read"
    run "$2" model remove "$model" --revision "$pin" --json >/dev/null
  }
  private_store swift-write "$swift" "$rust"
  private_store rust-write "$rust" "$swift"
  cmp "$dir/swift-write.convert" "$dir/rust-write.convert"
  echo "Concurrent offline publication, private imports and conversions passed"
fi
