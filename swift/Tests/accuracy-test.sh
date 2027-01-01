#!/bin/sh
set -eu
runner="$PWD/swift/Tests/accuracy.sh"
generator="$PWD/swift/Tests/accuracy-baseline.sh"
tmp=$(mktemp -d "$PWD/build/accuracy-test.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
export RESUT_GPU_LOCK=${RESUT_GPU_LOCK:-"$tmp/test.lock"}
fixtures=tests/fixtures/reference
dev=build/swift/product/release/resut-dev
export HF_HUB_CACHE="$tmp/hub"
revision=0123456789abcdef0123456789abcdef01234567
mkdir -p "$fixtures/variety" refs/variety "${dev%/*}" refs/z-image-turbo "$HF_HUB_CACHE/models--stub/snapshots/$revision"
cat >"$fixtures/z-image-turbo.json" <<JSON
{"model":"stub","revision":"$revision","cases":{
  "pear":{"inputs":{"width":256,"height":256}},
  "boat":{"inputs":{"width":320,"height":256}},
  "pitcher":{"inputs":{"width":1024,"height":1024}}
}}
JSON
variety="$fixtures/variety/z-image-turbo.json"
cat >"$variety" <<JSON
{"model":"z-image-turbo","environment":{"model_id":"stub","revision":"$revision"},
 "distance_stages":["decoder","final_image","denoiser_08"],"cases":{
  "sign":{"reserved":false,"inputs":{"width":768,"height":512}},
  "portrait":{"reserved":false,"inputs":{"width":512,"height":768}},
  "panorama":{"reserved":false,"inputs":{"width":1024,"height":448}},
  "long":{"reserved":false,"inputs":{"width":640,"height":640}},
  "night":{"reserved":true,"inputs":{"width":512,"height":512}},
  "market":{"reserved":true,"inputs":{"width":768,"height":512}}
}}
JSON
cat >"$dev" <<'STUB'
#!/bin/sh
case "$9" in
  night|market)
    [ "${10}" = --reserved ] && [ "${12}" = reference ] || exit 3
    if [ "${fail_reserved:-0}" = 1 ]; then pass=false; fi ;;
  sign|portrait|panorama|long) [ "$7" = "$PWD/refs/variety" ] || exit 3 ;;
  *) [ "$7" = "$PWD/refs/$3" ] || exit 3 ;;
esac
if [ "${11}" = stages ]; then
  cat <<ROWS
{"mode":"stages","case":"$9","stage":"decoder","distance_to_fp32":{"rmse":$error},"pass":$pass}
{"mode":"stages_summary","case":"$9","count":${count:-1},"failed":$stub_failed,"pass":$pass}
ROWS
  exit "${stage_status:-0}"
fi
cat <<ROWS
{"mode":"reference","case":"$9","stage":"decoder","distance_to_fp32":{"rmse":$error},"pass":$pass}
{"mode":"reference","case":"$9","stage":"final_image","distance_to_fp32":{"rmse":$image},"pass":true}
{"mode":"accuracy","case":"$9","weakest_stage":"final_image","failed":$stub_failed,"pass":$pass}
ROWS
STUB
chmod +x "$dev"

# Decoder baseline, decoder now, image now (baseline 1), expected change and result.
check() {
  jq -n --argjson old "$1" '
    ({decoder: $old, final_image: 1} | map_values(select(. != null))) as $case |
    {rmse: {"z-image-turbo": {pear: $case, boat: $case, pitcher: $case,
      sign: $case, portrait: $case, panorama: $case, long: $case}}}
  ' >"$fixtures/accuracy-baseline.json"
  export error=$2 image=$3 pass=true stub_failed='[]'
  if [ "$5" = FAIL ]; then pass=false; stub_failed='["decoder"]'; fi
  status=0
  sh "$runner" --stage reference refs out z-image-turbo >table 2>log || status=$?
  expected=1
  if [ "$5" = pass ]; then expected=0; fi
  [ "$status" = "$expected" ] && [ "$(grep -Ec "  $4 +$5$" table)" = 7 ] || { cat log table; exit 1; }
}
check 1 1 1 same pass
check 1 1.33 0.25 -0.41 pass
check 1 1.4142135623730951 1 -0.5 pass
check 1 1.415 1 -0.5 WORSE
check 1 0.5 4 -2 WORSE
check 1 0.5 0.25 1 pass
check 1 2 1 -1 FAIL
check null 2 1 - FAIL
check null 1 1 - 'NOT RUN'
check 0 0 1 same pass
check 0 1 1 'from zero' WORSE
check 0 1e-6 1 'from zero' WORSE
check 1 0 0 'to zero' pass

[ "$(grep -c 'Reserved cases' log)" = 1 ]
[ ! -e out/z-image-turbo-night.jsonl ] && [ ! -e out/z-image-turbo-market.jsonl ]
[ "$(awk 'NR>1 {print $2}' table | paste -sd, -)" = pear,boat,portrait,sign,long,panorama,pitcher ]
jq 'del(.rmse["z-image-turbo"].sign)' "$fixtures/accuracy-baseline.json" >partial
mv partial "$fixtures/accuracy-baseline.json"

# No stages baseline yet. Both sets of rows survive and reference still passes.
export error=1 image=1
status=0
sh "$runner" refs out z-image-turbo >table 2>log || status=$?
[ "$status" = 1 ]
[ "$(grep -Ec ' reference .* pass$' table)" = 6 ]
[ "$(grep -Ec ' stages .* NOT RUN$' table)" = 7 ]
grep -Eq ' sign +reference .* NOT RUN$' table
[ "$(wc -l <out/z-image-turbo-pear.stages.jsonl)" -eq 2 ]
[ "$(wc -l <out/z-image-turbo-pear.jsonl)" -eq 3 ]

# Vary the number of legacy cases. All models share the six new pictures.
for model in flux2-klein-4b flux3-image-klein qwen-image-2.1 qwen-image-2.1-turbo; do
  fixture=$model-inputs.json
  if [ "$model" = flux2-klein-4b ]; then fixture=$model.json; fi
  jq '.cases = {other: .cases.pear}' "$fixtures/z-image-turbo.json" >"$fixtures/$fixture"
  jq --arg model "$model" '.model = $model | .distance_stages -= ["denoiser_08"]' "$variety" >"$fixtures/variety/$model.json"
  mkdir -p "refs/$model"
  sh "$runner" refs out "$model" >table 2>log && exit 1
  [ "$(grep -c 'NOT RUN$' table)" = 10 ] || { cat log table; exit 1; }
done
generate() { sh "$generator" out test chip system; }
generate >"$fixtures/accuracy-baseline.json"
jq -e '(.rmse | length == 5) and (.stages | length == 5) and
  .stages["z-image-turbo"].pear == {decoder:1} and
  .rmse["qwen-image-2.1"].other == {decoder:1,final_image:1}' "$fixtures/accuracy-baseline.json" >/dev/null

# Reserved cases have no baseline, and only the reference run has a BF16 verdict.
sh "$runner" --reserved refs release z-image-turbo >table 2>log
[ "$(grep -Ec ' (night|market) +reference .* - +pass$' table)" = 2 ]
if grep -q 'omitted' log; then exit 1; fi
[ ! -e release/z-image-turbo-night.stages.jsonl ]
if fail_reserved=1 sh "$runner" --stage reference --reserved refs release z-image-turbo >table 2>log; then exit 1; fi
[ "$(grep -Ec ' (night|market) +reference .* - +FAIL$' table)" = 2 ]
cp release/z-image-turbo-night.jsonl out/
if generate >/dev/null 2>&1; then exit 1; fi
mv out/z-image-turbo-night.jsonl release/
# A relabelled reserved case cannot enter the ordinary run or baseline.
cp "$variety" original-variety
jq '.cases.night.reserved = false' original-variety >"$variety"
if generate >/dev/null 2>&1; then exit 1; fi
if sh "$runner" refs unexpected z-image-turbo >/dev/null 2>&1; then exit 1; fi
[ ! -e unexpected/z-image-turbo-night.jsonl ]
jq 'del(.cases.sign)' original-variety >"$variety"
if generate >/dev/null 2>&1; then exit 1; fi
mv original-variety "$variety"
mv out/z-image-turbo-sign.jsonl missing
if generate >/dev/null 2>&1; then exit 1; fi
mv missing out/z-image-turbo-sign.jsonl

single() {
  export error=$1
  status=0
  sh "$runner" --stage stages refs out z-image-turbo >table 2>log || status=$?
  [ "$status" = "$2" ] && [ "$(grep -Ec " stages .* $3$" table)" = 7 ] &&
    ! grep -q ' reference ' table || { cat log table; exit 1; }
}
cp "$fixtures/accuracy-baseline.json" original
jq '.stages["z-image-turbo"] |= map_values(.decoder = 0)' original >"$fixtures/accuracy-baseline.json"
single 1e-6 0 pass
[ "$(grep -Ec ' decoder +from zero +pass$' table)" = 7 ]
single 1.00001e-6 1 WORSE
jq '.stages["z-image-turbo"] |= map_values(.decoder = 2e-7)' original >"$fixtures/accuracy-baseline.json"
single 4e-7 0 pass
[ "$(grep -Ec ' decoder +-1 +pass$' table)" = 7 ]
mv original "$fixtures/accuracy-baseline.json"
single 1.4142135623730951 0 pass
single 1.415 1 WORSE
[ "$(grep -Ec ' decoder +-0.5 +WORSE$' table)" = 7 ]
export stage_status=1
single 1 1 FAIL
export stage_status=0 count=2
single 1 1 FAIL
if generate >/dev/null 2>&1; then exit 1; fi
export count=1 pass=false stub_failed='["decoder"]'
single 1 1 FAIL
if generate >/dev/null 2>&1; then exit 1; fi
export pass=true stub_failed='[]'
single 1 0 pass
generate >/dev/null
# A miss of the 16-bit rule is recorded only when it is named, and only for that case.
file=out/z-image-turbo-sign.jsonl
cp "$file" original
missed() { sh "$generator" --missed "$1" out test chip system; }
if missed z-image-turbo-sign >/dev/null 2>&1; then exit 1; fi
jq -c 'if .stage == "decoder" then .pass = false elif .mode == "accuracy" then .pass = false | .failed = ["decoder"] else . end' original >"$file"
if generate >/dev/null 2>&1; then exit 1; fi
if missed z-image-turbo-pear >/dev/null 2>&1; then exit 1; fi
missed z-image-turbo-sign | jq -e '.rmse["z-image-turbo"].sign.decoder == 1' >/dev/null
jq -c 'if .mode == "accuracy" then .failed = ["final_image"] else . end' "$file" >changed
mv changed "$file"
if missed z-image-turbo-sign >/dev/null 2>&1; then exit 1; fi
mv original "$file"
# A duplicate or missing measurement cannot be promoted into the next baseline.
file=out/z-image-turbo-pear.stages.jsonl
sed -i '' '1p' "$file"
if generate >/dev/null 2>&1; then exit 1; fi
: >"$file"
if generate >/dev/null 2>&1; then exit 1; fi
