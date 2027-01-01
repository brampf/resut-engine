#!/bin/sh
set -eu
runner="$PWD/swift/Tests/accuracy.sh"
tmp=$(mktemp -d "$PWD/build/accuracy-test.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
fixtures=tests/fixtures/reference
dev=build/swift/product/release/resut-dev
export HF_HUB_CACHE="$tmp/hub"
revision=0123456789abcdef0123456789abcdef01234567
mkdir -p "$fixtures" "${dev%/*}" refs/z-image-turbo "$HF_HUB_CACHE/models--stub/snapshots/$revision"
printf '{"model":"stub","revision":"%s"}\n' "$revision" >"$fixtures/z-image-turbo.json"
cat >"$dev" <<'STUB'
#!/bin/sh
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
    {rmse: {"z-image-turbo": {pear: $case, boat: $case, pitcher: $case}}}
  ' >"$fixtures/accuracy-baseline.json"
  export error=$2 image=$3 pass=true stub_failed='[]'
  if [ "$5" = FAIL ]; then pass=false; stub_failed='["decoder"]'; fi
  status=0
  sh "$runner" refs out z-image-turbo >table 2>log || status=$?
  expected=1
  if [ "$5" = pass ]; then expected=0; fi
  [ "$status" = "$expected" ] && [ "$(grep -Ec "  $4 +$5$" table)" = 3 ] || { cat log table; exit 1; }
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
check 1 0 0 'to zero' pass
