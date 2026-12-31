#!/bin/sh
# Exercise the production resume checks without any actual engine or model files.
set -eu
unset BAD
for key in $(env | sed -nE 's/^((RESUT|HF)_[a-zA-Z0-9_]+)=.*/\1/p'); do unset "$key"; done
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp "${1:-swift/flux3.sh}" "$tmp/flux3.sh"
mkdir "$tmp/swift"
cp swift/evidence.jq "$tmp/swift/"
cd "$tmp"
export RESUT_REFERENCE=$tmp/ref RESUT_GPU_LOCK=$tmp/lock HF_HUB_CACHE=$tmp/hub
m=flux3-image-klein
ref=$RESUT_REFERENCE/$m
bin=build/swift/product/release
out=build/sw6/$m
file=$out/pear-trajectory.jsonl
mkdir -p "$bin/Resut_ResutEngine.bundle" "$bin/Resut_ResutMetal.bundle" "$ref/bf16/pear" "$ref/fp32/pear" \
  "$out/pear" build/target/release build/teacher docs/validation tests/fixtures/reference
touch "$ref/manifest.json" "$ref/fixtures.json" "$ref/bf16/pear/tensors.safetensors" "$ref/fp32/pear/tensors.safetensors" \
  tests/fixtures/reference/$m-inputs.json docs/validation/tolerances-flux3.toml "$bin/Resut_ResutMetal.bundle/Ops.metal" \
  "$bin/Resut_ResutEngine.bundle/$m-tensor-roles.tsv" "$bin/Resut_ResutEngine.bundle/flux3-assets.json" build/teacher/manifest.json
cat >build/target/release/sw1-teacher <<'CONTROL'
#!/bin/sh
echo "$5" >>calls
echo evidence >"build/sw6/$2/$3/$4.text_encoder.$5.bin"
echo receipt >"build/sw6/$2/$3/$4.text_encoder.$5.json"
CONTROL
cat >"$bin/resut-dev" <<'VERIFY'
#!/bin/sh
if [ "$1" = teacher-manifest ]; then exit; fi
if [ "$1" = generate ]; then
  echo generate >>calls
  echo png >"$7"
  jq -nc --argjson jobs "$9" --argjson w "$(jq .width "$5")" --arg sha "$(shasum -a 256 "$7" | cut -d" " -f1)" '
    (env.RESUT_FLUX_PRODUCTS // (if $w==2560 then "split" else "corrected" end)) as $p |
    range(1;$jobs+1) as $j |
    {job:$j,products:$p,initial_noise_sha256:$sha,pixel_sha256:$sha,png_sha256:$sha,total_wall_ms:10,
     flux_operand_gain:(if $p=="corrected" then 1.00032 else 1 end),flux_strict_fallback:0} |
    if $j==1 then . elif env.BAD=="error" then .error="failed"
    elif env.BAD=="pixel" then .pixel_sha256=("0"*64)
    elif env.BAD=="mixed" then .products="strict_fallback" | .flux_strict_fallback=1
    elif env.BAD=="different" then .flux_operand_gain=1.0004 else . end'
  exit
fi
echo swift >>calls
echo '{"case":"pear","stage":"exact","checks":68,"pass":true}'
if [ -e truncate ]; then exit; fi
if [ "$9" = text ]; then
  jq -nc '{case:"pear",part:"text",variant:"fp32"} as $row |
    {mean_absolute:0,rmse:0,max_absolute:0,cosine_distance:0,max_channel_relative_l2:0,p99_channel_relative_l2:0} as $d |
    {binding:true,pass:true,swift:$d,rust:$d} as $w |
    ($row+{timings:{}}),($row+{timings:{}}),
    ($row+{stage:"text_encoder",pass:true,mlx32_vs_capture:$d,swift32:$w,mlx32:$w,capture:($w+{binding:false})}
      | if env.BAD=="witness" then del(.mlx32) else . end)'
  exit
fi
jq -nc '(if env.BAD=="variant" then "split" else env.RESUT_FLUX_PRODUCTS // "corrected" end) as $p |
  {case:"pear",part:"trajectory",variant:$p} as $base |
  {mean_absolute:0,rmse:0,max_absolute:0,cosine_distance:0,max_channel_relative_l2:0,p99_channel_relative_l2:0} as $d |
  ($base+{timings:{flux_operand_gain:(if $p=="corrected" and env.BAD!="gain" then 1.00032 else 1 end),
    flux_strict_fallback:(if env.BAD=="fallback" then 1 else 0 end)}}),
  (("text_encoder","vae_decode","final_image",([0,4,8,12,15][]|("denoiser_","scheduler_")+(("0"+tostring)[-2:]))) as $s |
  $base+{stage:$s,pass:true,mlx32_vs_capture:$d,capture:{binding:true,pass:true,swift:$d,rust:$d}} |
  if env.BAD=="empty" then del(.capture) elif env.BAD=="metric" then del(.capture.swift.rmse)
  elif env.BAD=="infinite" then .capture.swift.rmse=1e999
  elif env.BAD=="worse" then .capture.swift.mean_absolute=1 else . end)'
echo png >"build/sw6/flux3-image-klein/pear/product${RESUT_FLUX_PRODUCTS:+-$RESUT_FLUX_PRODUCTS}.png"
VERIFY
chmod +x "$bin/resut-dev" build/target/release/sw1-teacher
check() { sh flux3.sh trajectory pear >/dev/null; }
check
check
test "$(wc -l <calls | tr -d ' ')" = 3
echo changed >"$out/pear/trajectory.text_encoder.rust.bin"
check
test "$(wc -l <calls | tr -d ' ')" = 5
echo changed >"$out/pear/product.png"
check
test "$(wc -l <calls | tr -d ' ')" = 6
touch truncate
echo changed >>"$file"
if check; then exit 1; fi
test ! -e "$file.ok"
rm truncate
check
for choice in strict split; do
  RESUT_FLUX_PRODUCTS=$choice sh flux3.sh trajectory pear swift >/dev/null
  test -s "$out/pear-trajectory-$choice.jsonl.ok"
  test -s "$out/pear/product-$choice.png"
done
test -s "$file.ok"
if RESUT_FLUX_PRODUCTS=corrected sh flux3.sh trajectory pear 2>/dev/null; then exit 1; fi
for bad in variant gain fallback empty metric worse infinite; do
  echo corrupt >>"$file"
  if BAD=$bad check || test -e "$file.ok"; then exit 1; fi
done
if BAD=witness sh flux3.sh text pear >/dev/null || test -e "$out/pear-text.jsonl.ok"; then exit 1; fi
sh flux3.sh text pear >/dev/null
test -s "$out/pear-text.jsonl.ok"
rm "$ref/fp32/pear/tensors.safetensors"
if check 2>/dev/null; then exit 1; fi

mkdir -p tests/fixtures/g5c
echo '{}' >tests/fixtures/g5c/pear.json
sh flux3.sh smoke >/dev/null
sh flux3.sh smoke >/dev/null
test "$(grep -c generate calls)" = 1
echo corrupt >>"$out/smoke-1.png"
sh flux3.sh smoke >/dev/null
test "$(grep -c generate calls)" = 2

for choice in strict split; do
  RESUT_FLUX_PRODUCTS=$choice sh flux3.sh 2560 1 >/dev/null
  test -s "$out/2560-1-$choice.ok"
done
sh flux3.sh 2560 1 >/dev/null
test -s "$out/2560-1-auto.ok"
jq -e '.products=="split"' "$out/2560-1-auto.jsonl" >/dev/null
jq -e '.products=="strict"' "$out/2560-1-strict.jsonl" >/dev/null
for bad in error mixed pixel different; do
  if BAD=$bad sh flux3.sh smoke 2 >/dev/null || test -e "$out/smoke-2.ok"; then exit 1; fi
done
sh flux3.sh smoke 2 >/dev/null
