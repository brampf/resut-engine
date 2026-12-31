#!/bin/sh
# Exercise the production resume checks without any actual engine or model files.
set -eu
for key in $(env | sed -nE 's/^((RESUT|HF)_[a-zA-Z0-9_]+)=.*/\1/p'); do unset "$key"; done
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp swift/flux3.sh "$tmp"
cd "$tmp"
export RESUT_REFERENCE=$tmp/ref RESUT_GPU_LOCK=$tmp/lock HF_HUB_CACHE=$tmp/hub
m=flux3-image-klein
ref=$RESUT_REFERENCE/$m
bin=build/swift/product/release
out=build/sw6/$m
file=$out/pear-trajectory-relaxed.jsonl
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
echo swift >>calls
echo '{"case":"pear","stage":"exact","checks":68,"pass":true}'
if [ -e truncate ]; then exit; fi
jq -nc '("text_encoder","vae_decode","final_image",([0,4,8,12,15][]|("denoiser_","scheduler_")+(("0"+tostring)[-2:]))) as $s |
  {case:"pear",stage:$s,pass:true,part:"trajectory"}'
echo png >build/sw6/flux3-image-klein/pear/product.png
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
rm "$ref/fp32/pear/tensors.safetensors"
if check 2>/dev/null; then exit 1; fi
