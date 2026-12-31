#!/bin/sh
# Exercise the real resume logic with an isolated fake verifier and no GPU.
set -eu
for key in $(env | sed -nE 's/^((RESUT|HF)_[a-zA-Z0-9_]+)=.*/\1/p'); do unset "$key"; done
unset MODE
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp "${1:-swift/qwen.sh}" "$tmp/qwen.sh"
mkdir "$tmp/swift"
cp "${2:-swift/evidence.jq}" "$tmp/swift/evidence.jq"
mkdir -p "$tmp/docs/validation"
cp docs/validation/tolerances-qwen.toml "$tmp/docs/validation/"
cd "$tmp"
model=qwen-image-2.1-turbo
export RESUT_REFERENCE=$tmp/ref RESUT_GPU_LOCK=$tmp/lock HF_HUB_CACHE=$tmp/hub
ref=$RESUT_REFERENCE/$model
bin=build/swift/product/release/resut-dev
input=tests/fixtures/reference/$model-inputs.json
report=build/sw5/$model/pear-exact.jsonl
mkdir -p "$(dirname "$bin")" "$(dirname "$input")" docs/validation "$ref/bf16/pear" "$ref/fp32/pear"
touch "$input" docs/validation/tolerances-qwen.toml "$ref/manifest.json" "$ref/fixtures.json" \
  "$ref/measurements.json" "$ref/bf16/pear/tensors.safetensors" "$ref/fp32/pear/tensors.safetensors"
resources=${bin%/*}/Resut_ResutEngine.bundle
mkdir "$resources" "${bin%/*}/Resut_ResutMetal.bundle"
touch "$resources/$model-tensor-roles.tsv" "$resources/qwen-image-assets.json" \
  "$resources/qwen-image-turbo-assets.json" "${bin%/*}/Resut_ResutMetal.bundle/Ops.metal"
cat >"$bin" <<'VERIFY'
#!/bin/sh
if [ "$1" = teacher-manifest ]; then exit; fi
if [ "${9-}" = decoder ]; then
  echo '{"case":"pear","stage":"exact","checks":19,"pass":true}'
  jq -nc --argjson limits "$LIMITS" '
    {rmse:0,mean_absolute:0,max_absolute:0,cosine_distance:0,max_channel_relative_l2:0,p99_channel_relative_l2:0} as $d |
    {case:"pear",stage:"vae_decode",variant:"product",teacher_pass:true,metrics:$d,
     distance_to_fp32:{gate_b_limits:$limits,pass:true,rust:$d,swift:($d+{rmse:(env.RMSE|tonumber)})}}'
  exit
fi
echo ran >>calls
echo '{"case":"pear","stage":"exact","checks":25,"pass":true}'
if [ "${9-}" = A ]; then
  mkdir -p build/sw5/qwen-image-2.1-turbo/pear
  echo image >build/sw5/qwen-image-2.1-turbo/pear/fp32.png
  jq -nc '("text_encoder","vae_decode","final_image",(range(8)|("scheduler_0","denoiser_0")+tostring)) as $s |
    {case:"pear",stage:$s,gate:"A",variant:"fp32",metrics:{rmse:0,max_absolute:0,cosine_distance:0,max_channel_relative_l2:0,p99_channel_relative_l2:0}} | if env.MODE=="missing" then del(.metrics) else . end'
  exit
fi
case ${MODE-} in
  fail) exit 1 ;;
  interrupt) kill -TERM "$PPID"; exit 1 ;;
  partial) exit 0 ;;
esac
jq -nc '{case:"pear",stage:"fp32_model_times",captured:[range(8)],fp32:[range(8)],bf16:[range(8)],pass:true}'
VERIFY
chmod +x "$bin"
check() { sh qwen.sh turbo exact pear >/dev/null; }
check
check
test "$(wc -l <calls)" -eq 1
sed -n '1p' "$report" >short
mv short "$report"
check
echo changed >"$input"
check
test "$(wc -l <calls)" -eq 3
mv "$ref/fp32/pear/tensors.safetensors" missing
if check 2>/dev/null; then exit 1; fi
mv missing "$ref/fp32/pear/tensors.safetensors"
for MODE in fail partial interrupt; do
  export MODE
  echo changed >>"$input"
  if check 2>/dev/null || test -e "$report.ok"; then exit 1; fi
  MODE=ok check
  test -s "$report.ok"
done
image=build/sw5/$model/pear/fp32.png
sh qwen.sh turbo A pear >/dev/null
echo changed >"$image"
sh qwen.sh turbo A pear >/dev/null
test "$(cat "$image")" = image
rm "$image"
sh qwen.sh turbo A pear >/dev/null
test -s "$image"
echo changed >>"$input"
if MODE=missing sh qwen.sh turbo A pear >/dev/null || test -e build/sw5/$model/pear-A.jsonl.ok; then exit 1; fi

# A successful decoder report cannot grant itself an allowance.
model=qwen-image-2.1
ref=$RESUT_REFERENCE/$model
mkdir -p "$ref/bf16/pear" "$ref/fp32/pear" build/teacher build/target/release
touch "$ref/manifest.json" "$ref/fixtures.json" "$ref/bf16/pear/tensors.safetensors" \
  "$ref/fp32/pear/tensors.safetensors" tests/fixtures/reference/$model-inputs.json \
  "$resources/$model-tensor-roles.tsv" build/teacher/manifest.json
cat >build/target/release/sw1-teacher <<'CONTROL'
#!/bin/sh
mkdir -p "build/sw5/$2/$3"
touch "build/sw5/$2/$3/$4.vae_decode.$5.bin" "build/sw5/$2/$3/$4.vae_decode.$5.json"
CONTROL
chmod +x build/target/release/sw1-teacher
report=build/sw5/$model/pear-decoder.jsonl
decoder() {
  echo changed >>tests/fixtures/reference/$model-inputs.json
  LIMITS=$1 RMSE=$2 sh qwen.sh base decoder pear >/dev/null
}
bars() {
  sed -n "/^\\[\\\"qwen-image-2.1\\\"\\.$1\\.vae_decode\\]$/,/^$/p" docs/validation/tolerances-qwen.toml |
    jq -Rn '[inputs|select(contains(" = "))|split(" = ")|{key:.[0],value:(.[1]|tonumber)}]|from_entries'
}
pear=$(bars pear)
decoder "$pear" 0.0001
test -s "$report.ok"
if decoder "$(echo "$pear"|jq '.rmse=2')" 0.001 || test -e "$report.ok"; then exit 1; fi
if decoder "$(bars boat)" 0 || test -e "$report.ok"; then exit 1; fi
