#!/bin/sh
# Exercise the real resume logic with an isolated fake verifier and no GPU.
set -eu
for key in $(env | sed -nE 's/^((RESUT|HF)_[a-zA-Z0-9_]+)=.*/\1/p'); do unset "$key"; done
unset MODE
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp swift/qwen.sh "$tmp"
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
echo ran >>calls
echo '{"case":"pear","stage":"exact","pass":true}'
if [ "${9-}" = A ]; then
  mkdir -p build/sw5/qwen-image-2.1-turbo/pear
  echo image >build/sw5/qwen-image-2.1-turbo/pear/fp32.png
  jq -nc '("text_encoder","vae_decode","final_image",(range(8)|("scheduler_0","denoiser_0")+tostring)) as $s |
    {case:"pear",stage:$s,gate:"A"}'
  exit
fi
case ${MODE-} in
  fail) exit 1 ;;
  interrupt) kill -TERM "$PPID"; exit 1 ;;
  partial) exit 0 ;;
esac
echo '{"case":"pear","stage":"fp32_model_times","pass":true}'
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
