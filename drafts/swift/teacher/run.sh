#!/bin/sh
# One case and one stage per invocation. Run from the checkout root.
set -eu
: "${RESUT_SNAPSHOT:?}" "${RESUT_REFERENCE:?}" "${RESUT_GPU_LOCK:?}"
case "${1-}" in pear|boat|pitcher) ;; *) echo "expected pear, boat or pitcher" >&2; exit 2;; esac
case "${2-}" in text_encoder|denoiser_00|denoiser_02|denoiser_03|scheduler_00|scheduler_02|scheduler_03|vae_decode) ;; *) echo "unknown teacher stage" >&2; exit 2;; esac
if [ "${3-}" != --locked ]; then
  exec lockf -k "$RESUT_GPU_LOCK" sh "$0" "$1" "$2" --locked
fi
export RESUT_TEACHER_CASE="$1" RESUT_TEACHER_STAGE="$2" RESUT_GPU_TESTS=1
export RESUT_TEACHER_RUN="$(uuidgen)"
dir=build/teacher/$1/$2
mkdir -p "$dir"
# Invalidate earlier evidence if this run is interrupted.
: >"$dir/metrics.json"
: >"$dir/swift32.json"
for mode in rust mlx32; do
  nice build/target/release/sw1-teacher "$1" "$2" "$mode" >&2
done
sh swift/build.sh --locked test --skip-build --filter teacherEvidence >&2
jq -e '.pass == true' "$dir/metrics.json" >/dev/null
cat "$dir/metrics.json"
echo
