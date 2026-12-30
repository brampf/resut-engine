# Sourced only by the two comparison scripts. Never inherit an Engine or Hub
# setting, including credentials. Allow an external cache only for reads.
umask 077
shared= hub= readonly_hub=
unset CDPATH
snapshot=${RESUT_SNAPSHOT:-}
interop=${RESUT_STORE_INTEROP:-0}
for key in $(env | sed -nE 's/^((RESUT|HF)_[a-zA-Z0-9_]+)=.*/\1/p'); do unset "$key"; done
dir=$(mktemp -d "$PWD/build/check.XXXXXX")
dir=$(cd "$dir" && pwd -P)
export RESUT_RUNTIME_ROOT="$dir/r"
mkdir "$dir/r"
inside() {
  case "$(cd "$1" && pwd -P)" in "$dir"/*) return 0;; esac
  echo "refusing test path outside the temporary root" >&2
  return 1
}
roots() {
  export RESUT_DATA_ROOT="$dir/$1" RESUT_MODEL_STORE_ROOT="$dir/$2" HF_HUB_CACHE="$dir/$3"
  for leaf in "$1" "$2" "$3"; do
    case "$leaf" in ''|.|..|*/*) exit 1;; esac
    if [ ! -d "$dir/$leaf" ]; then mkdir "$dir/$leaf" || exit 1; fi
    inside "$dir/$leaf" || exit 1
  done
  if [ -n "${readonly_hub:-}" ]; then HF_HUB_CACHE=$readonly_hub; fi
  inside "$RESUT_RUNTIME_ROOT" || exit 1
}
# Exercise the guard with a symlink, without invoking either engine.
ln -s .. "$dir/escape"
if (roots r escape r) 2>/dev/null || (roots r r escape) 2>/dev/null; then exit 1; fi
