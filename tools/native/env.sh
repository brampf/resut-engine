# Source from the checkout root after running tools/native/setup and cargo fetch.
"$PWD/tools/native/preflight" || return 1
resut_native_checksum=$(/usr/bin/shasum -a 256 "$PWD/tools/native/inputs.lock") || return 1
resut_native_dir="$PWD/build/native/${resut_native_checksum%% *}"
resut_cmake="$resut_native_dir/cmake/CMake.app/Contents/bin/cmake"
if [ ! -x "$resut_cmake" ]; then
    printf 'Pinned CMake is missing. Run ./tools/native/setup first.\n' >&2
    return 1
fi

mkdir -p "$PWD/build/native-metal" "$PWD/build/tmp" || return 1
export CMAKE="$resut_cmake" CMAKE_TOOLCHAIN_FILE="$PWD/tools/native/offline.cmake"
export PATH="$PWD/tools/metal:$PATH"
export MLX_RS_METAL_PATH="$PWD/build/native-metal" TMPDIR="$PWD/build/tmp"
export CARGO_NET_OFFLINE=true
unset resut_native_checksum resut_native_dir resut_cmake
