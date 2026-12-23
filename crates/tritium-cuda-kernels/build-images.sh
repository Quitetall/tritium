#!/usr/bin/env bash
# Build all production replacements together in a fresh, external directory.
set -euo pipefail
src=$(dirname "$(realpath "$0")")
checkout=$(realpath "${1:?NVIDIA cuda-rust checkout}")
out=$(realpath "${2:?empty output directory}")
mkdir "$out/images"
build_image() {
    local name=$1
    local dir="$out/images/$name"
    mkdir "$dir"
    if [[ $name == decode || $name == qwen4 ]]; then
        bash "$src/$name.sh" "$checkout" "$dir"
    else
        bash "$src/device.sh" "$checkout" "$dir" "$name"
    fi
    test -s "$dir/ptx/$name.ptx"
}
while read -r name _; do
    build_image "$name" </dev/null
done <"$src/modules.txt"
python3 -B "$src/launch_abi.py" "$out/images" --target "${TRITIUM_OXIDE_TARGET:-sm_89}"
arch=${TRITIUM_OXIDE_TARGET:-sm_89}
python3 "$src/bundle.py" "$out/images" "$out/tritium-$arch.tar" --target "$arch"
