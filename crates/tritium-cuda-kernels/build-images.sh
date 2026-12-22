#!/usr/bin/env bash
# Build all production replacements together in a fresh, external directory.
set -euo pipefail
src=$(dirname "$(realpath "$0")")
checkout=$(realpath "${1:?NVIDIA cuda-rust checkout}")
out=$(realpath "${2:?empty output directory}")
mkdir "$out/images"
build_image() {
    local name=$1 key=$2
    local dir="$out/images/$name"
    mkdir "$dir"
    if [[ $name == decode ]]; then
        bash "$src/decode.sh" "$checkout" "$dir"
    else
        bash "$src/device.sh" "$checkout" "$dir" "$name"
    fi
    test -s "$dir/ptx/$name.ptx"
    printf 'export %s=%q\n' "$key" "$dir/ptx/$name.ptx" >>"$out/images/env.tmp"
}
build_image semantic TRITIUM_SEMANTIC_OXIDE_PTX
build_image tq TRITIUM_TQ_OXIDE_PTX
build_image imma TRITIUM_IMMA_OXIDE_PTX
build_image salt TRITIUM_SALT_OXIDE_PTX
build_image salt_mma TRITIUM_SALT_MMA_OXIDE_PTX
build_image deltanet TRITIUM_DELTANET_OXIDE_PTX
build_image qwen4_moe TRITIUM_QWEN4_MOE_OXIDE_PTX
build_image qwen35_decode TRITIUM_QWEN35_OXIDE_PTX
build_image qwen4_resident TRITIUM_QWEN4_OXIDE_PTX
build_image dflash TRITIUM_DFLASH_OXIDE_PTX
build_image eat TRITIUM_EAT_OXIDE_PTX
build_image train TRITIUM_TRAIN_OXIDE_PTX
build_image qtea TRITIUM_QTEA_OXIDE_PTX
build_image qualification TRITIUM_QUALIFICATION_OXIDE_PTX
build_image general TRITIUM_GENERAL_OXIDE_PTX
build_image decode TRITIUM_GEMV_PILOT_PTX
mkdir "$out/images/qwen4"
bash "$src/../../benches/oxide-parity/qwen4/build.sh" "$checkout" "$out/images/qwen4"
printf 'export TRITIUM_QWEN4_SERVING_PTX=%q\n' "$out/images/qwen4/ptx/qwen4.ptx" >>"$out/images/env.tmp"
/usr/bin/mv "$out/images/env.tmp" "$out/images/env.sh"
