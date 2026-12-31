#!/usr/bin/env bash
# Extend a fresh CUDA Rust bundle for the optional qwen4-long server.
set -euo pipefail
src=$(dirname "$(realpath "$0")")
target=${TRITIUM_OXIDE_TARGET:?select one target}
root=$(realpath "${2:?fresh copy of full image root}")
python3 -B "$src/launch_abi.py" "$root" --target "$target"
mkdir "$root/qsa_half"
bash "$src/device.sh" "$1" "$root/qsa_half" qsa_half
python3 -B "$src/qsa_half_abi.py" "$root/qsa_half/ptx/qsa_half.ptx" "$target"
