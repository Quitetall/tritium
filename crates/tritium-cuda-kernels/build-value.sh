#!/usr/bin/env bash
# Extend a fresh copy of a complete bundle. Never alter an installed image.
set -euo pipefail
src=$(dirname "$(realpath "$0")")
target=${TRITIUM_OXIDE_TARGET:?select one target}
root=$(realpath "${2:?fresh copy of full image root}")
python3 -B "$src/launch_abi.py" "$root" --target "$target"
mkdir "$root/value"
bash "$src/device.sh" "$1" "$root/value" value
python3 -B "$src/value_abi.py" "$root/value/ptx/value.ptx" "$target"
