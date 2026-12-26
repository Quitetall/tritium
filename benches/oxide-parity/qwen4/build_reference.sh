#!/usr/bin/env bash
# Prepare test-only reference PTX independently of the optimized serving overlay.
set -euo pipefail
here=$(dirname "$(realpath "$0")")
src=$(realpath "$here/../../../crates/tritium-cuda-kernels")
out=$(realpath "${2:?fresh output directory}")
mkdir "$out/reference"
cat "$src/device/resident_common.rs" "$src/device/qwen4_resident.rs" "$here/draft_reference.rs" >"$out/reference/reference.rs"
timeout 300 bash "$src/device.sh" "$1" "$out/reference" reference "$out/reference/reference.rs"
timeout 30 ptxas -arch="${TRITIUM_OXIDE_TARGET:-sm_89}" "$out/reference/ptx/reference.ptx" -o "$out/reference/test.cubin"
install -m 644 "$out/reference/ptx/reference.ptx" "$out/qwen4_resident.ptx"
