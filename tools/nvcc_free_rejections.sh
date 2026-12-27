#!/usr/bin/env bash
# Reject missing, altered, partial and legacy images in a real Rust build.
set -euo pipefail
timeout 730 python3 -B tools/check_cuda_pin_cache.py
work=$(mktemp -d "${TMPDIR:-/tmp}/tritium-rejections.XXXXXXXX")
trap '/usr/bin/rm -rf -- "$work"' EXIT
reject() {
    local mode=$1 message=$2
    shift 2
    if timeout 180 env "$@" bash tools/nvcc_free.sh "$mode" >"$work/result" 2>&1; then
        echo "unexpected success for $message" >&2
        exit 1
    fi
    grep -F "$message" "$work/result" || { tail -n 12 "$work/result" >&2; exit 1; }
}
root=${TRITIUM_CUDA_IMAGES:-${XDG_DATA_HOME:-"$HOME/.local/share"}/tritium/sm_89}
export TRITIUM_OXIDE_TARGET=sm_89 TRITIUM_CUDA_IMAGES="$work/test"
mkdir "$work/test"
while read -r name _; do
    install -Dm644 "$root/$name/ptx/$name.ptx" "$work/test/$name/ptx/$name.ptx"
done <crates/tritium-cuda-kernels/modules.txt
reject rust "check-only builds cannot pass" TRITIUM_CHECK_ONLY=1
reject compat "only Rust images"
reject rust "legacy decode image rejected" TRITIUM_DECODE_COMPAT_PTX="$work/legacy.ptx"
reject rust "partial CUDA image override" TRITIUM_EAT_OXIDE_PTX="$work/fake.ptx"
for spec in 'tq tq2_0_add' 'eat eat' 'general decode' 'decode pilot' 'qwen4 qwen4_oxide'; do
    read -r name output <<< "$spec"
    file="$work/test/$name/ptx/$name.ptx"
    /usr/bin/mv "$file" "$file.orig"
    reject rust "read Oxide image"
    printf '\n' >"$file"
    reject rust "unrecognized $output ABI"
    /usr/bin/mv -f "$file.orig" "$file"
done
