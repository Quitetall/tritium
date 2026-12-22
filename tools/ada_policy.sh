#!/usr/bin/env bash
# Verify target selection without loading a GPU. Use a complete SM 89 root.
set -euo pipefail
T=$(mktemp -d "${TMPDIR:-/tmp}/ada-policy.XXXXXXXX")
trap '/usr/bin/rm -rf -- "$T"' EXIT
unset TRITIUM_OXIDE_TARGET TRITIUM_CHECK_ONLY TRITIUM_NVCC_FREE TRITIUM_CUDA_BACKEND
root=${TRITIUM_CUDA_IMAGES:-${XDG_DATA_HOME:-"$HOME/.local/share"}/tritium/sm_89}
export TRITIUM_CUDA_IMAGES="$root"
expect_fail() {
    local name=$1 pattern=$2
    shift 2
    if timeout 160 env "$@" cargo check --locked -p tritium-cuda --features cuda >"$T/$name.log" 2>&1; then
        echo "unexpected success for $name" >&2
        exit 1
    fi
    grep -F "$pattern" "$T/$name.log" || { tail -12 "$T/$name.log"; exit 1; }
}
expect_fail arch 'TRITIUM_OXIDE_TARGET expects' TRITIUM_OXIDE_TARGET=sm_81
expect_fail manual 'partial CUDA image override' TRITIUM_OXIDE_TARGET=sm_80 TRITIUM_GENERAL_OXIDE_PTX="$T/missing"
expect_fail wrong_arch 'unrecognized semantic_additive ABI' TRITIUM_OXIDE_TARGET=sm_80
expect_fail turing 'unrecognized semantic_additive ABI' CUDA_COMPUTE_CAP=7.5
expect_fail typo 'expects auto or rust' TRITIUM_CUDA_BACKEND=bogus
expect_fail legacy 'expects auto or rust' TRITIUM_CUDA_BACKEND=nvcc
expect_fail obsolete 'CUDA_COMPUTE_CAP must name' CUDA_COMPUTE_CAP=70
expect_fail stale 'missing sm_89 Rust images' CUDA_COMPUTE_CAP=89 TRITIUM_CUDA_IMAGES="$T/missing"
expect_fail nonada 'missing sm_80 Rust images' CUDA_COMPUTE_CAP=80 TRITIUM_CUDA_IMAGES="$T/missing"
timeout 150 env CUDA_COMPUTE_CAP=8.9 cargo check --locked -p tritium-cuda --features cuda >"$T/ada.log" 2>&1
grep 'CUDA Rust sm_89 images selected' "$T/ada.log"
