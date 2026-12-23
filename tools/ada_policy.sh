#!/usr/bin/env bash
# Run in a build slot with nvcc and the installed Ada images, no PTX overrides.
set -eu
T=$(mktemp -d "${TMPDIR:-/tmp}/ada-policy.XXXXXXXX")
trap '/usr/bin/rm -rf -- "$T"' EXIT
expect_fail(){
 name=$1
 pattern=$2
 shift 2
 if timeout 100 env "$@" cargo check --locked -p tritium-cuda --features cuda >$T/$name.log 2>&1; then exit 1;fi
 grep -F "$pattern" $T/$name.log
}
expect_fail arch 'TRITIUM_OXIDE_TARGET expects' TRITIUM_OXIDE_TARGET=sm_81
expect_fail manual 'portable Rust images require a complete bundle' TRITIUM_OXIDE_TARGET=sm_80 TRITIUM_GENERAL_OXIDE_PTX=$T/missing
expect_fail wrong_arch 'unrecognized qwen4_oxide ABI' TRITIUM_OXIDE_TARGET=sm_80 TRITIUM_CUDA_IMAGES="${TRITIUM_CUDA_IMAGES:-${XDG_DATA_HOME:-$HOME/.local/share}/tritium/sm_89}"
expect_fail typo 'expects auto, rust or nvcc' TRITIUM_CUDA_BACKEND=bogus
expect_fail badmode 'nvcc conflicts' TRITIUM_CUDA_BACKEND=nvcc TRITIUM_GENERAL_OXIDE_PTX=$T/missing
expect_fail stale 'missing Ada CUDA Rust images' CUDA_COMPUTE_CAP=89 TRITIUM_CUDA_IMAGES=$T/missing
timeout 150 env CUDA_COMPUTE_CAP=80 TRITIUM_CUDA_IMAGES=$T/missing cargo check --locked -p tritium-cuda --features cuda >$T/nonada.log 2>&1
timeout 150 env CUDA_COMPUTE_CAP=89 cargo check --locked -p tritium-cuda --features cuda >$T/ada.log 2>&1
grep 'CUDA Rust sm_89 images selected' $T/ada.log
