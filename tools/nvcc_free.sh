#!/usr/bin/env bash
# Run inside a build slot from the repository root with validated image paths.
set -euo pipefail
case "${1:-rust}" in
  rust) unset TRITIUM_DECODE_COMPAT_PTX ;;
  compat) unset TRITIUM_GENERAL_OXIDE_PTX; : "${TRITIUM_DECODE_COMPAT_PTX:?compat needs pinned legacy decode PTX}" ;;
  *) echo "expected rust or compat" >&2; exit 2 ;;
esac
export TRITIUM_NVCC_FREE=${1:-rust}
if [[ ${TRITIUM_CHECK_ONLY:-0} != 0 ]]; then
  echo "check-only builds cannot pass the NVCC-free gate" >&2
  exit 2
fi
# Pin the compiler policy in build.rs as well. A PATH shim alone misses
# absolute invocations. Trace executed and opened paths, never file contents.
work=$(mktemp -d "${TMPDIR:-/tmp}/tritium-nvcc.XXXXXXXX")
trap '/usr/bin/rm -rf -- "$work"' EXIT
export CUDA_HOME="$work" CUDA_PATH="$work"
mkdir "$work/bin"
printf '#!/bin/sh\nexit 97\n' >"$work/bin/nvcc"
chmod +x "$work/bin/nvcc"
export PATH="$work/bin:$PATH"
# A new marker forces the CUDA build script to rerun on warm builds.
export TRITIUM_NVCC_GATE_RUN="$work"
timeout 480 strace -f -qq -e trace=execve,execveat,open,openat,openat2 -s 256 -o "$work/trace" \
  cargo build --locked --release -p tritium-cuda --features cuda
if grep -Eq 'execve(at)?\([^"]*"([^"]*/)?nvcc(\.exe)?"' "$work/trace"; then
  echo "NVCC invocation during CUDA build" >&2
  exit 1
fi
grep -Eq 'execve(at)?\([^"]*"[^"]*/tritium-cuda-[^/]+/build-script-build"' "$work/trace" ||
  { echo "missing CUDA build-script execution" >&2; exit 1; }
if [[ $TRITIUM_NVCC_FREE == rust ]] && grep -Eq 'open(at2?)?\([^"]*"([^"]*/)?kernels/[^"]+\.cuh?"[^)]*\) += [0-9]+' "$work/trace"; then
  echo "CUDA C++ source opened during the Rust-only build" >&2
  exit 1
fi
echo "NVCC-free build passed ($TRITIUM_NVCC_FREE)"
