#!/usr/bin/env bash
# Run inside a build slot from the repository root with validated image paths.
set -euo pipefail
if [[ ${1:-rust} != rust ]]; then
    echo "only Rust images are accepted" >&2
    exit 2
fi
python3 -B -m unittest scripts.tests.test_cuda_source_policy
export TRITIUM_NVCC_FREE=rust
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
timeout 480 strace -ff -qq -y -s 4096 -e signal=none \
  -e trace=execve,execveat,open,openat,openat2 -o "$work/syscalls" \
  cargo build --locked --release -p tritium-cuda --features cuda \
    --message-format=json-render-diagnostics >"$work/cargo.jsonl"
timeout 90 python3 -B tools/cuda_runtime.py --verify-build-trace "$work"
echo "NVCC-free build passed ($TRITIUM_NVCC_FREE)"
