#!/usr/bin/env bash
set -euo pipefail
src=$(dirname "$(realpath "$0")")
out=$(realpath "$1")
nvcc -ptx -O3 -arch=compute_75 "$src/../../../crates/tritium-cuda/kernels/tq2_0_add.cu" -o "$out/nvcc.ptx"
nvcc -ptx -O3 -arch=compute_89 "$src/read.cu" -o "$out/read.ptx"
g++ -std=c++20 -O3 -Wall -Wextra -Werror -I"${CUDA_HOME:-/opt/cuda}/include" "$src/parity.cpp" -lcuda -o "$out/parity"
