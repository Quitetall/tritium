#!/usr/bin/env bash
set -euo pipefail
src=$(dirname "$(realpath "$0")")
out=$(realpath "$2")
bash "$src/device.sh" "$1" "$out" residual
nvcc -ptx -arch=compute_75 -O3 --fmad=false "$src/../../crates/tritium-cuda/kernels/decode.cu" -o "$out/decode.ptx"
nvcc -ptx -arch=compute_89 -O3 --fmad=false "$src/../../crates/tritium-cuda/kernels/decode.cu" -o "$out/ada.ptx"
g++ -Wall -Wextra -Werror -std=c++20 -O3 -I"${CUDA_HOME:-/usr/local/cuda}/include" "$src/parity.cpp" -lcuda -o "$out/parity"
