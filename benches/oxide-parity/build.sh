#!/usr/bin/env bash
# Run inside a build slot with the pinned NVIDIA/cuda-rust checkout.
set -euo pipefail
src=$(dirname "$(realpath "$0")")
oxide=$(realpath "${1:?cuda-rust checkout}")/cuda-oxide
out=$(realpath "${2:?empty build directory}")
test "$(git -C "$oxide" rev-parse HEAD)" = 6450374d9b346a46c0de11f283ebd4d8db036622
mkdir "$out/kernel" "$out/ptx"
export RUSTUP_TOOLCHAIN=1.99.1 RUSTC_BOOTSTRAP=1 CUDA_OXIDE_TARGET=sm_89 CUDA_OXIDE_NO_FMA=1
export CUDA_OXIDE_PTX_DIR="$out/ptx"
cat > "$out/kernel/Cargo.toml" <<TOML
[workspace]
[package]
name = "residual"
version = "0.0.0"
edition = "2024"
[lib]
path = "residual.rs"
[dependencies]
cuda-device = { path = "$oxide/crates/cuda-device" }
cuda-macros = { path = "$oxide/crates/cuda-macros", default-features = false }
TOML
/usr/bin/cp "$src/residual.rs" "$out/kernel/"
nvcc -ptx -arch=compute_75 -O3 --fmad=false "$src/../../crates/tritium-cuda/kernels/decode.cu" -o "$out/decode.ptx"
nvcc -ptx -arch=compute_89 -O3 --fmad=false "$src/../../crates/tritium-cuda/kernels/decode.cu" -o "$out/ada.ptx"
g++ -Wall -Wextra -Werror -std=c++20 -O3 -I"${CUDA_HOME:-/usr/local/cuda}/include" "$src/parity.cpp" -lcuda -o "$out/parity"
backend=${CUDA_OXIDE_BACKEND:?absolute path to librustc_codegen_cuda.so}
test -f "$backend"
cargo rustc --manifest-path "$out/kernel/Cargo.toml" --release --lib -- -Zcodegen-backend="$backend"
