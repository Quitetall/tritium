#!/usr/bin/env bash
# Run inside a build slot with the pinned NVIDIA/cuda-rust checkout.
set -euo pipefail
src=$(dirname "$(realpath "$0")")
oxide=$(realpath "${1:?cuda-rust checkout}")/cuda-oxide
out=$(realpath "${2:?empty build directory}")
test "$(git -C "$oxide" rev-parse HEAD)" = 6450374d9b346a46c0de11f283ebd4d8db036622
name=${3:?kernel name}
mkdir "$out/kernel" "$out/ptx"
export RUSTUP_TOOLCHAIN=1.99.1 RUSTC_BOOTSTRAP=1 CUDA_OXIDE_TARGET=sm_89 CUDA_OXIDE_NO_FMA=1
export CUDA_OXIDE_PTX_DIR="$out/ptx"
cat > "$out/kernel/Cargo.toml" <<TOML
[workspace]
[package]
name = "$name"
version = "0.0.0"
edition = "2024"
[lib]
path = "$name.rs"
[dependencies]
cuda-device = { path = "$oxide/crates/cuda-device" }
cuda-macros = { path = "$oxide/crates/cuda-macros", default-features = false }
TOML
/usr/bin/cp "${4:-$src/device/$name.rs}" "$out/kernel/"
backend=${CUDA_OXIDE_BACKEND:?absolute path to librustc_codegen_cuda.so}
test -f "$backend"
cargo rustc --manifest-path "$out/kernel/Cargo.toml" --release --lib -- -Zcodegen-backend="$backend"
