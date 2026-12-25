#!/usr/bin/env bash
# Run inside a build slot with the pinned NVIDIA/cuda-rust checkout.
set -euo pipefail
src=$(dirname "$(realpath "$0")")
oxide=$(realpath "${1:?cuda-rust checkout}")/cuda-oxide
out=$(realpath "${2:?empty build directory}")
test "$(git -C "$oxide" rev-parse HEAD)" = 6450374d9b346a46c0de11f283ebd4d8db036622
name=${3:?kernel name}
[[ "$name" =~ ^[a-z][a-z0-9_]*$ ]] || { echo "invalid device crate name" >&2; exit 2; }
mkdir "$out/kernel" "$out/ptx"
export RUSTUP_TOOLCHAIN=1.99.1 RUSTC_BOOTSTRAP=1 CUDA_OXIDE_TARGET=${TRITIUM_OXIDE_TARGET:-sm_89} CUDA_OXIDE_NO_FMA=1
case "$CUDA_OXIDE_TARGET" in
    sm_75|sm_80|sm_89) ;;
    *) echo "expected sm_75, sm_80 or sm_89" >&2; exit 2 ;;
esac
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
# Only the package name changes across these isolated device crates.
sed "s/^name = \"tritium-device\"$/name = \"$name\"/" "$src/device.lock" >"$out/kernel/Cargo.lock"
input=${4:-$src/device/$name.rs}
case "$name" in
    qwen35_decode|qwen4_resident|dflash)
        cat "$src/device/resident_common.rs" "$input" >"$out/kernel/$name.rs" ;;
    *) /usr/bin/cp "$input" "$out/kernel/" ;;
esac
flags=('--check-cfg=cfg(tritium_sm75)')
if [[ $CUDA_OXIDE_TARGET == sm_75 ]]; then
    flags+=(--cfg tritium_sm75)
    case "$name" in
        imma|dflash|salt_mma|decode)
            cat "$src/device/turing.rs" >>"$out/kernel/$name.rs" ;;
    esac
fi
backend=${CUDA_OXIDE_BACKEND:?absolute path to librustc_codegen_cuda.so}
test -f "$backend"
# Keep the standalone legacy harnesses on their existing ABI pins.
case "$name" in
    semantic|tq|imma|salt|salt_mma|deltanet|qwen4_moe|qwen35_decode|qwen4_resident|dflash|decode|general|qualification|eat|qtea|train|qwen4)
        export RUSTC_WORKSPACE_WRAPPER="$src/rustc-device.sh" ;;
esac
# The existing decode PTX was built with incremental MIR lowering.
# Preserve that lowering, regardless of the calling Cargo profile.
# Each image uses its own freshly generated device crate.
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 CARGO_PROFILE_RELEASE_LTO=false
case "$name" in
    decode) export CARGO_INCREMENTAL=1 ;;
    *) export CARGO_INCREMENTAL=0 ;;
esac
# The device backend requires both flags for every crate. JumpThreading copies
# barriers and warp shuffles into thread-dependent branches. Cargo reads the
# encoded form first, so a caller's RUSTFLAGS cannot replace them.
export CARGO_ENCODED_RUSTFLAGS=$'-Zmir-enable-passes=-JumpThreading\x1f-Zalways-encode-mir'
cargo rustc --locked --manifest-path "$out/kernel/Cargo.toml" --release --lib -- "${flags[@]}" -Zcodegen-backend="$backend"
