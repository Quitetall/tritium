#!/usr/bin/env bash
# Optional CPU comparator only. Generate bindings from the exact external header.
set -euo pipefail
input=$(realpath "${1:?pinned Microsoft BitNet checkout}")
build=$(realpath "${2:?CPU CMake build directory}")
out=$(realpath "${3:?empty external output directory}")
here=$(dirname "$(realpath "$0")")
llama="$input/3rdparty/llama.cpp"
test "$(git -C "$input" rev-parse HEAD)" = 0b341e582afbf9e1011f24744b554c96a3477eb5
test "$(git -C "$llama" rev-parse HEAD)" = 390c307752ab78fd8189f359d6954c9ba1be74af
git -C "$llama" diff --quiet HEAD -- include/llama.h ggml/include
test -f "$build/bin/libllama.so"
test ! -e "$out/bindings.rs"
mkdir "$out/generator"
cat > "$out/generator/Cargo.toml" <<'MANIFEST'
[workspace]
[package]
name = "bitnet-comparison-ffi"
version = "0.0.0"
edition = "2024"
[[bin]]
name = "headers"
path = "headers.rs"
[dependencies]
bindgen = { version = "=0.73.2", default-features = false, features = ["runtime"] }
MANIFEST
cat > "$out/generator/headers.rs" <<'GEN'
fn main() {
    let root = std::env::args().nth(1).expect("submodule checkout");
    let out = std::env::args().nth(2).expect("bindings");
    bindgen::Builder::default()
        .header(format!("{root}/include/llama.h"))
        .clang_arg(format!("-I{root}/ggml/include"))
        .allowlist_function("llama_(backend_init|backend_free|model_default_params|model_load_from_file|model_free|context_default_params|init_from_model|free|model_get_vocab|vocab_n_tokens|get_memory|memory_clear|batch_get_one|decode|get_logits_ith)")
        .generate_comments(false)
        .layout_tests(true)
        .generate().expect("parse external C API")
        .write_to_file(out).expect("write bindings");
}
GEN
/usr/bin/cp "$here/bitnet-bindings.lock" "$out/generator/Cargo.lock"
cargo run --quiet --locked --manifest-path "$out/generator/Cargo.toml" -- "$llama" "$out/bindings.rs"
BITNET_BINDINGS="$out/bindings.rs" rustc --edition 2024 -O -D warnings -L native="$build/bin" -l llama \
    -C link-arg="-Wl,-rpath,$build/bin" \
    "$here/bitnet.rs" -o "$out/bitnet"
sha256sum "$out/bitnet" "$out/bindings.rs" "$llama/include/llama.h" "$build/bin/"*.so
