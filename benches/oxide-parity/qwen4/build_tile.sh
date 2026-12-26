#!/usr/bin/env bash
# Compile the standalone Ada Q8 experiment outside the host workspace.
set -euo pipefail
src=$(realpath "${1:?cuda-rust checkout}")
out=$(realpath "${2:?external output directory}")
here=$(dirname "$(realpath "$0")")
test "$(git -C "$src" rev-parse HEAD)" = 6450374d9b346a46c0de11f283ebd4d8db036622
mkdir "$out/tile"
python3 - "$here" "$src" "$out/tile" <<'PY'
import json
from pathlib import Path
import sys
here, src, out = map(Path,sys.argv[1:])
with (out/"Cargo.toml").open("x") as f:
    f.write(f"""[workspace]
[package]
name = "qwen4_tile_test"
version = "0.1.0"
edition = "2021"
[[bin]]
name = "tile"
path = {json.dumps(str(here / "tile_q8.rs"))}
[dependencies.cutile]
path = {json.dumps(str(src / "cutile-rs/cutile"))}
""")
PY
/usr/bin/cp "$here/tile.lock" "$out/tile/Cargo.lock"
env -u RUSTC_BOOTSTRAP RUSTUP_TOOLCHAIN=1.100.1 cargo run --locked \
    --manifest-path "$out/tile/Cargo.toml" -- "$out/tile.bc"
tileiras --gpu-name sm_89 --opt-level 3 -o "$out/tile.cubin" "$out/tile.bc"
