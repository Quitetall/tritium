#!/usr/bin/env bash
# Run in a build slot with this script and its sibling probe in the same directory.
set -euo pipefail
src=$(dirname "$(realpath "$0")")
out=$(realpath "${1:?pass an empty scratch directory}")
test -d "$out" && test ! -e "$out/probe"
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
export CARGO_INCREMENTAL=0
cargo build --locked --release -p tritium-format --message-format=json >"$out/artifacts"
library() {
    jq -r --arg name "$1" 'select(.target.name == $name and .filenames) |
        .filenames[] | select(endswith(".rlib"))' "$out/artifacts" | sort -u
}
fmt=$(library tritium_format)
half=$(library half)
test -f "$half" && test -f "$fmt"
rustc --edition 2024 -Cpanic=abort -Copt-level=3 --crate-name reader_probe \
    --extern "half=$half" --extern "tritium_format=$fmt" \
    -L "dependency=$(dirname "$half")" "$src/probe.rs" -o "$out/probe"
sha256sum "$src/probe.rs" "$out/probe"
