#!/usr/bin/env bash
# Run from the repository root, in a build slot with an external Cargo target.
set -euo pipefail
src=$(dirname "$(realpath "$0")")
model=$(realpath "${1:?P2 Q8 checkpoint directory}")
out=$(realpath "${2:?empty external directory}")
test -z "$(ls -A "$out")"
for pair in before:d1070bb74469505ce3294bb00d3280fd6a40b0d6 after:56f861eaf971188ab069e8d2d536a3266ac8a6c5; do
  git show "${pair#*:}:crates/tritium-format/src/multiplane_d2.rs" > "$out/${pair%:*}.rs"
done
install -m644 "$src/packMeasure.rs" "$out/main.rs"
timeout 240 env CARGO_PROFILE_RELEASE_PANIC=unwind cargo build --release --locked -p tritium-format --message-format=json-render-diagnostics >"$out/build.jsonl"
half=$(python3 -B - "$out/build.jsonl" <<'PY'
from pathlib import Path
import json, sys
with Path(sys.argv[1]).open() as log:
    print(next(p for r in map(json.loads, log) if r.get("target", {}).get("name")=="half"
               for p in r["filenames"] if p.endswith(".rlib")))
PY
)
rustc -vV
timeout 80 rustc -C opt-level=3 -C codegen-units=1 --edition=2024 --extern half="$half" \
    -L "dependency=$(dirname "$half")" "$out/main.rs" -o "$out/run"
sha256sum "$out"/*.rs "$out/run" "$half"
for i in 1 2; do
    timeout 360 python3 -B "$src/packRun.py" "$model" "$out/run" "$out/pack$i.csv"
done
timeout 20 python3 -B "$src/verify.py" "$out/pack1.csv" "$out/pack2.csv"
