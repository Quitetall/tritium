#!/usr/bin/env bash
set -euo pipefail
src=$(dirname "$(realpath "$0")")
out=$(realpath "${1:?build directory}")
cd "$src/../../.."
cargo build --locked -q -p tritium-train --lib --message-format=json > "$out/cpu.jsonl"
python3 - "$out" "$src" <<'PY'
import json, pathlib, subprocess, sys
out, src = map(pathlib.Path, sys.argv[1:])
with (out/'cpu.jsonl').open() as log:
    paths = next(r['filenames'] for r in map(json.loads,log)
                 if r.get('target',{}).get('name') == 'tritium_train' and r['reason']=='compiler-artifact')
rlib = next(p for p in paths if p.endswith('.rlib'))
deps = next(pathlib.Path(p).parent for p in paths if p.endswith('.rmeta'))
subprocess.run(['rustc','--edition=2024','--crate-type=staticlib','--extern',
                'tritium_train='+rlib,'-L','dependency='+str(deps),src/'oracle.rs',
                '-o',out/'liboracle.a'],check=True,timeout=90)
PY
nvcc -ptx -O3 --fmad=false -arch=compute_89 "$src/eat.cu" -o "$out/nvcc.ptx"
g++ -O3 -Wall -Wextra -Werror -std=c++20 -I"${CUDA_HOME:-/opt/cuda}/include" \
    "$src/parity.cpp" "$out/liboracle.a" -lcuda -ldl -lpthread -o "$out/eat-parity"
