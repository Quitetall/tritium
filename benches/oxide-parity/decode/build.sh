#!/usr/bin/env bash
set -euo pipefail
src=$(dirname "$(realpath "$0")")
out=$(realpath "$2")
# Generate both projection ABIs from the tested, byte-identical GEMV body.
python3 - "$src" "$out" <<'PY'
from pathlib import Path
import sys
src,out=map(Path,sys.argv[1:])
s=(src.parent/'gemv/gemv.rs').read_text()
extra=s[s.index('#[kernel]'):].replace('fn gemv(', 'fn gemv_add(').replace('    out: *mut f32,','    residual: *const f32,\n    out: *mut f32,')
assert extra.count('= sum as f32 *')==1
assert extra.count("= sum as f32 * *scale.add(row as usize) * *act;")==1 and "residual: *const f32" in extra and "fn gemv_add(" in extra
extra=extra.replace('= sum as f32 * *scale.add(row as usize) * *act;', '= *residual.add(row as usize) + (sum as f32 * *scale.add(row as usize) * *act);')
(out/'decode.rs').write_text(s+extra+(src/'decode.rs').read_text())
PY
bash "$src/../device.sh" "$1" "$out" decode "$out/decode.rs"
test -s "$out/ptx/decode.ptx"
