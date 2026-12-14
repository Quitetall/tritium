#!/usr/bin/env bash
set -euo pipefail
src=$(dirname "$(realpath "$0")")
out=$(realpath "${1:?build directory}")
cd "$out"
shopt -s nullglob
files=(ptx/*.ptx)
[[ ${#files[@]} == 1 ]]
candidate=${files[0]}
entry=$(awk '/\.entry / && /residual_add_f32/ {sub(/\(.*/, "", $NF); print $NF}' "$candidate")
[[ "$entry" =~ ^[a-zA-Z_0-9]+$ ]]
nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv
for base in decode ada; do
    timeout 90 ./parity "$base.ptx" "$candidate" "$entry" 60 > "$base.csv"
    python3 "$src/report.py" "$base.csv"
done
timeout 120 compute-sanitizer --tool memcheck --error-exitcode 42 ./parity decode.ptx "$candidate" "$entry" 0
