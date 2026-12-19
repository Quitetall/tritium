#!/usr/bin/env bash
set -euo pipefail
src=$(dirname "$(realpath "$0")")
cd "${1:?build directory}"
shift
for warps in "$@"; do
    nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv
    timeout 100 ./parity 60 "$warps" > "warp$warps.csv" 2> "warp$warps.log"
    python3 "$src/report.py" "warp$warps.csv"
done
