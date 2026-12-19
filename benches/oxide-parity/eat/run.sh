#!/usr/bin/env bash
set -euo pipefail
src=$(dirname "$(realpath "$0")")
cd "${1:?build directory}"
for trial in 1 2; do
    nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv
    timeout 150 ./eat-parity nvcc.ptx ptx/eat.ptx 60 > "trial$trial.csv"
    python3 "$src/../report.py" "trial$trial.csv"
done
timeout 180 compute-sanitizer --tool memcheck --error-exitcode 42 ./eat-parity nvcc.ptx ptx/eat.ptx 0
