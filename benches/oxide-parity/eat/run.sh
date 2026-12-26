#!/usr/bin/env bash
set -euo pipefail
src=$(dirname "$(realpath "$0")")
cd "${1:?build directory}"
sha256sum -c --strict SHA256SUMS
args=(eat eat_reference/ptx/eat_reference.ptx controls/eat.ptx)
for trial in 1 2; do
    timeout 10 nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv
    timeout 150 ./parity "${args[@]}" 60 >"trial$trial.csv"
    timeout 20 python3 -B "$src/../report.py" "trial$trial.csv"
done
for tool in memcheck synccheck; do
    timeout 210 compute-sanitizer --tool "$tool" --error-exitcode 42 ./parity "${args[@]}" 0
done
