#!/usr/bin/env bash
set -euo pipefail
src=$(dirname "$(realpath "$0")")
cd "${1:?build directory}"
sha256sum -c --strict SHA256SUMS
timeout 10 nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv
for base in general decode; do
    args=(residual "controls/$base.ptx" residual/ptx/residual.ptx)
    timeout 100 ./parity "${args[@]}" 60 > "$base.csv"
    timeout 20 python3 -B "$src/report.py" "$base.csv"
    for tool in memcheck synccheck; do
        timeout 210 compute-sanitizer --tool "$tool" --error-exitcode 42 ./parity "${args[@]}" 0
    done
done
