#!/usr/bin/env bash
set -euo pipefail
src=$(dirname "$(realpath "$0")")
cd "${1:?build directory}"
sha256sum -c --strict SHA256SUMS
shift
(( $# > 0 )) || set -- 8 4 1
args=(gemv controls/tq.ptx gemv/ptx/gemv.ptx)
read_ptx=read_stream/ptx/read_stream.ptx
for warps in "$@"; do
    [[ "$warps" =~ ^[1-8]$ ]] || exit 2
    timeout 10 nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv
    timeout 140 ./parity "${args[@]}" 60 "$warps" "$read_ptx" > "warp$warps.csv" 2> "warp$warps.log"
    timeout 20 python3 -B "$src/report.py" "warp$warps.csv"
done
for tool in memcheck synccheck; do
    timeout 210 compute-sanitizer --tool "$tool" --error-exitcode 42 ./parity "${args[@]}" 0 8 "$read_ptx"
done
