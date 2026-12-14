#!/usr/bin/env bash
set -euo pipefail
exe=$(realpath "$1")
model=$(realpath "$2")
dest=$(realpath "$3")
export TRITIUM_KV=f32 TRITIUM_KERNEL_TIER=exact TRITIUM_LM_HEAD=f16
for mode in base dispatch fusion both both fusion dispatch base; do
    prefix="$dest/$mode"
    if test -f "$prefix.jsonl"; then prefix="$prefix-repeat"; fi
    test ! -e "$prefix.jsonl"
    nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv > "$prefix.gpu"
    TRITIUM_GEMV_PILOT="$mode" timeout 120 "$exe" "$model" "$prefix.bin" > "$prefix.jsonl" 2>"$prefix.log"
    grep -m1 'pilot oxide=' "$prefix.log"
    sha256sum "$prefix.bin" > "$prefix.sha256"
    cmp "$dest/base.bin" "$prefix.bin"
    if test "$prefix" != "$dest/base"; then /usr/bin/rm "$prefix.bin"; fi
done
