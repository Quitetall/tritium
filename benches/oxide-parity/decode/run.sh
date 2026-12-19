#!/usr/bin/env bash
# Compare full Rust single-token graph to matched NVCC and mixed implementations.
set -euo pipefail
exe=$(realpath "$1")
model=$(realpath "$2")
out=$(realpath "$3")
export TRITIUM_KV=f32 TRITIUM_KERNEL_TIER=exact TRITIUM_LM_HEAD=f16
unset TRITIUM_AUDIT_HEAD TRITIUM_FULL_HEAD
for mode in base both exhaustive rust rust exhaustive both base; do
    dest="$out/$mode"
    if test -f "$dest.jsonl"; then dest="$dest-repeat"; fi
    test ! -e "$dest.jsonl"
    nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv > "$dest.gpu"
    pilot=$mode
    unset TRITIUM_FULL_HEAD
    if test "$mode" = exhaustive; then
        export TRITIUM_FULL_HEAD=1
        pilot=rust
    fi
    TRITIUM_GEMV_PILOT="$pilot" timeout 150 "$exe" "$model" "$dest.bin" > "$dest.jsonl" 2>"$dest.log"
    if test "$pilot" = rust; then grep -F 'Oxide BitNet decode graph and greedy argmax active' "$dest.log"; fi
    sha256sum "$dest.bin" > "$dest.sha256"
    cmp "$out/base.bin" "$dest.bin"
    if test "$dest" != "$out/base"; then /usr/bin/rm "$dest.bin"; fi
done
