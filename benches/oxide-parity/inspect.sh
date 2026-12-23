#!/usr/bin/env bash
# Offline assembly is a diagnostic. The benchmark loads PTX directly.
set -euo pipefail
cd "${1:?build directory}"
for file in controls/general.ptx controls/decode.ptx residual/ptx/residual.ptx; do
    name=$(basename "$file" .ptx)
    timeout 40 ptxas -arch=sm_89 -O3 -e residual_add_f32 "$file" -o "$name.cubin"
    timeout 20 cuobjdump --dump-sass "$name.cubin" |
        awk '/Function :/ {show=($3=="residual_add_f32")} show && /;/ {print}' > "$name.sass"
    test -s "$name.sass"
    wc -l "$name.sass"
done
