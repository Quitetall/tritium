#!/usr/bin/env bash
# Generate a single device module: resident target, routed experts, draft,
# MoE and ordered multi-row DeltaNet. Run under priority-build.
set -euo pipefail
root=$(git --no-pager rev-parse --show-toplevel)
out=$(realpath "${2:?empty external output directory}")
test -d "$out"
test ! -e "$out/qwen4.rs"
export CUDA_OXIDE_LLC=${CUDA_OXIDE_LLC:-$(command -v llc)}
export CUDA_OXIDE_OPT=${CUDA_OXIDE_OPT:-$(command -v opt)}
export CUDA_OXIDE_LLVM_LINK=${CUDA_OXIDE_LLVM_LINK:-$(command -v llvm-link)}
# Oxide requires a single compilation unit. Keep the original kernel names.
python3 - "$root" "$out" <<'PY'
from pathlib import Path
import sys
root,out=map(Path,sys.argv[1:])
with (out/"qwen4.rs").open("x") as bundle:
    bundle.write((root/"crates/tritium-cuda/kernels/oxide/qwen4.rs").read_text())
    for part in ("deltanet", "qwen4_moe"):
        source=(root/f"benches/oxide-parity/decode/{part}.rs").read_text()
        bundle.write("\n"+source[source.index("#[kernel]"):])
    source=(root/"crates/tritium-cuda/kernels/oxide/qwen4_screen.rs").read_text()
    bundle.write("\n"+source[source.index("#[kernel]"):])
PY
bash "$root/benches/oxide-parity/device.sh" "$1" "$out" qwen4 "$out/qwen4.rs"
test -s "$out/ptx/qwen4.ptx"
ptxas -arch=sm_89 "$out/ptx/qwen4.ptx" -o "$out/qwen4.cubin"
