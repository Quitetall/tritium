#!/usr/bin/env bash
# Compile comparison data separately. Both controls and candidates have
# independent scalar Rust correctness checks in the common host binary.
set -euo pipefail
src=$(dirname "$(realpath "$0")")
checkout=$(realpath "${1:?NVIDIA cuda-rust checkout}")
out=$(realpath "${2:?empty build directory}")
images=$(realpath "${TRITIUM_CUDA_IMAGES:?set to installed sm_89 bundle}")
cd "$src/../.."
export TRITIUM_OXIDE_TARGET=sm_89 TRITIUM_CUDA_IMAGES="$images"
timeout 30 python3 -B crates/tritium-cuda-kernels/launch_abi.py "$images" --target sm_89
mkdir "$out/controls"
for item in general decode tq eat; do
    install -m644 "$images/$item/ptx/$item.ptx" "$out/controls/$item.ptx"
done
for name in residual gemv eat_reference read_stream; do
    mkdir "$out/$name"
    case "$name" in
        eat_reference) input="$src/eat/eat_reference.rs" ;;
        read_stream) input="$src/gemv/read_stream.rs" ;;
        *) input="$PWD/crates/tritium-cuda-kernels/device/$name.rs" ;;
    esac
    timeout 300 bash "$src/device.sh" "$checkout" "$out/$name" "$name" "$input"
done
timeout 15 python3 -B - "$out" <<'ABI'
from pathlib import Path
import sys
sys.path.insert(0, "crates/tritium-cuda-kernels")
from launch_abi import image_entries, verify_module
out = Path(sys.argv[1])
for name in ("residual", "gemv", "eat_reference", "read_stream"):
    text = (out/name/"ptx"/f"{name}.ptx").read_text()
    if name in ("residual", "gemv"):
        verify_module(name, text, "sm_89")
        continue
    expected = ({"eat_step": ["ptr", "ptr", "ptr", "u32", "f64"]}
                if name == "eat_reference" else {"read_stream": ["ptr", "ptr"]})
    if image_entries(text, "sm_89") != expected:
        raise ValueError(f"{name} ABI mismatch")
ABI
# These files are trusted build inputs. Record the exact host executable
# path Cargo used, including when its target directory has been overridden.
timeout 540 cargo build --locked --release -p tritium-cuda --features cuda \
    --example oxide_parity --message-format=json-render-diagnostics >"$out/host.jsonl"
python3 -B - "$out" <<'PY'
from pathlib import Path
import json, shutil, sys
out = Path(sys.argv[1])
with (out/"host.jsonl").open() as log:
    executable, = (r["executable"] for r in map(json.loads, log)
                   if r.get("executable") and r["target"]["name"] == "oxide_parity")
shutil.copy2(executable, out/"parity")
PY
cd "$out"
sha256sum parity controls/*.ptx */ptx/*.ptx >SHA256SUMS
sha256sum -c --strict SHA256SUMS
