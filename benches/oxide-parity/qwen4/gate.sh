#!/usr/bin/env bash
# Run in a build slot. Never put evidence into the checkout.
set -euo pipefail
here=$(dirname "$(realpath "$0")")
root=$(git rev-parse --show-toplevel)
src=$(realpath "${1:?cuda-rust checkout}")
out=$(realpath "${2:?empty external output directory}")
[[ "$out/" != "$root/"* && -d "$out" ]]
test -z "$(git -C "$src" status --porcelain)"
test -z "$(ls -A "$out")"
export CUDA_COMPUTE_CAP=89 PYTHONDONTWRITEBYTECODE=1
unset TRITIUM_QWEN4_SCREEN TRITIUM_CUDA_BACKEND TRITIUM_NVCC_FREE TRITIUM_CHECK_ONLY
for key in "${!TRITIUM_@}"; do
    if [[ $key == *_PTX ]]; then unset "$key"; fi
done
# Use one complete matching bundle. Keep the release evidence path and
# experimental cuTile compiler outside the device crate.
export TRITIUM_CUDA_BACKEND=rust TRITIUM_OXIDE_TARGET=sm_89
export TRITIUM_CUDA_IMAGES="${TRITIUM_CUDA_IMAGES:-${XDG_DATA_HOME:-$HOME/.local/share}/tritium/sm_89}"
timeout 30 python3 -B crates/tritium-cuda-kernels/launch_abi.py "$TRITIUM_CUDA_IMAGES" --target sm_89
timeout 360 bash "$here/build.sh" "$src" "$out"
timeout 360 bash "$here/build_reference.sh" "$src" "$out"
timeout 420 bash "$here/build_tile.sh" "$src" "$out"
timeout 480 cargo build --release --locked -p tritium-ai --features cuda --example qwen4_pilot \
    --message-format=json-render-diagnostics | python3 -c '
import json,sys,shutil
from pathlib import Path
out = Path(sys.argv[1])
messages = [json.loads(line) for line in sys.stdin]
exe, = [m["executable"] for m in messages if m["reason"]=="compiler-artifact"
        and m["target"]["name"]=="qwen4_pilot" and m["executable"]]
shutil.copy2(exe, out/"oxide")
module, = [Path(m["out_dir"]) for m in messages if m["reason"]=="build-script-executed"
           and (Path(m["out_dir"])/"qwen4_oxide.ptx").is_file()]
for stem in ("qwen4_oxide","qwen35_decode","qwen35_deltanet","qwen4_moe","salt_v2"):
    shutil.copy2(module/(stem+".ptx"),out)
' "$out"
cmp "$out/ptx/qwen4.ptx" "$out/qwen4_oxide.ptx"
# Keep the independent full-model comparator frozen. It is never loaded
# by the library and never executed during the device-only gate.
if [[ -n ${QWEN4_BASELINE:-} ]]; then
    install -m755 "$QWEN4_BASELINE" "$out/baseline"
    printf '%s  %s\n' '403d07bd3c8941e2039fd2e8bb890d0e551e7ed262b3cc65a2fc85beecfe72e0' "$out/baseline" | sha256sum --check --strict -
fi
python3 "$here/check_abi.py" "$out"
python3 -m unittest discover -s scripts/tests -p test_qwen4_oxide.py
timeout 90 rustc --edition 2024 -C opt-level=3 -C target-cpu=native -Dwarnings "$here/host_reference.rs" -o "$out/host-reference"
timeout 75 rustc --edition 2024 --test -Dwarnings "$here/host_reference.rs" -o "$out/test-reference"
timeout 30 "$out/test-reference"
timeout 120 python3 -B "$here/check_reference.py" "$out/host-reference"
for check in memcheck synccheck; do
    timeout 180 compute-sanitizer --error-exitcode 42 --tool "$check" \
        python3 "$here/device_checks.py" "$out" --tile "$out/tile.cubin" --oracle "$out/host-reference" 2>&1 | tee "$out/$check.log"
done
timeout 120 python3 "$here/q8_timing.py" "$out" --check
TRITIUM_QWEN4_VERIFY=1 cargo test --locked --release -p tritium-nn --features cuda,tokenizer \
    --test qwen4_resident -- --include-ignored --test-threads=1 \
    verify_chain_preserves_continuation_on_every_reject resident_matches_the_host_reference \
    batched_prefill_is_bit_identical_to_token_by_token 2>&1 | tee "$out/resident.log"
grep -Eq '^test result: ok\. [1-9][0-9]+ passed;' "$out/resident.log"
files=("$out"/{oxide,*.ptx,tile.cubin,host-reference})
if [[ -f "$out/baseline" ]]; then files+=("$out/baseline"); fi
sha256sum "${files[@]}" | tee "$out/SHA256SUMS"
