# Resident CUDA parity

Build the pinned Oxide images following the [kernel crate](../../../crates/tritium-cuda-kernels/README.md).
The Python harness needs NumPy, the CUDA driver and a physical GPU. The two
modules receive identical arguments. Integer outputs compare exactly, and
finite float outputs use absolute and relative tolerances of 1e-5. The
standalone probes check small shapes and state writes. The Qwen4 suite
compares synthetic checkpoints with the host runner and exercises batched
prefill, QSA, Q8, low-rank corrections and graph replay.

From the workspace root, with OUT set to the external image directory:

```sh
source "$OUT/images/env.sh"
for module in qwen35_decode qwen4_resident dflash; do
    nvcc -ptx -arch=compute_89 -O3 "crates/tritium-cuda/kernels/$module.cu" -o "$OUT/$module.ptx"
done
for module in qwen35_decode dflash; do
    compute-sanitizer --tool memcheck --error-exitcode 42 python3 benches/oxide-parity/resident/compare.py "$module" "$OUT/$module.ptx" "$OUT/images/$module/ptx/$module.ptx"
done
cargo test --locked -p tritium-cuda --features cuda --test qwen4_moe --test qwen35_basis --test dflash2_kernels -- --include-ignored --test-threads=1
cargo test --release --locked -p tritium-nn --features cuda --test qwen35_deltanet_cuda --test qwen4_resident -- --include-ignored --test-threads=1
cargo test --locked -p tritium-cuda --features cuda --lib -- native_imma_ tuned_config_matches --nocapture --test-threads=1
```

Check for device skips in the logs. Full Qwen3.6 speculative decoding also
requires a compatible target bundle and drafter. See qwen36_dflash.rs in
tritium-nn/tests. The resident and direct tests alone do not qualify those
model artifacts.
