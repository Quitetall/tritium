# Resident CUDA parity

Build the Rust host oracle in a CPU-only checkout with the ordinary
repository toolchain. Use NumPy and a clean external target directory.
The host oracle contains no CUDA driver calls. It evaluates the original
resident fixtures plus independent dense compositions. The default
command runs all 30 kernels' fixtures without initializing CUDA.

```sh
cargo test --locked --release -p tritium-cuda --example resident_reference
cargo build --locked --release -p tritium-cuda --example resident_reference
oracle="$CARGO_TARGET_DIR/release/examples/resident_reference"
probes=benches/oxide-parity/resident
for module in qwen35_decode dflash; do
    python3 -B "$probes/rust_check.py" "$oracle" "$module"
done
python3 -B scripts/tests/test_resident_reference.py
```

For device validation, set IMAGES to a trusted unpacked
[kernel bundle](../../../crates/tritium-cuda-kernels/README.md) and
TARGET to its architecture. Use a free device in a build slot. No
source compiler is required. The probe audits the Rust declarations
and the image's driver ABI before the first device call. Record the
host, image hashes and GPU identity with the logs.

```sh
for module in qwen35_decode dflash; do
    image="$IMAGES/$module/ptx/$module.ptx"
    for tool in memcheck synccheck; do
        compute-sanitizer --tool "$tool" --error-exitcode 42 python3 -B \
            "$probes/rust_check.py" "$oracle" "$module" --image "$image" --target "$TARGET"
    done
done
```

Integer and half outputs require equality. Float outputs must be finite
and within absolute and relative tolerances of 1e-5. Small dyadic GEMMs
must agree exactly with independent dense products after scale rounding,
including each split, batch padding and the output stride sentinels.
The four-bit packer accepts groups of 64 columns. Complete groups of 256
keep their original boundaries. The final split also owns the remaining
64, 128 or 192 columns. Cases include a single nonzero final activation
so that returning zero on a partial group is observable.

The convolution check observes the actual destination buffer at index 5.
Older results that observed the read-only base weight at index 4 give no
evidence about that output. The direct host checks in dflash2_kernels
are independent of that fixture.

Retain the earlier pairwise differential on the original shapes. Use
two different, separately identified PTX artifacts. An archived control
from before the partial-group fix can only cover the aligned shapes.
The original 19 and 18 launches and their tolerances still apply.

```sh
for module in qwen35_decode dflash; do
    for tool in memcheck synccheck; do
        compute-sanitizer --tool "$tool" --error-exitcode 42 python3 -B \
            "$probes/compare.py" "$module" "$CONTROL/$module.ptx" "$IMAGES/$module/ptx/$module.ptx"
    done
done
export TRITIUM_CUDA_IMAGES="$IMAGES"
cargo test --locked -p tritium-cuda --features cuda --test qwen4_moe --test qwen35_basis --test dflash2_kernels -- --include-ignored --test-threads=1 --nocapture
cargo test --release --locked -p tritium-nn --features cuda --test qwen35_deltanet_cuda --test qwen4_resident -- --include-ignored --test-threads=1 --nocapture
cargo test --locked -p tritium-cuda --features cuda --lib -- native_imma_ tuned_config_matches --nocapture --test-threads=1
```

Check for device skips in the logs. Full Qwen3.6 speculative decoding also
requires a compatible target bundle and drafter. See qwen36_dflash.rs in
tritium-nn/tests. The resident and direct tests alone do not qualify those
model artifacts.
